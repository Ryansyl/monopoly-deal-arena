"""Shared helpers for train/: import path, environment info, process priority, device sync, error kinds, JSON.

Every script in train/ is run from deal/ (python train/<script>.py ...) or from anywhere; importing this module
puts deal/ on sys.path so the engine modules (engine_v5, batch, compact_actions) import without packaging."""
import importlib
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path

TRAIN_DIR = Path(__file__).resolve().parent
DEAL_DIR = TRAIN_DIR.parent
RESULTS_DIR = TRAIN_DIR / "results"  # result JSONs (git-ignored)
OUT_DIR = TRAIN_DIR / "out"  # recorded buffers and per-job scratch files (git-ignored)
for _p in (str(DEAL_DIR), str(TRAIN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFAULT_ENGINE = "v62"
ENGINE_MODULES = {
    "v3": "engine", "engine": "engine",
    "v4": "engine_v4", "engine_v4": "engine_v4",
    "v5": "engine_v5", "engine_v5": "engine_v5",
    "v6": "engine_v6", "engine_v6": "engine_v6",
    "v61": "engine_v61", "engine_v61": "engine_v61",
    "v62": "engine_v62", "engine_v62": "engine_v62",
}


def engine_key(name=DEFAULT_ENGINE):
    if name in ("v3", "engine"):
        return "v3"
    key = name[len("engine_"):] if name.startswith("engine_") else name
    if key not in ("v4", "v5", "v6", "v61", "v62"):
        raise ValueError("unknown engine %r (expected v5|v6|v61|v62)" % (name,))
    return key


def load_engine(name=DEFAULT_ENGINE):
    """Import and return an engine module by short name ('v5', 'v61', 'v62') or module name."""
    if not isinstance(name, str):
        return name
    if name not in ENGINE_MODULES:
        raise ValueError("unknown engine %r (expected one of %s)" % (name, sorted(ENGINE_MODULES)))
    return importlib.import_module(ENGINE_MODULES[name])


def stamp():
    return time.strftime("%Y%m%d-%H%M%S")


def set_nice(n):
    """Lower this process's priority by n where the OS supports it. Returns what was done, for the results."""
    if n <= 0:
        return "unchanged"
    if hasattr(os, "nice"):
        try:
            os.nice(n)
            return "nice +%d" % n
        except OSError as e:
            return "nice failed: %s" % e
    if sys.platform == "win32":
        import ctypes
        k32 = ctypes.windll.kernel32
        if k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000):  # BELOW_NORMAL_PRIORITY_CLASS
            return "BELOW_NORMAL_PRIORITY_CLASS"
        return "SetPriorityClass failed"
    return "unsupported on this OS"


def cuda_env(visible):
    """Environment that pins a child process to one card, numbered in PCI bus order (as nvidia-smi numbers them)."""
    if visible is None or visible == "":
        return {}
    return {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(visible)}


def host_info():
    import numpy
    return {"hostname": socket.gethostname(), "python": sys.version.split()[0], "platform": platform.platform(),
            "machine": platform.machine(), "cpu_count": os.cpu_count(), "numpy": numpy.__version__}


def torch_info(device=None):
    """torch build and the device this process uses (call after torch picked its device)."""
    import torch
    info = {"torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER")}
    if device is not None:
        dev = torch.device(device)
        info["device"] = str(dev)
        if dev.type == "cuda":
            p = torch.cuda.get_device_properties(dev)
            info["device_name"] = p.name
            info["device_total_mb"] = round(p.total_memory / 2 ** 20)
            info["device_capability"] = "%d.%d" % (p.major, p.minor)
            info["driver_cuda"] = torch.version.cuda
    return info


def sync(dev):
    """Wait for queued device work, so host timers measure it."""
    import torch
    dev = torch.device(dev)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps":
        torch.mps.synchronize()


def gpu_memory(dev):
    """This process's allocator view of device memory, in MB (cuda only; mps reports driver totals)."""
    import torch
    dev = torch.device(dev)
    mb = 2 ** 20
    if dev.type == "cuda":
        free, total = torch.cuda.mem_get_info(dev)
        return {"reserved_mb": torch.cuda.memory_reserved(dev) / mb,
                "max_reserved_mb": torch.cuda.max_memory_reserved(dev) / mb,
                "allocated_mb": torch.cuda.memory_allocated(dev) / mb,
                "device_used_mb": (total - free) / mb, "device_total_mb": total / mb}
    if dev.type == "mps":
        return {"mps_current_allocated_mb": torch.mps.current_allocated_memory() / mb,
                "mps_driver_allocated_mb": torch.mps.driver_allocated_memory() / mb}
    return {}


def classify_error(e):
    """'oom', 'cuda', 'mps' or 'error', so a failed process is recorded as a result."""
    import torch
    msg = str(e)
    if isinstance(e, getattr(torch.cuda, "OutOfMemoryError", ())) or "out of memory" in msg.lower():
        return "oom"
    if "CUDA" in msg or "cuda" in type(e).__name__.lower() or "CUBLAS" in msg or "cuDNN" in msg:
        return "cuda"
    if "MPS" in msg or "mps" in msg:
        return "mps"
    return "error"


def write_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)
