#!/usr/bin/env python3
"""Cross-platform build script for mcts_ext (C++17 + pybind11 EPIMC/IS-MCTS extension).

Uses PyTorch's bundled pybind11 headers (or standalone pybind11 if installed) so no
external libomp or CMake setup is required.

Supported platforms:
  - macOS Apple Silicon (Metal/MPS) & Intel (clang++)
  - Linux x86_64 / ARM64 (g++ / clang++, CUDA or CPU)
  - Windows x64 (MSVC cl.exe with automatic Visual Studio vcvars64.bat discovery,
    or MSYS2/MinGW g++ fallback, CUDA or CPU)
"""

from __future__ import annotations

import glob
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from typing import List, Optional


def _find_pybind_includes() -> List[str]:
    try:
        import pybind11  # type: ignore

        return [pybind11.get_include()]
    except ImportError:
        pass

    import torch

    torch_inc = Path(torch.__file__).resolve().parent / "include"
    if (torch_inc / "pybind11" / "pybind11.h").exists():
        incs = [str(torch_inc)]
        api_inc = torch_inc / "torch" / "csrc" / "api" / "include"
        if api_inc.exists():
            incs.append(str(api_inc))
        return incs
    raise RuntimeError(
        "Neither pybind11 nor torch/include/pybind11 was found. "
        "Install PyTorch (pip install torch) or pybind11 first."
    )


def _find_vcvars64() -> Optional[str]:
    # 1. Try vswhere.exe (official Visual Studio Locator)
    for pf in (os.environ.get("ProgramFiles(x86)", ""), os.environ.get("ProgramFiles", "")):
        if not pf:
            continue
        vswhere = Path(pf) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
        if vswhere.exists():
            try:
                out = subprocess.check_output(
                    [
                        str(vswhere),
                        "-latest",
                        "-products",
                        "*",
                        "-requires",
                        "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                        "-property",
                        "installationPath",
                    ],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
                if out:
                    cand = Path(out) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                    if cand.exists():
                        return str(cand)
            except Exception:
                pass

    # 2. Fallback: scan standard VS 2022 / 2019 / BuildTools paths
    patterns = [
        r"C:\Program Files\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files (x86)\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat",
    ]
    for pat in patterns:
        matches = sorted(glob.glob(pat), reverse=True)
        if matches:
            return matches[0]
    return None


def _find_windows_python_lib_dir() -> str:
    candidates = [
        Path(sys.base_prefix) / "libs",
        Path(sys.prefix) / "libs",
        Path(sys.executable).resolve().parent / "libs",
    ]
    libdir = sysconfig.get_config_var("LIBDIR")
    if libdir:
        candidates.append(Path(libdir))
    for c in candidates:
        if c.exists() and any(c.glob("python*.lib")):
            return str(c)
    raise FileNotFoundError(
        "Could not locate Python import library (python3XX.lib) in: "
        + ", ".join(str(c) for c in candidates)
    )


def _build_windows(here: Path, src: Path, inc_dirs: List[str], out_ext: Path) -> None:
    py_lib_dir = _find_windows_python_lib_dir()
    cl_path = shutil.which("cl")
    vcvars = None if cl_path else _find_vcvars64()

    if cl_path or vcvars:
        # Build with MSVC cl.exe (fast, native Windows ABI compatible with PyTorch CUDA/CPU)
        def _q(s: str) -> str:
            return f"\"{s}\"" if (" " in s or "(" in s or ")" in s) else s

        inc_flags = " ".join(f"/I{_q(d)}" for d in inc_dirs)
        obj_path = here / "mcts_ext.obj"
        cl_line = (
            f"cl /nologo /O2 /LD /std:c++17 /EHsc /MD /utf-8 "
            f"{inc_flags} {_q(str(src))} /Fo:{_q(str(obj_path))} "
            f"/link /LIBPATH:{_q(py_lib_dir)} /OUT:{_q(str(out_ext))}"
        )
        print("Building mcts_ext (MSVC C++17):", cl_line, flush=True)

        if cl_path:
            subprocess.run(cl_line, shell=True, check=True, cwd=str(here))
        else:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".bat", delete=False, encoding="ascii", errors="replace"
            ) as tf:
                tf.write("@echo off\r\n")
                tf.write(f"call \"{vcvars}\" >nul\r\n")
                tf.write("if errorlevel 1 exit /b 1\r\n")
                tf.write(cl_line + "\r\n")
                tf.write("exit /b %errorlevel%\r\n")
                bat_path = tf.name
            try:
                subprocess.run(["cmd", "/c", bat_path], check=True, cwd=str(here))
            finally:
                try:
                    os.remove(bat_path)
                except OSError:
                    pass

        # Clean up MSVC intermediate build artifacts
        for junk in (
            here / "mcts_ext.obj",
            here / "mcts_ext.exp",
            here / "mcts_ext.lib",
            out_ext.with_suffix(".exp"),
            out_ext.with_suffix(".lib"),
        ):
            if junk.exists():
                try:
                    junk.unlink()
                except OSError:
                    pass
        return

    # Fallback: MSYS2 / MinGW g++ or clang++
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if cxx:
        py_ver = f"python{sys.version_info.major}{sys.version_info.minor}"
        cmd = [
            cxx,
            "-O3",
            "-std=c++17",
            "-shared",
            "-DMS_WIN64",
            "-Wall",
            "-Wextra",
            "-Wno-unused-parameter",
        ]
        for d in inc_dirs:
            cmd.append(f"-I{d}")
        cmd.extend([str(src), f"-L{py_lib_dir}", f"-l{py_ver}", "-o", str(out_ext)])
        print("Building mcts_ext (MinGW/Clang C++17):", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=str(here))
        return

    raise RuntimeError(
        "No C++17 compiler found on Windows (checked MSVC Visual Studio / Build Tools and g++).\n"
        "Install Microsoft C++ Build Tools (free) with:\n"
        "  winget install Microsoft.VisualStudio.2022.BuildTools "
        "--override \"--quiet --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended\"\n"
        "Then open a new PowerShell window and re-run .\\setup.ps1."
    )


def main() -> None:
    here = Path(__file__).resolve().parent
    src = here / "mcts_ext.cpp"
    if not src.exists():
        raise FileNotFoundError(f"Missing {src}")
    if not (here / "deal_core.hpp").exists():
        raise FileNotFoundError("Could not find deal_core.hpp in mcts_cpp/")

    inc_dirs = [str(here), sysconfig.get_path("include")]
    inc_dirs.extend(_find_pybind_includes())

    sys_name = platform.system()
    default_suffix = ".pyd" if sys_name == "Windows" else ".so"
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or default_suffix
    out_ext = here / f"mcts_ext{ext_suffix}"

    if sys_name == "Windows":
        _build_windows(here, src, inc_dirs, out_ext)
        print(f"Built {out_ext} ({out_ext.stat().st_size:,} bytes)", flush=True)
        return

    is_mac = sys_name == "Darwin"
    cxx = os.environ.get("CXX", "clang++" if is_mac else "g++")
    if not shutil.which(cxx):
        raise RuntimeError(
            f"C++17 compiler '{cxx}' not found. "
            + (
                "Install Xcode Command Line Tools: xcode-select --install"
                if is_mac
                else "Install g++ (e.g. sudo apt install build-essential)."
            )
        )

    cmd = [
        cxx,
        "-O3",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-Wno-unused-parameter",
    ]
    if is_mac:
        cmd.extend(["-undefined", "dynamic_lookup"])
        if platform.machine() == "arm64":
            cmd.append("-mcpu=native")
    else:
        cmd.append("-pthread")

    for d in inc_dirs:
        cmd.append(f"-I{d}")
    cmd.extend([str(src), "-o", str(out_ext)])

    print("Building mcts_ext:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(here))
    print(f"Built {out_ext} ({out_ext.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
