#!/usr/bin/env python3
"""Human-vs-Bot 2-Player Monopoly Deal Poker-Table Server (engine_v62 + PyHistTracker + Per-Seat GRU).

Serves a self-contained poker-table web UI on 0.0.0.0:8180 and runs live 2p games
against our trained neural champions (including Per-Seat GRU(256), FlashAttention
`hist_arch="attn"`, and `wide4`/`wide6` `res_ln_ortho` models) plus `rule_bot_v2`.

Strict guarantees:
  - 100% engine_v62 (`d89e347`) rule & PyHistTracker 16-step public-history fidelity.
  - Zero hidden-info leakage: /api/state NEVER exposes opponent hand cards or deck order,
    and per-seat GRU hidden states (`h_bot` vs `h_human`) are strictly isolated.
  - Every legal action is mapped to a click-friendly structured UI target.
"""
import argparse
import json
import os
import random
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DEAL_DIR = os.path.join(HERE, "deal")
TRAIN_DIR = os.path.join(DEAL_DIR, "train")
MCTS_DIR = os.path.join(HERE, "mcts_cpp")
for p in (MCTS_DIR, TRAIN_DIR, DEAL_DIR):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

import bots
import compact_actions as CA
import engine_v62 as E
import net as net_mod
try:
    import epimc_searcher as epimc_mod
except Exception:
    epimc_mod = None
try:
    import ensemble_searcher as ens_mod
except Exception:
    ens_mod = None

COLOR_LABELS = [
    "Brown", "Light Blue", "Pink", "Orange", "Red",
    "Yellow", "Green", "Dark Blue", "Railroad", "Utility",
]
COLOR_HEX = [
    "#8B5A2B", "#6EC6FF", "#E95AA8", "#F58220", "#E53935",
    "#F6C915", "#27A844", "#1E56C5", "#455A64", "#66BB6A",
]

CARD_DISPLAY = {
    0: ("$1M", "money", "Cash"),
    1: ("$2M", "money", "Cash"),
    2: ("$3M", "money", "Cash"),
    3: ("$4M", "money", "Cash"),
    4: ("$5M", "money", "Cash"),
    5: ("$10M", "money", "Cash"),
    6: ("Brown", "prop", "Property"),
    7: ("Light Blue", "prop", "Property"),
    8: ("Pink", "prop", "Property"),
    9: ("Orange", "prop", "Property"),
    10: ("Red", "prop", "Property"),
    11: ("Yellow", "prop", "Property"),
    12: ("Green", "prop", "Property"),
    13: ("Dark Blue", "prop", "Property"),
    14: ("Railroad", "prop", "Property"),
    15: ("Utility", "prop", "Property"),
    16: ("Rainbow Wild", "wild", "Any Color"),
    17: ("Pink / Orange", "wild", "Wild"),
    18: ("Red / Yellow", "wild", "Wild"),
    19: ("Dark Blue / Green", "wild", "Wild"),
    20: ("Green / Railroad", "wild", "Wild"),
    21: ("Light Blue / Railroad", "wild", "Wild"),
    22: ("Light Blue / Brown", "wild", "Wild"),
    23: ("Railroad / Utility", "wild", "Wild"),
    24: ("Pass Go", "action", "Draw 2 cards"),
    25: ("Deal Breaker", "action", "Steal a complete set"),
    26: ("Just Say No", "action", "Cancel an opponent's action"),
    27: ("Sly Deal", "action", "Steal 1 incomplete property"),
    28: ("Forced Deal", "action", "Swap 1 property with opponent"),
    29: ("Debt Collector", "action", "Charge opponent $5M"),
    30: ("It's My Birthday", "action", "Charge opponent $2M"),
    31: ("House", "action", "+$3M rent on a complete set"),
    32: ("Hotel", "action", "+$4M rent on a housed set"),
    33: ("Double The Rent", "action", "Double rent (plays with Rent)"),
    34: ("Rent: Blue / Green", "rent", "Charge rent on Dark Blue or Green"),
    35: ("Rent: Red / Yellow", "rent", "Charge rent on Red or Yellow"),
    36: ("Rent: Pink / Orange", "rent", "Charge rent on Pink or Orange"),
    37: ("Rent: Lt. Blue / Brown", "rent", "Charge rent on Light Blue or Brown"),
    38: ("Rent: Rail / Utility", "rent", "Charge rent on Railroad or Utility"),
    39: ("Wild Rent", "rent", "Charge rent on any color"),
}

DEFAULT_BOT_ID = "grandmaster_4m"
FALLBACK_BOT_ID = "grandmaster_mcts"
COACH_BOT_ID = "champ_2p"

THINK_PRESETS = [
    {
        "id": "fast",
        "label": "Fast",
        "short": "Fast · 1s",
        "desc": "CPU & laptop optimized · 32 worlds, streamlined EPIMC search (1.0s/turn)",
        "engine_tier": "fast",
        "turn_budget_s": 1.0,
        "off_turn_budget_s": 0.35,
        "K_worlds": 32,
        "B0_max": 8,
        "B1_max": 3,
        "min_pg_bucket": 4,
        "cfr_iters": 120,
        "opp_reply_b1": 0,
        "enable_d3_own_combo": False,
        "max_waves": 24,
    },
    {
        "id": "balanced",
        "label": "Balanced",
        "short": "Balanced · 2s",
        "desc": "Full EPIMC v3h with moderate branching · fast on laptops & GPUs (2.0s/turn)",
        "engine_tier": "balanced",
        "turn_budget_s": 2.0,
        "off_turn_budget_s": 0.55,
        "K_worlds": 48,
        "B0_max": 9,
        "B1_max": 4,
        "min_pg_bucket": 5,
        "cfr_iters": 160,
        "opp_reply_b1": 3,
        "enable_d3_own_combo": True,
        "max_waves": 48,
    },
    {
        "id": "deep",
        "label": "Deep",
        "short": "Deep · 3.5s",
        "desc": "Tournament EPIMC v3h depth · recommended on Metal / CUDA GPUs (3.5s/turn)",
        "engine_tier": "deep",
        "turn_budget_s": 3.5,
        "off_turn_budget_s": 0.80,
        "K_worlds": 64,
        "B0_max": 10,
        "B1_max": 4,
        "min_pg_bucket": 6,
        "cfr_iters": 200,
        "opp_reply_b1": 4,
        "enable_d3_own_combo": True,
        "max_waves": 96,
    },
    {
        "id": "max",
        "label": "Max",
        "short": "Max · 6s",
        "desc": "Maximum multi-wave determinization budget for peak strength (6.0s/turn)",
        "engine_tier": "deep",
        "turn_budget_s": 6.0,
        "off_turn_budget_s": 1.25,
        "K_worlds": 64,
        "B0_max": 10,
        "B1_max": 4,
        "min_pg_bucket": 6,
        "cfr_iters": 200,
        "opp_reply_b1": 4,
        "enable_d3_own_combo": True,
        "max_waves": 160,
    },
]
THINK_PRESET_MAP = {p["id"]: p for p in THINK_PRESETS}

BOT_SPECS = [
    {
        "id": "grandmaster_4m",
        "name": "Fair 4M-C3-KLPPO Ensemble (2059 Elo · #1 Champion)",
        "short": "4M Ensemble",
        "badge": "👑 #1 Champion · 2059 Elo",
        "desc": "4-model weighted ensemble (0.30 XL30-XXL + 0.25 XL26 + 0.25 XL27 + 0.20 XL29) + C++17 Committed EPIMC v3h search",
        "files": [
            {"file": "xl30_xxl_c3_klppo.pt", "weight": 0.30, "prior_temp": 1.00},
            {"file": "xl26.pt", "weight": 0.25, "prior_temp": 1.05},
            {"file": "xl27.pt", "weight": 0.25, "prior_temp": 1.10},
            {"file": "xl29.pt", "weight": 0.20, "prior_temp": 1.08},
        ],
        "type": "mcts",
        "is_ensemble": True,
        "turn_budget_s": 3.5,
    },
    {
        "id": "grandmaster_mcts",
        "name": "XL30-XXL Grandmaster EPIMC (2050 Elo · Single-Net)",
        "short": "XL30-XXL EPIMC",
        "badge": "⭐ Single-Net · 2050 Elo",
        "desc": "XL30-XXL-C3-KLPPO (92.25M) + C++17 Committed EPIMC v3h search — ~3x faster per wave & lighter RAM/VRAM",
        "file": "xl30_xxl_c3_klppo.pt",
        "type": "mcts",
        "is_ensemble": False,
        "turn_budget_s": 3.5,
    },
    {
        "id": "champ_2p",
        "name": "XL30-XXL Instant (#1 Raw Neural · Coach)",
        "short": "XL30-XXL Instant",
        "badge": "⚡ Instant · #1 Raw",
        "desc": "XL30-XXL-C3-KLPPO (92.25M xxl12 + GRU(768) + derived_v5) instant neural actor (<20 ms), also powers Coach Hints",
        "file": "xl30_xxl_c3_klppo.pt",
        "type": "nn",
    },
    {
        "id": "rule_bot_v2",
        "name": "Rule Bot v2 (Heuristic Baseline · 1748 Elo)",
        "short": "Rule Bot v2",
        "badge": "🤖 Heuristic",
        "desc": "Fast built-in non-ML strategic warm-up opponent (no neural search)",
        "file": None,
        "type": "heuristic",
    },
]
BOT_SPEC_MAP = {b["id"]: b for b in BOT_SPECS}


def detect_hardware_label(device_name):
    dev = str(device_name)
    if dev.startswith("cuda") and torch.cuda.is_available():
        try:
            idx = int(dev.split(":")[1]) if ":" in dev else 0
            return "CUDA (%s)" % torch.cuda.get_device_name(idx)
        except Exception:
            return "NVIDIA CUDA"
    if dev.startswith("mps") and torch.backends.mps.is_available():
        return "Apple Metal (MPS)"
    return "CPU (%d cores)" % (os.cpu_count() or 1)


def card_meta(k):
    name, group, subtitle = CARD_DISPLAY[k]
    colors = []
    if 6 <= k <= 15:
        colors = [k - 6]
    elif k in E.WCOL:
        colors = list(E.WCOL[k]) if k != 16 else []
    elif k in E.RENT2:
        colors = list(E.RENT2[k])
    return {
        "kind": int(k),
        "name": name,
        "group": group,
        "subtitle": subtitle,
        "value": int(E.VALUE[k]),
        "colors": colors,
    }


ALL_CARD_META = [card_meta(k) for k in range(E.N_KINDS)]


def slot_to_kind(slot):
    c, o = divmod(slot, 9)
    return (6 + c) if o == 0 else (15 + o)


def slot_card_label(slot):
    c, o = divmod(slot, 9)
    if o == 0:
        return COLOR_LABELS[c]
    return "%s (%s)" % (CARD_DISPLAY[15 + o][0], COLOR_LABELS[c])


class ModelRegistry:
    """Thread-safe cache of loaded 2p neural models + shared-weight EPIMC searchers (CUDA / Metal MPS / CPU)."""

    def __init__(self, models_dir, device="cpu", mcts_device="auto"):
        self.models_dir = models_dir
        if device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        elif device == "cuda" and torch.cuda.is_available():
            self.device = "cuda"
        elif device == "mps" and torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"

        if mcts_device == "auto":
            if torch.cuda.is_available():
                self.mcts_device = "cuda"
            elif torch.backends.mps.is_available():
                self.mcts_device = "mps"
            else:
                self.mcts_device = "cpu"
        elif mcts_device == "cuda" and torch.cuda.is_available():
            self.mcts_device = "cuda"
        elif mcts_device == "mps" and torch.backends.mps.is_available():
            self.mcts_device = "mps"
        else:
            self.mcts_device = "cpu"

        self.hardware_label = detect_hardware_label(self.mcts_device)
        self.default_think_depth = "deep" if self.mcts_device in ("cuda", "mps") else "fast"
        self.n_threads = max(1, min(4, os.cpu_count() or 4))
        self.cm = CA.CompactMap(2, E, playmdeal_classic=True)
        self.lock = threading.Lock()
        self.loaded = {}
        self.shared_search_nets = {}  # filename -> (model, ckpt) on mcts_device (zero duplication!)
        self.mcts_loaded = {}         # (bot_id, engine_tier) -> searcher
        self.meta = {}

        # Discover which bots have all required model weights present on disk
        self.available_bots = []
        for spec in BOT_SPECS:
            if self._spec_available(spec):
                self.available_bots.append(spec)
        avail_ids = {b["id"] for b in self.available_bots}
        if DEFAULT_BOT_ID in avail_ids:
            self.default_bot_id = DEFAULT_BOT_ID
        elif FALLBACK_BOT_ID in avail_ids:
            self.default_bot_id = FALLBACK_BOT_ID
        elif COACH_BOT_ID in avail_ids:
            self.default_bot_id = COACH_BOT_ID
        else:
            self.default_bot_id = "rule_bot_v2"
        self.has_coach = COACH_BOT_ID in avail_ids

    def _spec_available(self, spec):
        if spec["type"] == "heuristic":
            return True
        if spec["type"] == "mcts":
            if epimc_mod is None:
                return False
            if spec.get("is_ensemble"):
                if ens_mod is None:
                    return False
                return all(
                    os.path.exists(os.path.join(self.models_dir, f["file"]))
                    for f in spec.get("files", [])
                )
            return os.path.exists(os.path.join(self.models_dir, spec["file"]))
        return os.path.exists(os.path.join(self.models_dir, spec["file"]))

    def _load_shared_search_net(self, filename):
        """Load a full actor+critic checkpoint ONCE on `self.mcts_device` (shared across bots & depths)."""
        if filename in self.shared_search_nets:
            return self.shared_search_nets[filename]
        path = os.path.join(self.models_dir, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(
                "Model file missing: %s — run ./setup.sh (macOS/Linux) or .\\setup.ps1 (Windows)" % path
            )
        model, ck = net_mod.load_checkpoint(
            path, device=self.mcts_device, amp="none", include_critic=True
        )
        model.eval()
        self.shared_search_nets[filename] = (model, ck)
        return model, ck

    @staticmethod
    def _zero_hidden_for_searcher(searcher):
        if searcher is None or not getattr(searcher, "use_gru", False):
            return None
        if hasattr(searcher, "gru_dims"):
            total_h = int(sum(searcher.gru_dims))
        else:
            total_h = int(getattr(searcher.net, "gru_dim", 0))
        if total_h <= 0:
            return None
        return torch.zeros((1, total_h), dtype=torch.float32, device=searcher.device)

    def get_mcts(self, bot_id, think_depth=None):
        spec = BOT_SPEC_MAP.get(bot_id)
        if not spec or spec["type"] != "mcts":
            return None
        preset = THINK_PRESET_MAP.get(think_depth or self.default_think_depth, THINK_PRESET_MAP["deep"])
        tier = preset["engine_tier"]
        cache_key = (bot_id, tier)
        with self.lock:
            if cache_key in self.mcts_loaded:
                return self.mcts_loaded[cache_key]
            if epimc_mod is None:
                raise RuntimeError("mcts_cpp / epimc_searcher module not available (run setup first)")

            t0 = time.perf_counter()
            common_kw = dict(
                n_roots=1,
                n_players=2,
                K_worlds=int(preset["K_worlds"]),
                B0_max=int(preset["B0_max"]),
                B1_max=int(preset["B1_max"]),
                min_pg_bucket=int(preset["min_pg_bucket"]),
                cfr_iters=int(preset["cfr_iters"]),
                pikl_tau=0.08,
                n_threads=self.n_threads,
                device=self.mcts_device,
                use_v_win=True,
                playmdeal_classic=True,
                anti_pingpong=True,
                exact_det_win=True,
                opp_reply_b1=int(preset["opp_reply_b1"]),
                opp_pikl_tau=0.10,
                enable_d3_own_combo=bool(preset["enable_d3_own_combo"]),
                d3_split_thresh=0.70,
                own_pikl_tau=0.030,
            )

            if spec.get("is_ensemble"):
                if ens_mod is None:
                    raise RuntimeError("ensemble_searcher module not available")
                mspecs = []
                shared_nets = []
                shared_ckpts = []
                for entry in spec["files"]:
                    fpath = os.path.join(self.models_dir, entry["file"])
                    m, ck = self._load_shared_search_net(entry["file"])
                    mspecs.append(
                        ens_mod.ModelSpec(
                            ckpt_path=fpath,
                            weight=float(entry["weight"]),
                            prior_temp=float(entry["prior_temp"]),
                        )
                    )
                    shared_nets.append(m)
                    shared_ckpts.append(ck)
                searcher = ens_mod.EnsembleEPIMCSearcher(
                    specs=mspecs,
                    shared_nets=shared_nets,
                    shared_ckpts=shared_ckpts,
                    **common_kw,
                )
            else:
                fpath = os.path.join(self.models_dir, spec["file"])
                m, ck = self._load_shared_search_net(spec["file"])
                searcher = epimc_mod.EPIMCSearcher(
                    ckpt_path=fpath,
                    prior_temp=1.00,
                    shared_net=m,
                    shared_ckpt=ck,
                    **common_kw,
                )

            # Warmup single EPIMC wave so first live turn has zero CUDA/MPS JIT delay
            g_warm = E.Deal(n_players=2, seed=42, playmdeal_classic=True)
            h_warm = net_mod.PyHistTracker(E)
            h0 = self._zero_hidden_for_searcher(searcher)
            searcher.search_py_deals([g_warm], [42], temperature=0.0, py_hists=[h_warm], root_h_prev=h0)
            if str(searcher.device).startswith("mps"):
                torch.mps.synchronize()
            elif str(searcher.device).startswith("cuda"):
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.mcts_loaded[cache_key] = searcher
            total_gru = (
                int(sum(searcher.gru_dims))
                if hasattr(searcher, "gru_dims")
                else (int(getattr(searcher.net, "gru_dim", 0)) if getattr(searcher, "use_gru", False) else 0)
            )
            self.meta[bot_id] = {
                "type": "mcts",
                "engine": "ensemble_epimc_v3h" if spec.get("is_ensemble") else "epimc_v3h",
                "n_models": int(getattr(searcher, "n_models", 1)),
                "device": str(searcher.device),
                "hardware": self.hardware_label,
                "size": searcher.net.cfg.size,
                "arch": searcher.net.cfg.arch,
                "features": searcher.net.cfg.features,
                "use_history": bool(getattr(searcher, "use_history", False)),
                "hist_arch": getattr(searcher.net.cfg, "hist_arch", None),
                "use_gru": bool(getattr(searcher, "use_gru", False)),
                "gru_dim": total_gru,
                "has_critic": True,
                "tier": tier,
                "n_dets_per_wave": int(searcher.K_worlds),
                "turn_budget_s": float(preset["turn_budget_s"]),
                "load_ms": round(dt_ms, 1),
            }
            return searcher

    def get(self, bot_id):
        spec = BOT_SPEC_MAP.get(bot_id)
        if not spec or spec["type"] != "nn":
            return None
        with self.lock:
            if bot_id in self.loaded:
                return self.loaded[bot_id]
            path = os.path.join(self.models_dir, spec["file"])
            if not os.path.exists(path):
                raise FileNotFoundError("Model file missing: %s" % path)
            t0 = time.perf_counter()
            model, ck = net_mod.load_checkpoint(
                path, device=self.device, amp="none", include_critic=False
            )
            model.eval()
            with torch.no_grad():
                dev = model.cfg.torch_device()
                obs_t = torch.zeros((1, E.OBS_SIZE), dtype=torch.uint8, device=dev)
                mask_t = torch.ones((1, self.cm.size), dtype=torch.bool, device=dev)
                hist_t = (
                    torch.full((1, 64), 255, dtype=torch.uint8, device=dev)
                    if getattr(model, "use_history", False)
                    else None
                )
                if getattr(model, "use_gru", False):
                    h0 = torch.zeros((1, int(model.gru_dim)), dtype=torch.float32, device=dev)
                    x = model.encode_obs(obs_t)
                    model.forward_actor_step(x, mask_t, h_prev=h0, hist_u8=hist_t)
                elif getattr(model, "use_history", False):
                    model(obs_t, mask_t, hist_u8=hist_t)
                else:
                    model(obs_t, mask_t)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.loaded[bot_id] = model
            self.meta[bot_id] = {
                "type": "nn",
                "device": str(model.cfg.torch_device()),
                "size": model.cfg.size,
                "arch": model.cfg.arch,
                "features": model.cfg.features,
                "use_history": bool(getattr(model, "use_history", False)),
                "hist_arch": getattr(model.cfg, "hist_arch", None),
                "use_gru": bool(getattr(model, "use_gru", False)),
                "gru_dim": int(getattr(model, "gru_dim", 0)) if getattr(model, "use_gru", False) else 0,
                "version": ck.get("version"),
                "load_ms": round(dt_ms, 1),
            }
            return model

    def init_hidden(self, bot_id, think_depth=None):
        """Allocate zero single-seat GRU hidden state [1, gru_dim] (None for non-GRU/heuristic)."""
        spec = BOT_SPEC_MAP.get(bot_id)
        if not spec:
            return None
        if spec["type"] == "mcts":
            searcher = self.get_mcts(bot_id, think_depth=think_depth)
            return self._zero_hidden_for_searcher(searcher)
        if spec["type"] != "nn":
            return None
        model = self.get(bot_id)
        if model is None or not getattr(model, "use_gru", False):
            return None
        dev = model.cfg.torch_device()
        return torch.zeros((1, int(model.gru_dim)), dtype=torch.float32, device=dev)

    def _advance_searcher_gru(self, searcher, g, hist, seat, la, h_prev):
        """Advance single-model or multi-model ensemble GRU state on a forced single-action step."""
        if not getattr(searcher, "use_gru", False):
            return h_prev
        obs_u8 = np.frombuffer(g.observation_bytes(seat), dtype=np.uint8).copy()[None, :]
        mask_c = np.zeros((1, self.cm.size), dtype=np.bool_)
        to_c = self.cm.to_compact_list
        for a in la:
            ci = to_c[a]
            if ci >= 0:
                mask_c[0, ci] = True
        hist_np = None
        if getattr(searcher, "use_history", False):
            hrow = np.empty(64, dtype=np.uint8)
            hist.write_into(seat, g.n, hrow)
            hist_np = hrow[None, :]
        with self.lock, torch.inference_mode():
            _, h_next = searcher._eval_policy_chunked(
                obs_u8, hist_np, mask_c, h_prev=h_prev, temp=1.0
            )
            return h_next.detach().clone() if h_next is not None else h_prev

    def predict_mcts(self, bot_id, g, hist, seat, budget_s=0.9, h_prev=None, seed_base=1, think_depth=None):
        """Run time-budgeted multi-wave Committed EPIMC search for `seat` (single-net or 4M ensemble).

        Strictly zero-leakage: C++ determinizer samples K opponent hands solely from `seat`'s
        own hand + public table/discard state, and `h_prev` is strictly `seat`'s own GRU state.
        Returns (chosen_action, top3, latency_ms, h_next, search_info). Never mutates `h_prev`.
        """
        t0 = time.perf_counter()
        la = g.legal_actions()
        preset = THINK_PRESET_MAP.get(think_depth or self.default_think_depth, THINK_PRESET_MAP["deep"])
        searcher = self.get_mcts(bot_id, think_depth=preset["id"])
        to_c = self.cm.to_compact_list

        # Forced single legal action -> 0ms search, still advance GRU hidden state bit-exactly!
        if len(la) == 1:
            h_next = self._advance_searcher_gru(searcher, g, hist, seat, la, h_prev)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return int(la[0]), [(int(la[0]), 1.0)], dt_ms, h_next, {
                "worlds": 0, "sims": 0, "waves": 0, "forced": True, "shortcut": False,
                "think_ms": dt_ms, "depth": preset["id"],
            }

        probs_accum = np.zeros(self.cm.size, dtype=np.float64)
        total_worlds = 0
        total_sims = 0
        val_sum = 0.0
        n_waves = 0
        h_next = h_prev
        hit_shortcut = False
        shortcut_act = None
        max_waves = int(preset.get("max_waves", 96))
        deadline = t0 + max(0.05, float(budget_s))

        with self.lock:
            while True:
                w_seed = int((seed_base + n_waves * 104729) & 0x7FFFFFFF)
                acts, probs, vals, wave_sims = searcher.search_py_deals(
                    [g], [w_seed],
                    temperature=0.0,
                    sample_seed=w_seed ^ 0x5A5A5A5A,
                    py_hists=[hist],
                    root_h_prev=h_prev,
                )
                if n_waves == 0 and getattr(searcher, "use_gru", False):
                    if searcher.last_root_h_new is not None:
                        h_next = searcher.last_root_h_new.detach().clone()
                n_waves += 1
                val_sum += float(vals[0])
                if hasattr(getattr(searcher, "forest", None), "root_shortcuts"):
                    sc = int(searcher.forest.root_shortcuts(1)[0])
                    if sc >= 0:
                        hit_shortcut = True
                        shortcut_act = int(self.cm.to_full[sc])
                        probs_accum[sc] += 1.0
                        break
                total_worlds += int(getattr(searcher, "K_worlds", getattr(searcher, "n_dets", 64)))
                total_sims += max(int(wave_sims[0]), int(getattr(searcher, "K_worlds", 64)))
                probs_accum += probs[0].astype(np.float64)
                if time.perf_counter() >= deadline or n_waves >= max_waves:
                    break

        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        worlds = total_worlds
        sims = total_sims

        if hit_shortcut and shortcut_act in la:
            chosen = shortcut_act
            top3 = [(chosen, 1.0)]
        else:
            scored = []
            tot_p = float(probs_accum.sum())
            for a in la:
                ci = to_c[a]
                p = float(probs_accum[ci] / tot_p) if (ci >= 0 and tot_p > 0.0) else 0.0
                scored.append((int(a), p))
            scored.sort(key=lambda x: -x[1])
            chosen = scored[0][0]
            top3 = scored[:3]

        info = {
            "worlds": int(worlds),
            "sims": int(sims),
            "waves": int(n_waves),
            "forced": False,
            "shortcut": bool(hit_shortcut),
            "think_ms": dt_ms,
            "depth": preset["id"],
            "est_val": round(val_sum / max(1, n_waves), 3),
        }
        return chosen, top3, dt_ms, h_next, info

    def _forward_step(self, model, g, hist, seat, la, h_prev=None):
        """Single-step forward strictly from `seat`'s masked observation_bytes + PyHistTracker.
        NEVER mutates `h_prev` in-place; returns (probs_np, h_next_or_None)."""
        dev = model.cfg.torch_device()
        obs_u8 = np.frombuffer(g.observation_bytes(seat), dtype=np.uint8).copy()
        mask_c = np.zeros(self.cm.size, dtype=np.bool_)
        to_c = self.cm.to_compact_list
        for a in la:
            ci = to_c[a]
            if ci >= 0:
                mask_c[ci] = True

        with self.lock, torch.no_grad():
            obs_t = torch.from_numpy(obs_u8[None, :]).to(dev)
            mask_t = torch.from_numpy(mask_c[None, :]).to(dev)
            hist_t = None
            if getattr(model, "use_history", False):
                hrow = np.empty(64, dtype=np.uint8)
                hist.write_into(seat, g.n, hrow)
                hist_t = torch.from_numpy(hrow[None, :]).to(dev)
            if getattr(model, "use_gru", False):
                x = model.encode_obs(obs_t)
                logits, _, h_next = model.forward_actor_step(
                    x, mask_t, h_prev=h_prev, hist_u8=hist_t
                )
            elif hist_t is not None:
                logits, _ = model(obs_t, mask_t, hist_u8=hist_t)
                h_next = None
            else:
                logits, _ = model(obs_t, mask_t)
                h_next = None
            masked = logits[0].float().masked_fill(~mask_t[0], -float("inf"))
            probs = torch.softmax(masked, dim=-1).cpu().numpy()
        return probs, h_next

    def advance_h(self, bot_id, g, hist, seat, h_prev):
        """Advance a single seat's GRU hidden state on `seat`'s acting turn (no-op if non-GRU)."""
        if bot_id not in {b["id"] for b in self.available_bots}:
            return h_prev
        model = self.get(bot_id)
        if model is None or not getattr(model, "use_gru", False):
            return h_prev
        la = g.legal_actions()
        _, h_next = self._forward_step(model, g, hist, seat, la, h_prev=h_prev)
        return h_next

    def predict(self, bot_id, g, hist, seat, greedy=True, h_prev=None):
        """Run exact engine_v62 observation_bytes + PyHistTracker (+ Per-Seat GRU) inference.
        Returns (chosen_action, top3, latency_ms, h_next_or_None). Never mutates `h_prev`."""
        t0 = time.perf_counter()
        la = g.legal_actions()
        spec = BOT_SPEC_MAP[bot_id]
        if spec["type"] == "heuristic":
            if len(la) == 1:
                return int(la[0]), [(int(la[0]), 1.0)], 0.1, None
            rng = random.Random(g.turn_count * 997 + g.plays * 31 + seat)
            a = bots.rule_bot_v2(g, la, rng)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return int(a), [(int(a), 1.0)], round(dt_ms, 2), None

        model = self.get(bot_id)
        use_gru = bool(getattr(model, "use_gru", False))
        if len(la) == 1 and not use_gru:
            return int(la[0]), [(int(la[0]), 1.0)], 0.1, None

        probs, h_next = self._forward_step(model, g, hist, seat, la, h_prev=h_prev)
        if len(la) == 1:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return int(la[0]), [(int(la[0]), 1.0)], round(dt_ms, 2), h_next

        to_c = self.cm.to_compact_list
        scored = []
        for a in la:
            ci = to_c[a]
            p = float(probs[ci]) if ci >= 0 else 0.0
            scored.append((int(a), p))
        scored.sort(key=lambda x: -x[1])
        if greedy:
            chosen = scored[0][0]
        else:
            ps = np.array([p for _, p in scored], dtype=np.float64)
            s = ps.sum()
            if s > 0:
                ps /= s
                idx = int(np.random.choice(len(scored), p=ps))
                chosen = scored[idx][0]
            else:
                chosen = scored[0][0]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return chosen, scored[:3], round(dt_ms, 2), h_next


def describe_action_plain(g, a, actor_name, opp_name):
    """Human-friendly English description of action `a` BEFORE `g.step(a)` is called."""
    p = g.to_act
    if a == E.A_END:
        return "%s ended turn" % actor_name, None, "end"
    if a < E.A_PROP:
        k = a - E.A_BANK
        return "%s banked %s ($%dM)" % (actor_name, CARD_DISPLAY[k][0], E.VALUE[k]), k, "bank"
    if a < E.A_MOVE:
        s = a - E.A_PROP
        c, o = divmod(s, 9)
        k = (6 + c) if o == 0 else (15 + o)
        if o == 0:
            return "%s played %s property" % (actor_name, COLOR_LABELS[c]), k, "prop"
        return "%s played %s on %s" % (actor_name, CARD_DISPLAY[k][0], COLOR_LABELS[c]), k, "prop"
    if a < E.A_PASSGO:
        s, c2 = divmod(a - E.A_MOVE, 10)
        k = slot_to_kind(s)
        return "%s moved %s from %s → %s" % (actor_name, CARD_DISPLAY[k][0], COLOR_LABELS[s // 9], COLOR_LABELS[c2]), k, "move"
    if a == E.A_PASSGO:
        return "%s played Pass Go (+2 cards)" % actor_name, 24, "action"
    if a < E.A_HOTEL:
        c = a - E.A_HOUSE
        return "%s built a House on %s (+$3M rent)" % (actor_name, COLOR_LABELS[c]), 31, "action"
    if a < E.A_DEBT:
        c = a - E.A_HOTEL
        return "%s built a Hotel on %s (+$4M rent)" % (actor_name, COLOR_LABELS[c]), 32, "action"
    if a < E.A_BDAY:
        return "%s played Debt Collector ($5M from %s)" % (actor_name, opp_name), 29, "attack"
    if a == E.A_BDAY:
        return "%s played It's My Birthday ($2M)" % actor_name, 30, "attack"
    if a < E.A_FORCED:
        _, s = divmod(a - E.A_SLY, 90)
        return "%s played Sly Deal targeting %s's %s" % (actor_name, opp_name, slot_card_label(s)), 27, "attack"
    if a < E.A_GIVE:
        _, s = divmod(a - E.A_FORCED, 90)
        return "%s played Forced Deal to take %s's %s" % (actor_name, opp_name, slot_card_label(s)), 28, "attack"
    if a < E.A_DEALB:
        s = a - E.A_GIVE
        return "%s gave %s in Forced Deal" % (actor_name, slot_card_label(s)), slot_to_kind(s), "give"
    if a < E.A_RENT2:
        _, c = divmod(a - E.A_DEALB, 10)
        return "%s played Deal Breaker targeting %s's %s set!" % (actor_name, opp_name, COLOR_LABELS[c]), 25, "attack"
    if a < E.A_RENTANY:
        x, d = divmod(a - E.A_RENT2, 3)
        k = 34 + x // 2
        c = E.RENT2[k][x % 2]
        amt = g.rent(p, c) << d
        mult = " (Double Rent!)" if d == 1 else (" (2× Double Rent!)" if d == 2 else "")
        return "%s charged $%dM %s Rent%s" % (actor_name, amt, COLOR_LABELS[c], mult), k, "attack"
    if a < E.A_JSN:
        x, d = divmod(a - E.A_RENTANY, 3)
        c, _ = divmod(x, 4)
        amt = g.rent(p, c) << d
        mult = " (Double Rent!)" if d == 1 else (" (2× Double Rent!)" if d == 2 else "")
        return "%s charged $%dM Wild Rent (%s)%s" % (actor_name, amt, COLOR_LABELS[c], mult), 39, "attack"
    if a == E.A_JSN:
        return "%s played Just Say No! 🛡️" % actor_name, 26, "jsn"
    if a == E.A_ACCEPT:
        return "%s accepted" % actor_name, None, "accept"
    if a < E.A_PAYSLOT:
        k = a - E.A_PAYBANK
        return "%s paid %s ($%dM) from bank" % (actor_name, CARD_DISPLAY[k][0], E.VALUE[k]), k, "pay"
    if a < E.A_PAYHOUSE:
        s = a - E.A_PAYSLOT
        k = slot_to_kind(s)
        return "%s paid %s ($%dM) from table" % (actor_name, slot_card_label(s), E.VALUE[k]), k, "pay"
    if a < E.A_PAYHOTEL:
        c = a - E.A_PAYHOUSE
        return "%s paid House ($3M) from %s" % (actor_name, COLOR_LABELS[c]), 31, "pay"
    if a < E.A_DISCARD:
        c = a - E.A_PAYHOTEL
        return "%s paid Hotel ($4M) from %s" % (actor_name, COLOR_LABELS[c]), 32, "pay"
    if a < E.A_PLHOUSE:
        # Never reveal opponent's discarded card kind in public log
        if actor_name == "You":
            k = a - E.A_DISCARD
            return "You discarded %s" % CARD_DISPLAY[k][0], k, "discard"
        return "%s discarded 1 card" % actor_name, None, "discard"
    if a < E.A_PLHOTEL:
        c = a - E.A_PLHOUSE
        return "%s placed loose House on %s" % (actor_name, COLOR_LABELS[c]), 31, "move"
    if a < E.A_PAYLHOUSE:
        c = a - E.A_PLHOTEL
        return "%s placed loose Hotel on %s" % (actor_name, COLOR_LABELS[c]), 32, "move"
    if a == E.A_PAYLHOUSE:
        return "%s paid loose House ($3M)" % actor_name, 31, "pay"
    if a == E.A_PAYLHOTEL:
        return "%s paid loose Hotel ($4M)" % actor_name, 32, "pay"
    if a < E.A_FORCEDL:
        _, b = divmod(a - E.A_SLYL, 2)
        return "%s played Sly Deal on %s's loose %s" % (actor_name, opp_name, "Hotel" if b else "House"), 27, "attack"
    if a < E.V6_ACTIONS:
        _, b = divmod(a - E.A_FORCEDL, 2)
        return "%s played Forced Deal on %s's loose %s" % (actor_name, opp_name, "Hotel" if b else "House"), 28, "attack"
    if a < E.A_PAYSLOTB:
        s, c2 = divmod(a - E.A_MOVEB, 10)
        k = slot_to_kind(s)
        return "%s moved %s (2nd set %s → %s)" % (actor_name, CARD_DISPLAY[k][0], COLOR_LABELS[s // 9], COLOR_LABELS[c2]), k, "move"
    if a < E.A_PAYHOUSEB:
        s = a - E.A_PAYSLOTB
        k = slot_to_kind(s)
        return "%s paid %s (2nd set, $%dM)" % (actor_name, slot_card_label(s), E.VALUE[k]), k, "pay"
    if a < E.A_PAYHOTELB:
        c = a - E.A_PAYHOUSEB
        return "%s paid House ($3M) from 2nd %s set" % (actor_name, COLOR_LABELS[c]), 31, "pay"
    if a < E.A_HOUSEB:
        c = a - E.A_PAYHOTELB
        return "%s paid Hotel ($4M) from 2nd %s set" % (actor_name, COLOR_LABELS[c]), 32, "pay"
    if a < E.A_HOTELB:
        c = a - E.A_HOUSEB
        return "%s built House on 2nd %s set" % (actor_name, COLOR_LABELS[c]), 31, "action"
    if a < E.A_PLHOUSEB:
        c = a - E.A_HOTELB
        return "%s built Hotel on 2nd %s set" % (actor_name, COLOR_LABELS[c]), 32, "action"
    if a < E.A_PLHOTELB:
        c = a - E.A_PLHOUSEB
        return "%s placed loose House on 2nd %s set" % (actor_name, COLOR_LABELS[c]), 31, "move"
    if a < E.A_DEALBB:
        c = a - E.A_PLHOTELB
        return "%s placed loose Hotel on 2nd %s set" % (actor_name, COLOR_LABELS[c]), 32, "move"
    if a < E.A_SWAP:
        _, c = divmod(a - E.A_DEALBB, 10)
        return "%s played Deal Breaker targeting %s's 2nd %s set!" % (actor_name, opp_name, COLOR_LABELS[c]), 25, "attack"
    if a < E.V62_ACTIONS:
        c, o1, o2 = E.SWAPS[a - E.A_SWAP]
        return "%s swapped %s cards between Main & 2nd set" % (actor_name, COLOR_LABELS[c]), None, "move"
    if a < E.A_MOVE_HOTEL:
        c1, c2 = E.MOVE_BLDG_PAIRS[a - E.A_MOVE_HOUSE]
        return "%s moved House from %s to %s" % (actor_name, COLOR_LABELS[c1], COLOR_LABELS[c2]), 31, "move"
    if a < E.A_LAY_HOMELESS:
        c1, c2 = E.MOVE_BLDG_PAIRS[a - E.A_MOVE_HOTEL]
        return "%s moved Hotel from %s to %s" % (actor_name, COLOR_LABELS[c1], COLOR_LABELS[c2]), 32, "move"
    if a == E.A_LAY_HOMELESS:
        return "%s played Rainbow Wild unattached" % actor_name, 16, "prop"
    if a < E.A_RELEASE_WANY:
        c = a - E.A_ATTACH_HOMELESS
        return "%s attached Rainbow Wild to %s" % (actor_name, COLOR_LABELS[c]), 16, "move"
    if a < E.A_SLY_HOMELESS:
        c = a - E.A_RELEASE_WANY
        return "%s released Rainbow Wild from %s" % (actor_name, COLOR_LABELS[c]), 16, "move"
    if a < E.A_FORCED_HOMELESS:
        return "%s played Sly Deal to steal %s's unattached Rainbow Wild!" % (actor_name, opp_name), 27, "attack"
    if a < E.A_GIVE_HOMELESS:
        return "%s played Forced Deal targeting %s's unattached Rainbow Wild!" % (actor_name, opp_name), 28, "attack"
    return "%s offered unattached Rainbow Wild in Forced Deal" % actor_name, 16, "action"


def describe_respond_prompt(g, human_seat, bot_label):
    """Clear English prompt for the RESPOND phase."""
    attacker = "You" if g.actor == human_seat else bot_label
    defender = "you" if g.pt == human_seat else bot_label
    if g.ptype == E.MONEY_T:
        base = "%s is charging %s $%dM" % (attacker, defender, g.owed)
    elif g.ptype == E.SLY_T:
        s_take = g.parg[0] if isinstance(g.parg, tuple) else int(g.parg)
        if s_take >= E.LOOSE_ARG:
            tgt = "loose %s" % ("Hotel" if (s_take - E.LOOSE_ARG) else "House")
        else:
            tgt = slot_card_label(s_take)
        base = "%s played Sly Deal targeting %s's %s" % (attacker, defender, tgt)
    elif g.ptype == E.FORCED_T:
        if isinstance(g.parg, tuple):
            s_take, s_give = g.parg[0], g.parg[1]
            tgt = ("loose %s" % ("Hotel" if (s_take - E.LOOSE_ARG) else "House")) if s_take >= E.LOOSE_ARG else slot_card_label(s_take)
            give_lbl = slot_card_label(s_give)
            base = "%s played Forced Deal: wants %s's %s in exchange for %s" % (attacker, defender, tgt, give_lbl)
        else:
            s_take = int(g.parg)
            tgt = ("loose %s" % ("Hotel" if (s_take - E.LOOSE_ARG) else "House")) if s_take >= E.LOOSE_ARG else slot_card_label(s_take)
            base = "%s played Forced Deal to swap for %s's %s" % (attacker, defender, tgt)
    elif g.ptype == E.DEALB_T:
        col = g.parg
        c = col % 10
        suf = " (2nd set)" if col >= 10 else ""
        base = "%s played Deal Breaker targeting %s's complete %s set%s!" % (attacker, defender, COLOR_LABELS[c], suf)
    else:
        base = "%s played an action" % attacker

    if g.jsn_n > 0:
        if g.jsn_n % 2 == 1:
            return "%s — blocked by Just Say No (%dx)! Counter with Just Say No or Accept the block?" % (base, g.jsn_n)
        return "%s — Just Say No countered (%dx)! Block again with Just Say No or Accept?" % (base, g.jsn_n)
    return "%s — play Just Say No to block, or Accept?" % base


def classify_legal_actions(g, human_seat, bot_label):
    """Group every legal action into clean click targets for the poker-table UI."""
    out = {
        "hand_actions": {},
        "board_actions": {"moves": [], "loose_placements": [], "swaps": []},
        "pay_actions": {"pay_bank": {}, "pay_table": [], "pay_loose": []},
        "respond_actions": None,
        "give_actions": [],
        "end_turn_action_id": None,
        "all_legal_count": 0,
    }
    if g.done or g.to_act != human_seat:
        return out

    la = g.legal_actions()
    out["all_legal_count"] = len(la)
    p = human_seat

    def add_hand(k, item):
        key = str(int(k))
        out["hand_actions"].setdefault(key, []).append(item)

    jsn_id = None
    accept_id = None

    for a in la:
        if a == E.A_END:
            out["end_turn_action_id"] = int(a)
        elif a < E.A_PROP:
            k = a - E.A_BANK
            add_hand(k, {
                "action_id": int(a), "category": "bank",
                "label": "Bank as $%dM" % E.VALUE[k],
                "summary": "Add %s to your bank ($%dM)" % (CARD_DISPLAY[k][0], E.VALUE[k]),
            })
        elif a < E.A_MOVE:
            s = a - E.A_PROP
            c, o = divmod(s, 9)
            k = (6 + c) if o == 0 else (15 + o)
            add_hand(k, {
                "action_id": int(a), "category": "prop", "color": int(c),
                "label": "Play to %s" % COLOR_LABELS[c],
                "summary": "Place %s into your %s column" % (CARD_DISPLAY[k][0], COLOR_LABELS[c]),
            })
        elif a < E.A_PASSGO:
            s, c2 = divmod(a - E.A_MOVE, 10)
            k = slot_to_kind(s)
            out["board_actions"]["moves"].append({
                "action_id": int(a), "pile": "A", "from_color": int(s // 9),
                "to_color": int(c2), "slot": int(s), "wild_kind": int(k),
                "label": "Move to %s" % COLOR_LABELS[c2],
            })
        elif a == E.A_PASSGO:
            add_hand(24, {
                "action_id": int(a), "category": "action",
                "label": "Play Pass Go (+2 cards)",
                "summary": "Draw 2 cards from the deck",
            })
        elif a < E.A_HOTEL:
            c = a - E.A_HOUSE
            add_hand(31, {
                "action_id": int(a), "category": "action", "color": int(c), "pile": "A",
                "label": "Build House on %s (+$3M)" % COLOR_LABELS[c],
                "summary": "Add House to your complete %s set" % COLOR_LABELS[c],
            })
        elif a < E.A_DEBT:
            c = a - E.A_HOTEL
            add_hand(32, {
                "action_id": int(a), "category": "action", "color": int(c), "pile": "A",
                "label": "Build Hotel on %s (+$4M)" % COLOR_LABELS[c],
                "summary": "Add Hotel to your housed %s set" % COLOR_LABELS[c],
            })
        elif a < E.A_BDAY:
            add_hand(29, {
                "action_id": int(a), "category": "action",
                "label": "Collect $5M from %s" % bot_label,
                "summary": "Force %s to pay you $5M" % bot_label,
            })
        elif a == E.A_BDAY:
            add_hand(30, {
                "action_id": int(a), "category": "action",
                "label": "Charge $2M Birthday",
                "summary": "Force %s to pay you $2M" % bot_label,
            })
        elif a < E.A_FORCED:
            _, s = divmod(a - E.A_SLY, 90)
            add_hand(27, {
                "action_id": int(a), "category": "action",
                "target_color": int(s // 9), "target_slot": int(s),
                "label": "Steal %s" % slot_card_label(s),
                "summary": "Sly Deal: take %s's %s" % (bot_label, slot_card_label(s)),
            })
        elif a < E.A_GIVE:
            _, s = divmod(a - E.A_FORCED, 90)
            add_hand(28, {
                "action_id": int(a), "category": "action",
                "target_color": int(s // 9), "target_slot": int(s),
                "label": "Take %s (then pick yours)" % slot_card_label(s),
                "summary": "Forced Deal: swap for %s's %s" % (bot_label, slot_card_label(s)),
            })
        elif a < E.A_DEALB:
            s = a - E.A_GIVE
            out["give_actions"].append({
                "action_id": int(a), "color": int(s // 9), "slot": int(s),
                "kind": int(slot_to_kind(s)),
                "label": "Give %s" % slot_card_label(s),
            })
        elif a < E.A_RENT2:
            _, c = divmod(a - E.A_DEALB, 10)
            add_hand(25, {
                "action_id": int(a), "category": "action",
                "target_color": int(c), "target_pile": "A",
                "label": "Steal %s Complete Set!" % COLOR_LABELS[c],
                "summary": "Deal Breaker: steal %s's %s set" % (bot_label, COLOR_LABELS[c]),
            })
        elif a < E.A_RENTANY:
            x, d = divmod(a - E.A_RENT2, 3)
            k = 34 + x // 2
            c = E.RENT2[k][x % 2]
            amt = g.rent(p, c) << d
            dtag = " (+ Double Rent)" if d == 1 else (" (+ 2× Double Rent)" if d == 2 else "")
            item = {
                "action_id": int(a), "category": "action", "color": int(c),
                "double_rent": int(d), "amount": int(amt),
                "label": "Charge $%dM %s%s" % (amt, COLOR_LABELS[c], dtag),
                "summary": "Charge %s $%dM rent for %s%s" % (bot_label, amt, COLOR_LABELS[c], dtag),
            }
            add_hand(k, item)
            if d > 0:
                add_hand(33, item)
        elif a < E.A_JSN:
            x, d = divmod(a - E.A_RENTANY, 3)
            c, _ = divmod(x, 4)
            amt = g.rent(p, c) << d
            dtag = " (+ Double Rent)" if d == 1 else (" (+ 2× Double Rent)" if d == 2 else "")
            item = {
                "action_id": int(a), "category": "action", "color": int(c),
                "double_rent": int(d), "amount": int(amt),
                "label": "Wild Rent $%dM %s%s" % (amt, COLOR_LABELS[c], dtag),
                "summary": "Charge %s $%dM wild rent for %s%s" % (bot_label, amt, COLOR_LABELS[c], dtag),
            }
            add_hand(39, item)
            if d > 0:
                add_hand(33, item)
        elif a == E.A_JSN:
            jsn_id = int(a)
        elif a == E.A_ACCEPT:
            accept_id = int(a)
        elif a < E.A_PAYSLOT:
            k = a - E.A_PAYBANK
            out["pay_actions"]["pay_bank"][str(int(k))] = {
                "action_id": int(a), "kind": int(k), "value": int(E.VALUE[k]),
                "label": "Pay %s ($%dM)" % (CARD_DISPLAY[k][0], E.VALUE[k]),
            }
        elif a < E.A_PAYHOUSE:
            s = a - E.A_PAYSLOT
            k = slot_to_kind(s)
            out["pay_actions"]["pay_table"].append({
                "action_id": int(a), "pile": "A", "color": int(s // 9), "slot": int(s),
                "kind": int(k), "value": int(E.VALUE[k]),
                "label": "Pay %s ($%dM)" % (slot_card_label(s), E.VALUE[k]),
            })
        elif a < E.A_PAYHOTEL:
            c = a - E.A_PAYHOUSE
            out["pay_actions"]["pay_table"].append({
                "action_id": int(a), "pile": "A", "color": int(c), "building": "house",
                "kind": 31, "value": 3, "label": "Pay House on %s ($3M)" % COLOR_LABELS[c],
            })
        elif a < E.A_DISCARD:
            c = a - E.A_PAYHOTEL
            out["pay_actions"]["pay_table"].append({
                "action_id": int(a), "pile": "A", "color": int(c), "building": "hotel",
                "kind": 32, "value": 4, "label": "Pay Hotel on %s ($4M)" % COLOR_LABELS[c],
            })
        elif a < E.A_PLHOUSE:
            k = a - E.A_DISCARD
            add_hand(k, {
                "action_id": int(a), "category": "discard",
                "label": "Discard %s" % CARD_DISPLAY[k][0],
                "summary": "Discard %s to get down to 7 cards" % CARD_DISPLAY[k][0],
            })
        elif a < E.A_PLHOTEL:
            c = a - E.A_PLHOUSE
            out["board_actions"]["loose_placements"].append({
                "action_id": int(a), "building": "house", "color": int(c), "pile": "A",
                "label": "Place loose House on %s" % COLOR_LABELS[c],
            })
        elif a < E.A_PAYLHOUSE:
            c = a - E.A_PLHOTEL
            out["board_actions"]["loose_placements"].append({
                "action_id": int(a), "building": "hotel", "color": int(c), "pile": "A",
                "label": "Place loose Hotel on %s" % COLOR_LABELS[c],
            })
        elif a == E.A_PAYLHOUSE:
            out["pay_actions"]["pay_loose"].append({
                "action_id": int(a), "building": "house", "value": 3, "label": "Pay loose House ($3M)",
            })
        elif a == E.A_PAYLHOTEL:
            out["pay_actions"]["pay_loose"].append({
                "action_id": int(a), "building": "hotel", "value": 4, "label": "Pay loose Hotel ($4M)",
            })
        elif a < E.A_FORCEDL:
            _, b = divmod(a - E.A_SLYL, 2)
            add_hand(27, {
                "action_id": int(a), "category": "action",
                "label": "Steal loose %s" % ("Hotel" if b else "House"),
                "summary": "Sly Deal: steal %s's loose %s" % (bot_label, "Hotel" if b else "House"),
            })
        elif a < E.V6_ACTIONS:
            _, b = divmod(a - E.A_FORCEDL, 2)
            add_hand(28, {
                "action_id": int(a), "category": "action",
                "label": "Swap for loose %s" % ("Hotel" if b else "House"),
                "summary": "Forced Deal: take %s's loose %s" % (bot_label, "Hotel" if b else "House"),
            })
        elif a < E.A_PAYSLOTB:
            s, c2 = divmod(a - E.A_MOVEB, 10)
            k = slot_to_kind(s)
            out["board_actions"]["moves"].append({
                "action_id": int(a), "pile": "B", "from_color": int(s // 9),
                "to_color": int(c2), "slot": int(s), "wild_kind": int(k),
                "label": "Move 2nd-set wild → %s" % COLOR_LABELS[c2],
            })
        elif a < E.A_PAYHOUSEB:
            s = a - E.A_PAYSLOTB
            k = slot_to_kind(s)
            out["pay_actions"]["pay_table"].append({
                "action_id": int(a), "pile": "B", "color": int(s // 9), "slot": int(s),
                "kind": int(k), "value": int(E.VALUE[k]),
                "label": "Pay %s (2nd set, $%dM)" % (slot_card_label(s), E.VALUE[k]),
            })
        elif a < E.A_PAYHOTELB:
            c = a - E.A_PAYHOUSEB
            out["pay_actions"]["pay_table"].append({
                "action_id": int(a), "pile": "B", "color": int(c), "building": "house",
                "kind": 31, "value": 3, "label": "Pay House on 2nd %s ($3M)" % COLOR_LABELS[c],
            })
        elif a < E.A_HOUSEB:
            c = a - E.A_PAYHOTELB
            out["pay_actions"]["pay_table"].append({
                "action_id": int(a), "pile": "B", "color": int(c), "building": "hotel",
                "kind": 32, "value": 4, "label": "Pay Hotel on 2nd %s ($4M)" % COLOR_LABELS[c],
            })
        elif a < E.A_HOTELB:
            c = a - E.A_HOUSEB
            add_hand(31, {
                "action_id": int(a), "category": "action", "color": int(c), "pile": "B",
                "label": "Build House on 2nd %s (+$3M)" % COLOR_LABELS[c],
                "summary": "Add House to your 2nd complete %s set" % COLOR_LABELS[c],
            })
        elif a < E.A_PLHOUSEB:
            c = a - E.A_HOTELB
            add_hand(32, {
                "action_id": int(a), "category": "action", "color": int(c), "pile": "B",
                "label": "Build Hotel on 2nd %s (+$4M)" % COLOR_LABELS[c],
                "summary": "Add Hotel to your 2nd housed %s set" % COLOR_LABELS[c],
            })
        elif a < E.A_PLHOTELB:
            c = a - E.A_PLHOUSEB
            out["board_actions"]["loose_placements"].append({
                "action_id": int(a), "building": "house", "color": int(c), "pile": "B",
                "label": "Place loose House on 2nd %s" % COLOR_LABELS[c],
            })
        elif a < E.A_DEALBB:
            c = a - E.A_PLHOTELB
            out["board_actions"]["loose_placements"].append({
                "action_id": int(a), "building": "hotel", "color": int(c), "pile": "B",
                "label": "Place loose Hotel on 2nd %s" % COLOR_LABELS[c],
            })
        elif a < E.A_SWAP:
            _, c = divmod(a - E.A_DEALBB, 10)
            add_hand(25, {
                "action_id": int(a), "category": "action",
                "target_color": int(c), "target_pile": "B",
                "label": "Steal 2nd %s Complete Set!" % COLOR_LABELS[c],
                "summary": "Deal Breaker: steal %s's 2nd %s set" % (bot_label, COLOR_LABELS[c]),
            })
        elif a < E.V62_ACTIONS:
            c, o1, o2 = E.SWAPS[a - E.A_SWAP]
            k1 = (6 + c) if o1 == 0 else (15 + o1)
            k2 = (6 + c) if o2 == 0 else (15 + o2)
            out["board_actions"]["swaps"].append({
                "action_id": int(a), "color": int(c), "from_o": int(o1), "to_o": int(o2),
                "label": "Swap %s ↔ %s (Main/2nd %s)" % (CARD_DISPLAY[k1][0], CARD_DISPLAY[k2][0], COLOR_LABELS[c]),
            })
        elif a < E.A_MOVE_HOTEL:
            c1, c2 = E.MOVE_BLDG_PAIRS[a - E.A_MOVE_HOUSE]
            out["board_actions"]["loose_placements"].append({
                "action_id": int(a), "building": "house", "color": int(c2), "pile": "A",
                "label": "Move House: %s → %s" % (COLOR_LABELS[c1], COLOR_LABELS[c2]),
            })
        elif a < E.A_LAY_HOMELESS:
            c1, c2 = E.MOVE_BLDG_PAIRS[a - E.A_MOVE_HOTEL]
            out["board_actions"]["loose_placements"].append({
                "action_id": int(a), "building": "hotel", "color": int(c2), "pile": "A",
                "label": "Move Hotel: %s → %s" % (COLOR_LABELS[c1], COLOR_LABELS[c2]),
            })
        elif a == E.A_LAY_HOMELESS:
            add_hand(16, {
                "action_id": int(a), "category": "prop",
                "label": "Play Unattached (Homeless)",
                "summary": "Play Rainbow Wild unattached on your table",
            })
        elif a < E.A_RELEASE_WANY:
            c = a - E.A_ATTACH_HOMELESS
            out["board_actions"]["swaps"].append({
                "action_id": int(a), "color": int(c),
                "label": "Attach Rainbow Wild → %s" % COLOR_LABELS[c],
            })
        elif a < E.A_SLY_HOMELESS:
            c = a - E.A_RELEASE_WANY
            out["board_actions"]["swaps"].append({
                "action_id": int(a), "color": int(c),
                "label": "Release Rainbow Wild from %s" % COLOR_LABELS[c],
            })
        elif a < E.A_FORCED_HOMELESS:
            add_hand(27, {
                "action_id": int(a), "category": "action",
                "label": "Steal Unattached Rainbow Wild",
                "summary": "Sly Deal: steal %s's unattached Rainbow Wild" % bot_label,
            })
        elif a < E.A_GIVE_HOMELESS:
            add_hand(28, {
                "action_id": int(a), "category": "action",
                "label": "Swap for Unattached Rainbow Wild",
                "summary": "Forced Deal: target %s's unattached Rainbow Wild" % bot_label,
            })
        else:
            out["give_actions"].append({
                "action_id": int(a), "card_kind": 16,
                "label": "Give Unattached Rainbow Wild",
            })

    if g.phase == E.RESPOND and (accept_id is not None or jsn_id is not None):
        out["respond_actions"] = {
            "jsn_action_id": jsn_id,
            "accept_action_id": accept_id,
            "prompt_text": describe_respond_prompt(g, human_seat, bot_label),
            "jsn_chain": int(g.jsn_n),
            "owed": int(g.owed) if g.ptype == E.MONEY_T else 0,
        }

    return out


def serialize_table(g, seat):
    """Serialize public board columns (Pile A + Pile B), bank, loose buildings, and set count."""
    t = g.tab[seat]
    columns = []
    for c in range(10):
        cards_a = []
        for o in range(9):
            cnt = int(t[c * 9 + o])
            if cnt > 0:
                k = (6 + c) if o == 0 else (15 + o)
                cards_a.append({
                    "slot": int(c * 9 + o), "offset": int(o), "kind": int(k),
                    "count": cnt, "is_wild": bool(o > 0), "value": int(E.VALUE[k]),
                    "name": CARD_DISPLAY[k][0],
                })
        cards_b = []
        for o in range(9):
            cnt = int(t[90 + c * 9 + o])
            if cnt > 0:
                k = (6 + c) if o == 0 else (15 + o)
                cards_b.append({
                    "slot": int(c * 9 + o), "offset": int(o), "kind": int(k),
                    "count": cnt, "is_wild": bool(o > 0), "value": int(E.VALUE[k]),
                    "name": CARD_DISPLAY[k][0],
                })
        if cards_a or cards_b:
            columns.append({
                "color": int(c),
                "name": COLOR_LABELS[c],
                "hex": COLOR_HEX[c],
                "need": int(E.SIZE[c]),
                "rent_ladder": list(E.RENT[c]),
                "pile_a": {
                    "cards": cards_a,
                    "count": sum(x["count"] for x in cards_a),
                    "complete": bool(g.pile_complete(seat, c)),
                    "houses": int(g.house[seat][c]),
                    "hotels": int(g.hotel[seat][c]),
                    "rent": int(g._pile_rent(seat, c)),
                },
                "pile_b": {
                    "cards": cards_b,
                    "count": sum(x["count"] for x in cards_b),
                    "complete": bool(g.pile_complete(seat, 10 + c)),
                    "houses": int(g.house[seat][10 + c]),
                    "hotels": int(g.hotel[seat][10 + c]),
                    "rent": int(g._pile_rent(seat, 10 + c)),
                } if cards_b else None,
            })

    bank_cards = []
    bank_total = 0
    for k in range(E.N_KINDS):
        cnt = int(g.bank[seat][k])
        if cnt > 0:
            v = int(E.VALUE[k])
            bank_total += cnt * v
            bank_cards.append({
                "kind": int(k), "name": CARD_DISPLAY[k][0],
                "value": v, "count": cnt, "group": CARD_DISPLAY[k][1],
            })
    bank_cards.sort(key=lambda x: (-x["value"], x["kind"]))

    return {
        "sets": int(g.sets(seat)),
        "columns": columns,
        "bank": bank_cards,
        "bank_total": int(bank_total),
        "loose_houses": int(g.loose[seat][0]),
        "loose_hotels": int(g.loose[seat][1]),
    }


class GameSession:
    def __init__(self, game_id, bot_id=DEFAULT_BOT_ID, seat_pref="random", seed=None,
                 h_bot=None, h_human=None, think_depth="deep"):
        self.game_id = game_id
        self.bot_id = bot_id if bot_id in BOT_SPEC_MAP else DEFAULT_BOT_ID
        self.think_depth = think_depth if think_depth in THINK_PRESET_MAP else "deep"
        self.seed = int(seed) if seed is not None else random.randint(1, 2_000_000_000)
        if seat_pref == "first":
            self.human_seat = 0
        elif seat_pref == "second":
            self.human_seat = 1
        else:
            self.human_seat = random.choice([0, 1])
        self.bot_seat = 1 - self.human_seat
        self.g = E.Deal(n_players=2, seed=self.seed, playmdeal_classic=True)
        self.hist = net_mod.PyHistTracker(E)
        # Strictly separate per-seat GRU hidden states:
        #   - h_bot   : bot opponent's hidden state, stepped ONLY on bot_seat obs
        #   - h_human : coach (champ_2p) hidden state, stepped ONLY on human_seat obs
        # NEVER shared or cross-mutated!
        self.h_bot = h_bot
        self.h_human = h_human
        # Shared 3.0s-per-turn budget clock for Grandmaster MCTS
        self.bot_turn_key = None
        self.bot_turn_deadline = None
        self.bot_turn_elapsed_s = 0.0
        self.bot_turn_worlds = 0
        self.bot_turn_sims = 0
        self.mcts_wave_counter = 0
        self.log = []
        self.event_seq = 0
        self.last_public_card = None
        self.last_event = None
        self.recorded_result = False
        self.created_at = time.time()
        self.updated_at = self.created_at

    def bot_label(self):
        return BOT_SPEC_MAP[self.bot_id]["short"]

    def apply_action(self, a, is_bot=False, latency_ms=None, search_info=None):
        g = self.g
        actor_name = self.bot_label() if is_bot else "You"
        opp_name = "You" if is_bot else self.bot_label()
        text, card_kind, cat = describe_action_plain(g, a, actor_name, opp_name)
        turn_num = int(g.turn_count)

        # CRITICAL: Record public history BEFORE g.step(a) — bit-exact PyHistTracker contract!
        self.hist.record(g, a)
        g.step(a)

        self.event_seq += 1
        if card_kind is not None and cat != "discard":
            self.last_public_card = int(card_kind)
        ev = {
            "seq": self.event_seq,
            "turn": turn_num,
            "actor": "bot" if is_bot else "you",
            "text": text,
            "card_kind": card_kind,
            "category": cat,
            "latency_ms": latency_ms,
            "search": search_info,
        }
        self.log.append(ev)
        if len(self.log) > 120:
            self.log = self.log[-120:]
        self.last_event = ev
        self.updated_at = time.time()
        return ev

    def to_state_dict(self, scoreboard):
        """Sanitized public + human-hand state. NEVER exposes opponent hand cards or deck order!"""
        g = self.g
        hs = self.human_seat
        bs = self.bot_seat

        # Human's own hand expanded cleanly (sorted by group/color/value for poker-fan readability)
        hand_cards = []
        group_order = {"prop": 0, "wild": 1, "action": 2, "rent": 3, "money": 4}
        for k in range(E.N_KINDS):
            cnt = int(g.hand[hs][k])
            if cnt > 0:
                meta = ALL_CARD_META[k]
                for idx in range(cnt):
                    hand_cards.append({
                        "uid": "%d_%d" % (k, idx),
                        **meta,
                    })
        hand_cards.sort(key=lambda c: (group_order.get(c["group"], 9), c["kind"]))

        # Opponent hand count ONLY — NEVER card kinds!
        opp_hand_count = int(sum(g.hand[bs]))

        winner_side = None
        if g.done:
            if g.winner == hs:
                winner_side = "you"
            elif g.winner == bs:
                winner_side = "bot"
            else:
                winner_side = "draw"

        phase_name = E.PHASE_NAMES[g.phase]
        whose_turn = "you" if g.turn == hs else "bot"
        who_to_act = None if g.done else ("you" if g.to_act == hs else "bot")

        return {
            "game_id": self.game_id,
            "bot_id": self.bot_id,
            "bot_info": BOT_SPEC_MAP[self.bot_id],
            "human_seat": hs,
            "bot_seat": bs,
            "turn_count": int(g.turn_count),
            "whose_turn": whose_turn,
            "who_to_act": who_to_act,
            "phase": phase_name,
            "plays_left": int(g.plays),
            "wild_moves_left": int(g.wild_left),
            "owed": int(g.owed) if g.phase == E.PAY else 0,
            "done": bool(g.done),
            "winner": winner_side,
            "deck_count": int(len(g.deck)),
            "discard_count": int(g.n_disc),
            "last_public_card": ALL_CARD_META[self.last_public_card] if self.last_public_card is not None else None,
            "last_event": self.last_event,
            "you": {
                "hand": hand_cards,
                "hand_count": len(hand_cards),
                **serialize_table(g, hs),
            },
            "opp": {
                "hand_count": opp_hand_count,
                **serialize_table(g, bs),
            },
            "legal": classify_legal_actions(g, hs, self.bot_label()),
            "log": self.log[-40:],
            "think_depth": self.think_depth,
            "think_preset": THINK_PRESET_MAP[self.think_depth],
            "think_presets": THINK_PRESETS,
            "scoreboard": scoreboard,
            "bots": getattr(self, "_available_bots", BOT_SPECS),
            "hardware": getattr(self, "_hardware_label", ""),
        }


class ArenaApp:
    def __init__(self, models_dir, device="cpu", mcts_device="auto", default_depth=None):
        self.registry = ModelRegistry(models_dir, device=device, mcts_device=mcts_device)
        self.games = {}
        self.default_game_id = None
        self.lock = threading.Lock()
        self.scoreboard = {b["id"]: {"wins": 0, "losses": 0, "draws": 0} for b in BOT_SPECS}
        self.device = self.registry.device
        self.mcts_device = self.registry.mcts_device
        self.default_bot_id = self.registry.default_bot_id
        self.default_think_depth = (
            default_depth if default_depth in THINK_PRESET_MAP else self.registry.default_think_depth
        )
        # Preload Coach (if present) + default Champion at default search depth
        if self.registry.has_coach:
            self.registry.get(COACH_BOT_ID)
        def_spec = BOT_SPEC_MAP[self.default_bot_id]
        if def_spec["type"] == "mcts":
            self.registry.get_mcts(self.default_bot_id, think_depth=self.default_think_depth)
        elif def_spec["type"] == "nn":
            self.registry.get(self.default_bot_id)

    def _record_done(self, sess):
        if sess.g.done and not sess.recorded_result:
            sess.recorded_result = True
            sb = self.scoreboard[sess.bot_id]
            if sess.g.winner == sess.human_seat:
                sb["wins"] += 1
            elif sess.g.winner == sess.bot_seat:
                sb["losses"] += 1
            else:
                sb["draws"] += 1

    def new_game(self, bot_id=None, seat_pref="random", seed=None, think_depth=None):
        avail_ids = {b["id"] for b in self.registry.available_bots}
        if not bot_id or bot_id not in avail_ids:
            bot_id = self.default_bot_id
        depth = think_depth if think_depth in THINK_PRESET_MAP else self.default_think_depth
        btype = BOT_SPEC_MAP[bot_id]["type"]
        if btype == "nn":
            self.registry.get(bot_id)
        elif btype == "mcts":
            self.registry.get_mcts(bot_id, think_depth=depth)
        h_bot = self.registry.init_hidden(bot_id, think_depth=depth)
        h_human = self.registry.init_hidden(COACH_BOT_ID) if self.registry.has_coach else None
        gid = uuid.uuid4().hex[:10]
        sess = GameSession(
            gid, bot_id=bot_id, seat_pref=seat_pref, seed=seed,
            h_bot=h_bot, h_human=h_human, think_depth=depth,
        )
        sess._available_bots = self.registry.available_bots
        sess._hardware_label = self.registry.hardware_label
        with self.lock:
            self.games[gid] = sess
            self.default_game_id = gid
            if len(self.games) > 64:
                oldest = sorted(self.games.items(), key=lambda kv: kv[1].updated_at)[:-32]
                for k, _ in oldest:
                    del self.games[k]
            return sess.to_state_dict(self.scoreboard)

    def set_depth(self, game_id, think_depth):
        """Live-switch EPIMC search depth mid-game without resetting the board or GRU state."""
        if think_depth not in THINK_PRESET_MAP:
            raise ValueError("Unknown think_depth=%s" % think_depth)
        sess = self.get_session(game_id)
        if sess is None:
            raise KeyError("Unknown game_id")
        spec = BOT_SPEC_MAP[sess.bot_id]
        if spec["type"] == "mcts":
            self.registry.get_mcts(sess.bot_id, think_depth=think_depth)
        with self.lock:
            sess.think_depth = think_depth
            sess.updated_at = time.time()
            return sess.to_state_dict(self.scoreboard)

    def reset_score(self, game_id=None, bot_id=None):
        """Reset scoreboard counters to 0-0 without disturbing any active game board."""
        with self.lock:
            if bot_id and bot_id in self.scoreboard:
                self.scoreboard[bot_id] = {"wins": 0, "losses": 0, "draws": 0}
            else:
                for bid in self.scoreboard:
                    self.scoreboard[bid] = {"wins": 0, "losses": 0, "draws": 0}
            gid = game_id or self.default_game_id
            sess = self.games.get(gid) if gid else None
            return {
                "ok": True,
                "scoreboard": {k: dict(v) for k, v in self.scoreboard.items()},
                "state": sess.to_state_dict(self.scoreboard) if sess is not None else None,
            }

    def get_session(self, game_id=None):
        with self.lock:
            gid = game_id or self.default_game_id
            if gid and gid in self.games:
                return self.games[gid]
        return None

    def state(self, game_id=None):
        sess = self.get_session(game_id)
        if sess is None:
            return self.new_game()
        with self.lock:
            return sess.to_state_dict(self.scoreboard)

    def human_act(self, game_id, action_id):
        sess = self.get_session(game_id)
        if sess is None:
            raise KeyError("Unknown game_id")
        with self.lock:
            g = sess.g
            if g.done:
                raise ValueError("Game is already over")
            if g.to_act != sess.human_seat:
                raise ValueError("Not your turn to act")
            la = g.legal_actions()
            a = int(action_id)
            if a not in la:
                raise ValueError("Illegal action_id=%d" % a)
            if self.registry.has_coach:
                sess.h_human = self.registry.advance_h(
                    COACH_BOT_ID, g, sess.hist, sess.human_seat, sess.h_human
                )
            ev = sess.apply_action(a, is_bot=False)
            self._record_done(sess)
            return {"event": ev, "state": sess.to_state_dict(self.scoreboard)}

    def _compute_mcts_decision_budget(self, sess):
        """Allocate time slice from the active Think Depth preset per-turn clock."""
        g = sess.g
        preset = THINK_PRESET_MAP.get(sess.think_depth, THINK_PRESET_MAP["deep"])
        turn_budget = float(preset["turn_budget_s"])
        off_turn_budget = float(preset["off_turn_budget_s"])
        now = time.perf_counter()

        if g.turn != sess.bot_seat:
            return off_turn_budget, False, turn_budget, off_turn_budget

        tkey = (int(g.turn_count), int(g.turn))
        if sess.bot_turn_key != tkey:
            sess.bot_turn_key = tkey
            sess.bot_turn_deadline = now + turn_budget
            sess.bot_turn_elapsed_s = 0.0
            sess.bot_turn_worlds = 0
            sess.bot_turn_sims = 0

        rem_compute = max(0.0, turn_budget - sess.bot_turn_elapsed_s)
        if rem_compute <= 0.06:
            return 0.01, True, turn_budget, off_turn_budget

        if g.phase == E.PLAY:
            pl = int(g.plays)
            if pl >= 3:
                alloc = rem_compute / 3.0
            elif pl == 2:
                alloc = rem_compute / 2.0
            elif pl == 1:
                alloc = rem_compute * 0.85
            else:
                alloc = min(rem_compute, max(0.15, turn_budget * 0.12))
        else:
            alloc = min(rem_compute, max(0.25, turn_budget * 0.25))
        return max(0.04, min(alloc, rem_compute - 0.03 if rem_compute > 0.08 else rem_compute)), True, turn_budget, off_turn_budget

    def bot_step(self, game_id):
        sess = self.get_session(game_id)
        if sess is None:
            raise KeyError("Unknown game_id")
        with self.lock:
            g = sess.g
            if g.done:
                return {"acted": False, "state": sess.to_state_dict(self.scoreboard)}
            if g.to_act != sess.bot_seat:
                return {"acted": False, "state": sess.to_state_dict(self.scoreboard)}

            spec = BOT_SPEC_MAP[sess.bot_id]
            search_info = None
            if spec["type"] == "mcts":
                budget_s, on_own_turn, turn_budget, off_budget = self._compute_mcts_decision_budget(sess)
                sess.mcts_wave_counter += 1
                seed_base = (sess.seed * 131 + sess.mcts_wave_counter * 1000003) & 0x7FFFFFFF
                a, top3, dt_ms, h_next, sinfo = self.registry.predict_mcts(
                    sess.bot_id, g, sess.hist, sess.bot_seat,
                    budget_s=budget_s, h_prev=sess.h_bot, seed_base=seed_base,
                    think_depth=sess.think_depth,
                )
                sess.h_bot = h_next
                if on_own_turn:
                    sess.bot_turn_elapsed_s += dt_ms / 1000.0
                    sess.bot_turn_worlds += int(sinfo["worlds"])
                    sess.bot_turn_sims += int(sinfo["sims"])
                    sinfo["turn_elapsed_s"] = round(sess.bot_turn_elapsed_s, 2)
                    sinfo["turn_budget_s"] = turn_budget
                    sinfo["turn_worlds"] = int(sess.bot_turn_worlds)
                    sinfo["turn_sims"] = int(sess.bot_turn_sims)
                else:
                    sinfo["turn_elapsed_s"] = round(dt_ms / 1000.0, 2)
                    sinfo["turn_budget_s"] = off_budget
                    sinfo["off_turn"] = True
                search_info = sinfo
            else:
                a, top3, dt_ms, h_next = self.registry.predict(
                    sess.bot_id, g, sess.hist, sess.bot_seat, greedy=True, h_prev=sess.h_bot
                )
                sess.h_bot = h_next

            ev = sess.apply_action(a, is_bot=True, latency_ms=dt_ms, search_info=search_info)
            self._record_done(sess)
            return {
                "acted": True,
                "bot_action": {
                    "action_id": int(a),
                    "text": ev["text"],
                    "card_kind": ev["card_kind"],
                    "category": ev["category"],
                    "latency_ms": dt_ms,
                    "search": search_info,
                },
                "state": sess.to_state_dict(self.scoreboard),
            }

    def coach_hint(self, game_id):
        sess = self.get_session(game_id)
        if sess is None:
            raise KeyError("Unknown game_id")
        with self.lock:
            g = sess.g
            if g.done or g.to_act != sess.human_seat or not self.registry.has_coach:
                return {"hints": [], "latency_ms": 0.0}
            _, top3, dt_ms, _ = self.registry.predict(
                COACH_BOT_ID, g, sess.hist, sess.human_seat, greedy=True, h_prev=sess.h_human
            )
            hints = []
            for a, prob in top3:
                text, card_kind, cat = describe_action_plain(g, a, "You", sess.bot_label())
                hints.append({
                    "action_id": int(a),
                    "prob": round(float(prob) * 100.0, 1),
                    "text": text,
                    "card_kind": card_kind,
                    "category": cat,
                })
            return {"hints": hints, "latency_ms": dt_ms, "coach": BOT_SPEC_MAP[COACH_BOT_ID]["name"]}


def make_handler(app, index_path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            # Keep logs concise
            sys.stdout.write("[http] %s - %s\n" % (self.address_string(), fmt % args))
            sys.stdout.flush()

        def _send_json(self, code, payload):
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self):
            n = int(self.headers.get("Content-Length", "0") or "0")
            if n <= 0:
                return {}
            body = self.rfile.read(n)
            return json.loads(body.decode("utf-8"))

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                try:
                    with open(index_path, "rb") as f:
                        raw = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(raw)
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return
            if u.path.startswith("/cards/"):
                fname = os.path.basename(u.path[len("/cards/"):])
                if not fname or not fname.endswith(".jpg") or "/" in fname or ".." in fname:
                    self._send_json(400, {"error": "invalid card filename"})
                    return
                fpath = os.path.join(os.path.dirname(index_path), "card-refs", "cards", fname)
                if not os.path.isfile(fpath):
                    self._send_json(404, {"error": "card image not found"})
                    return
                try:
                    with open(fpath, "rb") as f:
                        raw = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Cache-Control", "public, max-age=86400")
                    self.end_headers()
                    self.wfile.write(raw)
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return
            if u.path == "/api/health":
                self._send_json(200, {
                    "ok": True,
                    "default_bot": app.default_bot_id,
                    "default_think_depth": app.default_think_depth,
                    "device": app.device,
                    "mcts_device": app.mcts_device,
                    "hardware": app.registry.hardware_label,
                    "loaded_models": app.registry.meta,
                    "bots": app.registry.available_bots,
                    "think_presets": THINK_PRESETS,
                })
                return
            if u.path == "/api/state":
                qs = parse_qs(u.query)
                gid = qs.get("game_id", [None])[0]
                try:
                    self._send_json(200, app.state(gid))
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self):
            u = urlparse(self.path)
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(400, {"error": "Invalid JSON: %s" % exc})
                return
            try:
                if u.path == "/api/new":
                    res = app.new_game(
                        bot_id=body.get("bot_id"),
                        seat_pref=body.get("seat_pref", "random"),
                        seed=body.get("seed"),
                        think_depth=body.get("think_depth"),
                    )
                    self._send_json(200, res)
                    return
                if u.path == "/api/set_depth":
                    res = app.set_depth(
                        body.get("game_id"),
                        body.get("think_depth"),
                    )
                    self._send_json(200, res)
                    return
                if u.path == "/api/act":
                    res = app.human_act(body.get("game_id"), body.get("action_id"))
                    self._send_json(200, res)
                    return
                if u.path == "/api/bot_step":
                    res = app.bot_step(body.get("game_id"))
                    self._send_json(200, res)
                    return
                if u.path == "/api/hint":
                    res = app.coach_hint(body.get("game_id"))
                    self._send_json(200, res)
                    return
                if u.path == "/api/reset_score":
                    res = app.reset_score(
                        game_id=body.get("game_id"),
                        bot_id=body.get("bot_id"),
                    )
                    self._send_json(200, res)
                    return
                self._send_json(404, {"error": "not found"})
            except KeyError as exc:
                self._send_json(404, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Human-vs-Bot 2p Monopoly Deal Poker-Table Server")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8180)
    ap.add_argument("--models-dir", default=os.path.join(HERE, "models"))
    ap.add_argument("--device", default="cpu", choices=("auto", "cpu", "mps", "cuda"))
    ap.add_argument("--mcts-device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    ap.add_argument("--depth", default=None, choices=("fast", "balanced", "deep", "max"))
    args = ap.parse_args()

    index_path = os.path.join(HERE, "index.html")
    app = ArenaApp(
        models_dir=args.models_dir,
        device=args.device,
        mcts_device=args.mcts_device,
        default_depth=args.depth,
    )
    print(
        "Hardware: %s | Default bot: %s | Default depth: %s"
        % (app.registry.hardware_label, app.default_bot_id, app.default_think_depth),
        flush=True,
    )
    print("Loaded default champion:", app.registry.meta.get(app.default_bot_id), flush=True)
    if app.registry.has_coach:
        print("Loaded raw coach champ_2p:", app.registry.meta.get(COACH_BOT_ID), flush=True)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(app, index_path))
    print("Human Arena listening on http://%s:%d" % (args.host, args.port), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
