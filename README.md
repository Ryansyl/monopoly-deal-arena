# Monopoly Deal 1v1 Arena

Play live 1v1 Monopoly Deal against our strongest neural + C++17 search champions in a clean browser poker-table UI, powered by exact **PlayMDeal Classic** rules (`engine_v62`), 16-step public history tracking, per-seat GRU memory, and multi-wave **Committed EPIMC v3h** search.

Runs natively on **macOS Apple Silicon (Metal / MPS)**, **Windows 10/11 (NVIDIA CUDA & CPU)**, and **Linux (NVIDIA CUDA & CPU)**.

## Opponents Included

| Opponent | Strength | Architecture & Search | Best For |
| --- | --- | --- | --- |
| **Fair 4M-C3-KLPPO Ensemble** *(default)* | **2059 Elo** (#1 Champion) | 4-model weighted ensemble (`0.30 XL30-XXL + 0.25 XL26 + 0.25 XL27 + 0.20 XL29-EMA`) + C++17 Committed EPIMC v3h | Peak strength on Apple Silicon / NVIDIA GPU |
| **XL30-XXL Grandmaster EPIMC** | **2050 Elo** | Single-network `XL30-XXL-C3-KLPPO` (92.25M params, `xxl12` + `GRU(768)` + `derived_v5`) + C++17 Committed EPIMC v3h | ~3× faster per wave & lighter RAM/VRAM (also the `--lite` install) |
| **XL30-XXL Instant** | #1 Raw Neural | Pure neural actor (`<20 ms`/move), also powers **Coach Hints** | Instant games & move-by-move coaching |
| **Rule Bot v2** | **1748 Elo** | Built-in non-ML strategic baseline | Fast warm-up games |

## Search Depth Presets (Optimized for Every Machine)

Switch search depth anytime in the **New game** menu — including **live mid-game** without resetting your board or GRU state. All depth presets share the same loaded network weights in memory with **zero duplicate RAM/VRAM**.

| Preset | Budget / Turn | EPIMC Tree Config | Recommended Hardware |
| --- | --- | --- | --- |
| **Fast · 1s** | `1.0s` (`0.35s` off-turn) | `K=32`, `B0=8`, `B1=3`, `d3=off`, `120` CFR iters | **CPU-only laptops** *(auto-default on CPU)* |
| **Balanced · 2s** | `2.0s` (`0.55s` off-turn) | `K=48`, `B0=9`, `B1=4`, `opp_b1=3`, `d3=on`, `160` iters | Mid-range laptops, older GPUs, brisk Metal/CUDA play |
| **Deep · 3.5s** | `3.5s` (`0.80s` off-turn) | `K=64`, `B0=10`, `B1=4`, `opp_b1=4`, `d3=on`, `200` iters | **Apple Silicon (Metal) & NVIDIA CUDA** *(auto-default on GPU/MPS)* |
| **Max · 6s** | `6.0s` (`1.25s` off-turn) | `K=64`, full EPIMC v3h, up to 160 waves | Maximum strength & endgame analysis |

> **Tip for lower-RAM or CPU-only machines:** Use the `--lite` (`-Lite` on Windows) install flag to download only the single `XL30-XXL` checkpoint (`353 MB` instead of `~941 MB`), and play **XL30-XXL EPIMC** on **Fast · 1s** or **Balanced · 2s** — it runs ~3× faster per wave than the 4-model ensemble while still playing at 2050 Elo grandmaster strength!

---

## Quick Start

### macOS (Apple Silicon Metal / Intel) & Linux (NVIDIA CUDA / CPU)

**Prerequisites:** Python `3.10+` and a C++17 compiler (`xcode-select --install` on macOS, or `sudo apt install build-essential` on Ubuntu/Debian).

```bash
git clone https://github.com/Ryansyl/monopoly-deal-arena.git
cd monopoly-deal-arena

# Full 4-Model Ensemble (~941 MB, 2059 Elo) — auto-enables Apple Metal (MPS) or Linux CUDA:
./setup.sh

# Or Lite Single-Model install (353 MB, 2050 Elo — ideal for laptops / low RAM):
# ./setup.sh --lite

# Launch the arena:
./run.sh
```

Then open **http://localhost:8180/** in your browser.

---

### Windows 10 / 11 (NVIDIA CUDA & CPU)

**Prerequisites:**
1. **Python 3.10+** (checked *"Add Python to PATH"* during installation).
2. **Microsoft C++ Build Tools (VS 2022)** (free, required once to compile `mcts_cpp/mcts_ext.pyd`):
   ```powershell
   winget install Microsoft.VisualStudio.2022.BuildTools --override "--quiet --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
   ```
   *(Open a fresh PowerShell terminal after installing Build Tools — `setup_mcts.py` finds Visual Studio automatically!)*

```powershell
git clone https://github.com/Ryansyl/monopoly-deal-arena.git
cd monopoly-deal-arena

# Full 4-Model Ensemble (~941 MB, 2059 Elo) — auto-detects NVIDIA GPU for CUDA PyTorch:
.\setup.ps1

# Or Lite Single-Model install (353 MB, 2050 Elo):
# .\setup.ps1 -Lite

# Or force CPU-only PyTorch:
# .\setup.ps1 -CpuOnly

# Launch the arena:
.\run.ps1
```

Then open **http://localhost:8180/** in your browser.

---

## Launch Options

### macOS / Linux (`./run.sh`)
```bash
# Custom port, explicit accelerator, or default starting depth:
PORT=8080 MCTS_DEVICE=auto DEPTH=deep ./run.sh

# Force CPU mode with Fast 1s search:
MCTS_DEVICE=cpu DEPTH=fast ./run.sh
```

### Windows (`.\run.ps1`)
```powershell
# Custom port, explicit CUDA/CPU device, or default depth:
.\run.ps1 -Port 8080 -MctsDevice cuda -Depth deep

# Force CPU mode with Fast 1s search:
.\run.ps1 -MctsDevice cpu -Depth fast
```

## Verify Your Installation

Run the built-in end-to-end smoke test (verifies hardware detection, 4M Ensemble & XL30-XXL search across depth presets, Coach Hints, and zero hidden-info leakage):

```bash
# macOS / Linux
.venv/bin/python smoke_test.py

# Windows
.venv\Scripts\python.exe smoke_test.py
```

## Architecture Overview

- `server.py` — Zero-leakage 2-player game server, shared-weight `ModelRegistry` (CUDA / Metal MPS / CPU), 4-preset EPIMC time manager, and Coach Hint API.
- `index.html` — Self-contained interactive poker-table web UI with clickable hand/board targets, live search-depth switching, Coach Hints, and turn log.
- `deal/engine_v62.py` & `deal/compact_actions.py` — Exact PlayMDeal Classic 2-player Monopoly Deal engine (`750` compact actions).
- `deal/train/net.py` — PyTorch policy/value neural architecture (`xxl12`/`xl`, FlashAttention 16-step public history, per-seat GRU, `derived_v5` features).
- `mcts_cpp/` — Cross-platform C++17 + pybind11 Committed EPIMC v3h engine (`deal_core.hpp`, `committed_core.hpp`, `mcts_core.hpp`, `mcts_ext.cpp`, `epimc_searcher.py`, `ensemble_searcher.py`, `setup_mcts.py`).
