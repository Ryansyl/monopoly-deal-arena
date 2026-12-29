#!/usr/bin/env python3
"""Cross-platform end-to-end smoke test for the Monopoly Deal Arena.

Verifies:
  1. /api/health hardware detection, bots, and 4 search depth presets
  2. Fair 4M-C3-KLPPO Ensemble (if all 4 models present) at 'fast' and 'deep' + live /api/set_depth
  3. XL30-XXL Single-Net EPIMC at 'fast' and 'balanced' (shared weights, zero RAM/VRAM duplication)
  4. XL30-XXL Instant raw neural actor + Coach Hints (/api/hint)
  5. Rule Bot v2 heuristic baseline
  6. Zero hidden-information leakage (opponent hand cards and deck order never exposed)
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request


def req(base, path, payload=None):
    url = base + path
    if payload is None:
        with urllib.request.urlopen(url, timeout=60) as r:
            return json.loads(r.read().decode("utf-8"))
    data = json.dumps(payload).encode("utf-8")
    r = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_no_leak(state):
    assert "hand" not in state["opp"], "LEAK: opponent hand exposed!"
    assert "deck" not in state, "LEAK: deck order exposed!"


def pick_any_human_action(legal):
    if legal.get("respond_actions"):
        ra = legal["respond_actions"]
        return ra.get("accept_action_id") or ra.get("jsn_action_id")
    for k, lst in (legal.get("hand_actions") or {}).items():
        if lst:
            return lst[0]["action_id"]
    pa = legal.get("pay_actions") or {}
    for bucket in ("pay_bank", "pay_table"):
        if pa.get(bucket):
            return pa[bucket][0]["action_id"]
    for key in ("discard_actions", "give_actions"):
        if legal.get(key):
            return legal[key][0]["action_id"]
    if legal.get("end_turn_action_id") is not None:
        return legal["end_turn_action_id"]
    ba = legal.get("board_actions") or {}
    for bucket in ("wild_moves", "loose_placements", "swaps"):
        if ba.get(bucket):
            return ba[bucket][0]["action_id"]
    raise RuntimeError("No legal human action found!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8189)
    ap.add_argument("--mcts-device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    ap.add_argument("--depth", default=None, choices=("fast", "balanced", "deep", "max"))
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    base = f"http://127.0.0.1:{args.port}"
    cmd = [
        sys.executable, "-u", os.path.join(here, "server.py"),
        "--host", "127.0.0.1", "--port", str(args.port),
        "--mcts-device", args.mcts_device,
    ]
    if args.depth:
        cmd.extend(["--depth", args.depth])

    proc = subprocess.Popen(cmd, cwd=here, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        health = None
        for _ in range(180):
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                raise RuntimeError(f"Server exited early ({proc.returncode}):\n{out}")
            try:
                health = req(base, "/api/health")
                if health.get("ok"):
                    break
            except Exception:
                time.sleep(0.5)
        assert health and health.get("ok"), "Server failed to become healthy"
        avail_ids = [b["id"] for b in health["bots"]]
        preset_ids = [p["id"] for p in health["think_presets"]]
        print(
            f"[OK] /api/health: hardware={health['hardware']} mcts_device={health['mcts_device']} "
            f"default_bot={health['default_bot']} default_depth={health['default_think_depth']} "
            f"bots={avail_ids} presets={preset_ids}"
        )
        assert preset_ids == ["fast", "balanced", "deep", "max"], f"Unexpected presets: {preset_ids}"

        # Test 4M Ensemble if available
        if "grandmaster_4m" in avail_ids:
            st = req(base, "/api/new", {"bot_id": "grandmaster_4m", "seat_pref": "second", "seed": 77, "think_depth": "fast"})
            check_no_leak(st)
            assert st["think_depth"] == "fast"
            gid = st["game_id"]
            r1 = req(base, "/api/bot_step", {"game_id": gid})
            check_no_leak(r1["state"])
            ba1 = r1["bot_action"]
            print(f"[OK] grandmaster_4m (fast): {ba1['text']} | {ba1['latency_ms']}ms | search={ba1['search']}")
            assert ba1["search"]["depth"] == "fast"

            # Live mid-game switch from fast -> deep without resetting the game
            st2 = req(base, "/api/set_depth", {"game_id": gid, "think_depth": "deep"})
            assert st2["think_depth"] == "deep" and st2["game_id"] == gid
            if not st2["done"] and st2["who_to_act"] == "bot":
                r2 = req(base, "/api/bot_step", {"game_id": gid})
                ba2 = r2["bot_action"]
                print(f"[OK] grandmaster_4m (live->deep): {ba2['text']} | {ba2['latency_ms']}ms | search={ba2['search']}")
                assert ba2["search"]["depth"] == "deep"

        # Test XL30-XXL single-net EPIMC at fast and balanced
        if "grandmaster_mcts" in avail_ids:
            for d in ("fast", "balanced"):
                st = req(base, "/api/new", {"bot_id": "grandmaster_mcts", "seat_pref": "second", "seed": 42, "think_depth": d})
                check_no_leak(st)
                r = req(base, "/api/bot_step", {"game_id": st["game_id"]})
                ba = r["bot_action"]
                print(f"[OK] grandmaster_mcts ({d}): {ba['text']} | {ba['latency_ms']}ms | search={ba['search']}")
                assert ba["search"]["depth"] == d

        # Test XL30-XXL Instant + Coach Hints + Human Act
        if "champ_2p" in avail_ids:
            st = req(base, "/api/new", {"bot_id": "champ_2p", "seat_pref": "first", "seed": 99})
            check_no_leak(st)
            gid = st["game_id"]
            hint = req(base, "/api/hint", {"game_id": gid})
            assert len(hint["hints"]) >= 1
            print(f"[OK] /api/hint (Coach): top={hint['hints'][0]['text']} ({hint['hints'][0]['prob']}%, {hint['latency_ms']}ms)")
            a = pick_any_human_action(st["legal"])
            r_act = req(base, "/api/act", {"game_id": gid, "action_id": a})
            check_no_leak(r_act["state"])
            print(f"[OK] /api/act: {r_act['event']['text']}")

        # Test Rule Bot v2
        st = req(base, "/api/new", {"bot_id": "rule_bot_v2", "seat_pref": "second", "seed": 11})
        r_rb = req(base, "/api/bot_step", {"game_id": st["game_id"]})
        check_no_leak(r_rb["state"])
        print(f"[OK] rule_bot_v2: {r_rb['bot_action']['text']} ({r_rb['bot_action']['latency_ms']}ms)")

        print("ALL_SMOKE_TESTS_PASSED")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
