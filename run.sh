#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8180}"
DEVICE="${DEVICE:-cpu}"
MCTS_DEVICE="${MCTS_DEVICE:-auto}"
DEPTH="${DEPTH:-}"

if [ ! -x ".venv/bin/python" ]; then
  echo "Virtual environment not found. Run ./setup.sh first." >&2
  exit 1
fi

EXTRA_ARGS=()
if [ -n "$DEPTH" ]; then
  EXTRA_ARGS+=(--depth "$DEPTH")
fi

exec .venv/bin/python -u server.py \
  --host "$HOST" \
  --port "$PORT" \
  --device "$DEVICE" \
  --mcts-device "$MCTS_DEVICE" \
  "${EXTRA_ARGS[@]}"
