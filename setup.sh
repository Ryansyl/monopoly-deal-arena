#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

LITE=0
CPU_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --lite) LITE=1 ;;
    --cpu) CPU_ONLY=1 ;;
    -h|--help)
      echo "Usage: ./setup.sh [--lite] [--cpu]"
      echo "  --lite   Download only XL30-XXL-C3-KLPPO (353 MB, 2050 Elo) instead of the full 4-model ensemble (~941 MB, 2059 Elo)"
      echo "  --cpu    Install CPU-only PyTorch on Linux (macOS uses Apple Metal MPS automatically)"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg (use --help for usage)" >&2
      exit 1
      ;;
  esac
done

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Error: $PYTHON_BIN not found. Install Python 3.10+ first." >&2
  exit 1
fi

MODEL_TAG="v2.1-ensemble"
MODEL_REPO="Ryansyl/monopoly-deal-arena"

echo "[1/4] Creating virtual environment (.venv) with $PYTHON_BIN..."
if [ ! -d ".venv" ]; then
  "$PYTHON_BIN" -m venv .venv
fi

echo "[2/4] Installing runtime dependencies (numpy, torch)..."
.venv/bin/python -m pip install --upgrade pip >/dev/null
OS_NAME="$(uname -s)"
if [ "$OS_NAME" = "Linux" ] && [ "$CPU_ONLY" -eq 1 ]; then
  .venv/bin/python -m pip install numpy>=1.24.0
  .venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
else
  # macOS ships with Apple Metal (MPS) built into standard PyTorch wheels;
  # Linux x86_64 ships with CUDA 12.x built into standard PyTorch wheels.
  .venv/bin/python -m pip install -r requirements.txt
fi

echo "[3/4] Compiling C++17 EPIMC extension (mcts_cpp/mcts_ext)..."
.venv/bin/python mcts_cpp/setup_mcts.py

download_and_verify() {
  local fname="$1"
  local expected_sha="$2"
  local label="$3"
  local dst="models/${fname}"
  local url="https://github.com/${MODEL_REPO}/releases/download/${MODEL_TAG}/${fname}"

  if [ ! -f "$dst" ]; then
    echo "  Downloading ${label} (${fname}) from GitHub Release (${MODEL_TAG})..."
    if curl -fL --progress-bar "$url" -o "${dst}.tmp"; then
      mv "${dst}.tmp" "$dst"
    else
      rm -f "${dst}.tmp"
      if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
        echo "  Direct curl failed; downloading via GitHub CLI (gh)..."
        gh release download "$MODEL_TAG" -R "$MODEL_REPO" -p "$fname" -D models
      else
        echo "" >&2
        echo "Error: Could not download ${dst}." >&2
        echo "  - Check your internet connection and re-run ./setup.sh." >&2
        echo "  - If this repository is private, run 'gh auth login' and re-run ./setup.sh," >&2
        echo "    or manually download ${fname} from Releases into models/." >&2
        exit 1
      fi
    fi
  fi

  local actual_sha=""
  if command -v shasum >/dev/null 2>&1; then
    actual_sha="$(shasum -a 256 "$dst" | awk '{print $1}')"
  elif command -v sha256sum >/dev/null 2>&1; then
    actual_sha="$(sha256sum "$dst" | awk '{print $1}')"
  fi
  if [ -n "$actual_sha" ] && [ "$actual_sha" != "$expected_sha" ]; then
    echo "Error: SHA-256 mismatch for ${dst}!" >&2
    echo "  Expected: ${expected_sha}" >&2
    echo "  Got:      ${actual_sha}" >&2
    echo "Delete ${dst} and re-run ./setup.sh." >&2
    exit 1
  fi
  echo "  Verified ${dst} (sha256 OK)."
}

mkdir -p models
if [ "$LITE" -eq 1 ]; then
  echo "[4/4] Checking single-model weights (--lite mode, ~353 MB)..."
  download_and_verify "xl30_xxl_c3_klppo.pt" "162d69fe8ace45bd25f4d94b430a489a30d4a44f1dceb0c402a72cffe5f2b480" "XL30-XXL-C3-KLPPO (353 MB)"
else
  echo "[4/4] Checking Fair 4M-C3-KLPPO Ensemble weights (4 models, ~941 MB total)..."
  download_and_verify "xl30_xxl_c3_klppo.pt" "162d69fe8ace45bd25f4d94b430a489a30d4a44f1dceb0c402a72cffe5f2b480" "XL30-XXL-C3-KLPPO (353 MB)"
  download_and_verify "xl26.pt" "1c0caa0f113a68f2b0d055b1c71a078fc5bce28382398cc737b9acc5f5c96448" "XL26 Ensemble Member (196 MB)"
  download_and_verify "xl27.pt" "171e99637b5a3b53073d22514dffcecac09e8dd73bf9da15581f0c8b023f1a23" "XL27 Ensemble Member (196 MB)"
  download_and_verify "xl29.pt" "631f9444da4538fae04b9d647fd308748c94534bb18a87a8a5e98a20aaefdb86" "XL29-EMA Ensemble Member (196 MB)"
fi

echo ""
echo "Detected accelerator:"
.venv/bin/python -c "import torch; print('  CUDA:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no'); print('  Apple Metal (MPS):', 'yes' if torch.backends.mps.is_available() else 'no')"
echo ""
echo "Setup complete! Start the 1v1 Monopoly Deal Arena with:"
echo "  ./run.sh"
echo "Then open http://localhost:8180/ in your browser."
