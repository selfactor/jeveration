#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

BITS="4"
if [[ "${1:-}" == "--8bit" ]]; then
  BITS="8"
fi

if [[ "$BITS" == "8" ]]; then
  HF_REPO="c2p-cmd/Jeveration-MLX-8bit"
  WEIGHTS_DIR="$ROOT_DIR/weights/mlx-int8"
else
  HF_REPO="c2p-cmd/Jeveration-MLX-4bit"
  WEIGHTS_DIR="$ROOT_DIR/weights/mlx-int4"
fi

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "Warning: Jeveration MLX requires Apple Silicon (macOS arm64)."
fi

echo "==> 1/3 Checking jeveration-mlx-port repository"
if [[ -d "$ROOT_DIR/jeveration-mlx-port/.git" || -d "$ROOT_DIR/jeveration-mlx-port/jeveration" ]]; then
  echo "    Found existing jeveration-mlx-port/"
else
  git clone https://github.com/c2p-cmd/jeveration-mlx-port "$ROOT_DIR/jeveration-mlx-port"
fi

echo "==> 2/3 Setting up Python 3.12 virtual environment"
if command -v uv >/dev/null 2>&1; then
  if [[ ! -d "$ROOT_DIR/.venv" ]]; then
    uv venv --python 3.12 "$ROOT_DIR/.venv"
  fi
  uv pip install --python "$ROOT_DIR/.venv/bin/python" -r "$ROOT_DIR/jeveration-mlx-port/requirements-mlx.txt"
else
  PYTHON_BIN="$(command -v python3.12 || command -v python3 || true)"
  if [[ -z "$PYTHON_BIN" ]]; then
    echo "Error: Python 3.12+ or uv is required. Install uv: https://docs.astral.sh/uv/"
    exit 1
  fi
  if [[ ! -d "$ROOT_DIR/.venv" ]]; then
    "$PYTHON_BIN" -m venv "$ROOT_DIR/.venv"
  fi
  "$ROOT_DIR/.venv/bin/pip" install --upgrade pip
  "$ROOT_DIR/.venv/bin/pip" install -r "$ROOT_DIR/jeveration-mlx-port/requirements-mlx.txt"
fi

echo "==> 3/3 Downloading MLX weights ($HF_REPO -> $WEIGHTS_DIR)"
if [[ -f "$WEIGHTS_DIR/model.safetensors" ]]; then
  echo "    Found existing weights at $WEIGHTS_DIR/model.safetensors"
else
  mkdir -p "$WEIGHTS_DIR"
  "$ROOT_DIR/.venv/bin/python" -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='$HF_REPO', local_dir='$WEIGHTS_DIR')
"
fi

echo ""
echo "Setup complete!"
echo "Start the web demo:"
if [[ "$BITS" == "8" ]]; then
  echo "  ./run.sh --weights weights/mlx-int8"
else
  echo "  ./run.sh"
fi
