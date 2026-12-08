#!/usr/bin/env bash
# Laptop setup: Ubuntu (native), GTX 1650 4 GB. Run step by step the first time; each block is
# safe to re-run. Assumes the NVIDIA driver step (WEEK0.md, step L1) is already done.
#   bash laptop/setup_laptop.sh
set -euo pipefail

ENV_NAME="${ENV_NAME:-vla}"
WORKDIR="${WORKDIR:-$HOME/data/vla}"
LEROBOT_REF="${LEROBOT_REF:-v0.7.0}"
TORCH_INDEX="${TORCH_INDEX:-pypi}"     # set TORCH_INDEX=cu126 if the GPU check below fails

# --- system packages (rendering libs, build tools) --------------------------------------------
sudo apt-get update
sudo apt-get install -y --no-install-recommends git build-essential cmake curl unzip \
    libegl1 libgl1 libglx0 libgles2 libglib2.0-0 libosmesa6 libxrender1 libsm6

# --- miniforge (skip if `conda` already works) -------------------------------------------------
if ! command -v conda >/dev/null 2>&1; then
    curl -L -o /tmp/miniforge.sh \
        "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
    bash /tmp/miniforge.sh -b -p "$HOME/miniforge3"
    "$HOME/miniforge3/bin/conda" init bash
    echo ">>> conda installed. Open a new terminal and re-run this script."
    exit 0
fi
eval "$(conda shell.bash hook)"

# --- python 3.12 env + ffmpeg (LeRobot >= 0.5 needs Python >= 3.12) ----------------------------
conda env list | grep -q "^$ENV_NAME " || conda create -y -n "$ENV_NAME" python=3.12
conda activate "$ENV_NAME"
conda install -y -c conda-forge ffmpeg

# --- torch: only needed explicitly for the CUDA 12 fallback ------------------------------------
if [ "$TORCH_INDEX" != "pypi" ]; then
    pip install --index-url "https://download.pytorch.org/whl/$TORCH_INDEX" torch torchvision
    pip install --index-url https://download.pytorch.org/whl/cpu torchcodec
fi

# --- LeRobot pinned to the release tag ---------------------------------------------------------
mkdir -p "$WORKDIR"
[ -d "$WORKDIR/lerobot" ] || git clone --depth 1 --branch "$LEROBOT_REF" \
    https://github.com/huggingface/lerobot.git "$WORKDIR/lerobot"
pip install -e "$WORKDIR/lerobot[libero,smolvla,training,peft]"

# --- GPU check: Turing is sm_75 ----------------------------------------------------------------
python - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
    print("arch list", torch.cuda.get_arch_list())
    x = torch.randn(1024, 1024, device="cuda"); print("matmul ok", float((x @ x).sum()) == float((x @ x).sum()))
else:
    raise SystemExit("CUDA not available: check `nvidia-smi` driver >= 580.65, or re-run with TORCH_INDEX=cu126")
EOF

# --- LIBERO assets + non-interactive config ----------------------------------------------------
SCRIPTS="$(cd "$(dirname "$0")/../scripts" && pwd)"
python "$SCRIPTS/libero_setup.py"

echo ">>> laptop setup done. Next: WEEK0.md step L4 (render smoke test)."
