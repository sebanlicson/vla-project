#!/usr/bin/env bash
# Build the project image on the RWTH cluster. Run from the repo root on a login node:
#   bash cluster/build_sif.sh            # default: PyPI torch (CUDA 13, needs driver >= 580.65)
#   TORCH_INDEX=cu126 bash cluster/build_sif.sh   # if the GPU nodes' driver is older
# Takes roughly 15-30 min. It is mostly downloads, but run it under nice so the login node
# doesn't kill it.
set -euo pipefail
source cluster/env.sh

TORCH_INDEX="${TORCH_INDEX:-pypi}"
OUT="$SIF.new"

apptainer --version
nice -n 10 apptainer build --force \
    --build-arg TORCH_INDEX="$TORCH_INDEX" \
    "$OUT" cluster/vla.def

mv "$OUT" "$SIF"
ls -lh "$SIF"
apptainer exec "$SIF" cat /opt/vla/lerobot-commit.txt
apptainer exec "$SIF" python -c "import torch, importlib.metadata as m; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'lerobot', m.version('lerobot'))"
