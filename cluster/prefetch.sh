#!/usr/bin/env bash
# Download everything the Week 0 and Week 1 jobs need into $HF_HOME, from a login node.
# Jobs then run with HF_HUB_OFFLINE=1, so they never depend on compute-node internet access.
#   bash cluster/prefetch.sh              # everything, about 17 GB
#   SKIP_PI05=1 bash cluster/prefetch.sh  # without pi0.5 (about 3 GB)
set -euo pipefail
source cluster/env.sh

dl() { vla_exec hf download "$@" > /dev/null && echo "ok: $*"; }

# Week 0: published SmolVLA LIBERO checkpoint and the VLM it names in its config.json
dl HuggingFaceVLA/smolvla_libero
dl HuggingFaceTB/SmolVLM2-500M-Instruct

# Week 1: SmolVLA base model and the VLM *it* names (the Video-Instruct variant, a different repo)
dl lerobot/smolvla_base
dl HuggingFaceTB/SmolVLM2-500M-Video-Instruct

# LIBERO training data, MP4 variant (1.9 GB). Record the revision you train on.
dl lerobot/libero --repo-type dataset

# Week 1: pi0.5 base weights (14.5 GB) and the gated PaliGemma tokenizer it loads.
# The tokenizer needs the PaliGemma license accepted on the Hub and `hf auth login` first.
if [ "${SKIP_PI05:-0}" != "1" ]; then
    dl lerobot/pi05_base
    if vla_exec python - <<'EOF'
from huggingface_hub import snapshot_download
# tokenizer and config files only, not the 3B PaliGemma weights
snapshot_download("google/paligemma-3b-pt-224", allow_patterns=["*.json", "*.model"])
EOF
    then
        echo "ok: google/paligemma-3b-pt-224 (tokenizer files)"
    else
        echo "FAILED: PaliGemma tokenizer. Accept the license at"
        echo "  https://huggingface.co/google/paligemma-3b-pt-224, run 'hf auth login', then re-run."
    fi
fi

echo
echo "lerobot/libero revision for your README:"
vla_exec python -c "from huggingface_hub import HfApi; print(HfApi().dataset_info('lerobot/libero').sha)"
du -sh "$HF_HOME"
