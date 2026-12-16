#!/usr/bin/env bash
#SBATCH --job-name=w0-eval-smolvla
#SBATCH --partition=c23g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=sebanlicson@gmail.com
##SBATCH --account=<your_project>
# End-to-end pipeline test: published SmolVLA LIBERO checkpoint, a few episodes, timed.
# Billed as elapsed GPU time, so the time limit is kept short (default project = 10 GPU-h).
# This is a plumbing check, NOT a benchmark result: too few episodes for a success rate.
# Submit from the repo root:
#   sbatch cluster/w0_eval_smolvla.slurm
#   SUITE=libero_10 N_EP=2 sbatch cluster/w0_eval_smolvla.slurm
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh
export APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_MUJOCO_GL="${MUJOCO_GL:-egl}"          # set MUJOCO_GL=osmesa if w0_render showed EGL fails
export APPTAINERENV_PYOPENGL_PLATFORM="${APPTAINERENV_MUJOCO_GL}"

POLICY="${POLICY:-HuggingFaceVLA/smolvla_libero}"
SUITE="${SUITE:-libero_spatial}"   # spatial: a community re-run of this checkpoint exists to compare with
N_EP="${N_EP:-3}"
OUT="$VLA_ROOT/outputs/w0_eval_${SUITE}_$SLURM_JOB_ID"

nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
date

# 1) A few episodes on all 10 tasks of one suite, envs batched for throughput.
vla_exec lerobot-eval \
    --policy.path="$POLICY" \
    --env.type=libero \
    --env.task="$SUITE" \
    --eval.n_episodes="$N_EP" \
    --eval.batch_size="$N_EP" \
    --seed=1000 \
    --output_dir="$OUT/batch"

# 2) Per-call latency on the H100: one task, batch size 1.
vla_exec python /opt/vla/eval_timed.py \
    --policy.path="$POLICY" \
    --env.type=libero \
    --env.task="$SUITE" \
    --env.task_ids='[0]' \
    --eval.n_episodes=1 \
    --eval.batch_size=1 \
    --seed=1000 \
    --output_dir="$OUT/latency"

date
vla_exec python - "$OUT" <<'EOF'
import json, sys, pathlib
out = pathlib.Path(sys.argv[1])
info = json.loads((out / "batch" / "eval_info.json").read_text())
o = info.get("overall", info)
print("overall:", {k: o.get(k) for k in ("pc_success", "pc_success_ci95", "n_episodes", "eval_s", "eval_ep_s")})
print("latency:", json.loads((out / "latency" / "latency.json").read_text())["inference_calls"])
print("videos:", sorted(p.name for p in (out / "batch").rglob("*.mp4"))[:10])
EOF
