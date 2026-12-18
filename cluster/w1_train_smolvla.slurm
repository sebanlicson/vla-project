#!/bin/bash
#SBATCH --job-name=w1-smolvla
#SBATCH --partition=c23g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24            # max per GPU on c23g
#SBATCH --time=04:00:00               # the budget cap: billed = elapsed x GPUs
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=sebanlicson@gmail.com
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh
export HF_HUB_OFFLINE=1
REV=${REV:-a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4}
START=$(date +%s); BUDGET_S=$((4*3600)); MARGIN_S=1200   # margin: startup, checkpoints, noise
J=$SLURM_JOB_ID
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 30 > logs/gpu-$J.csv &

COMMON=(--policy.type=smolvla --policy.load_vlm_weights=true
        --policy.push_to_hub=false --policy.device=cuda
        --dataset.repo_id=lerobot/libero --dataset.revision=$REV --dataset.video_backend=torchcodec
        --batch_size=64 --num_workers=${WORKERS:-16} --seed=1000)

# --- CALIBRATION: 300 steps, no checkpoint; step time = updt_s + data_s of the last log line
vla_exec lerobot-train "${COMMON[@]}" --steps=300 --log_freq=100 --save_checkpoint=false \
  --output_dir=$VLA_ROOT/outputs/w1_cal_$J --job_name=w1_cal 2>&1 | tee logs/cal-$J.log
UPDT=$(grep -oP 'updt_s:\K[0-9.]+' logs/cal-$J.log | tail -1 || true)
DATA=$(grep -oP 'data_s:\K[0-9.]+' logs/cal-$J.log | tail -1 || true)
LEFT=$(( BUDGET_S - ($(date +%s) - START) - MARGIN_S ))
if [[ -n "$UPDT" && -n "$DATA" ]]; then
  STEPS=$(python3 -c "print(int($LEFT/($UPDT+$DATA)/1000)*1000)")
else
  STEPS=20000; echo "WARN: could not parse step time, fallback STEPS=$STEPS"
fi
echo "CALIBRATION updt_s=$UPDT data_s=$DATA seconds_left=$LEFT -> STEPS=$STEPS"
if [[ "${1:-}" == smoke ]]; then echo "SMOKE done"; exit 0; fi

# --- REAL RUN: LR decay tied to STEPS
vla_exec lerobot-train "${COMMON[@]}" \
  --policy.scheduler_decay_steps=$STEPS --steps=$STEPS --save_freq=5000 --log_freq=100 \
  --trackio.enable=true --trackio.project=vla --trackio.run_name=w1_smolvla_libero \
  --output_dir=$VLA_ROOT/outputs/w1_smolvla_libero_$J --job_name=w1_smolvla_libero