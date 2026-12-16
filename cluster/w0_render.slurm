#!/usr/bin/env bash
#SBATCH --job-name=w0-render
#SBATCH --partition=c23g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=sebanlicson@gmail.com
# Uncomment the next line (remove one #) if GPU jobs must be charged to a project:
##SBATCH --account=<your_project>
# Headless rendering test on a real GPU batch node: EGL first, OSMesa as fallback.
# Submit from the repo root:  mkdir -p logs && sbatch cluster/w0_render.slurm
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh
export APPTAINERENV_HF_HUB_OFFLINE=1

echo "host=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

OUT="$VLA_ROOT/outputs/w0_render_$SLURM_JOB_ID"

echo "=== torch inside the container"
vla_exec python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

echo "=== EGL"
APPTAINERENV_MUJOCO_GL=egl APPTAINERENV_PYOPENGL_PLATFORM=egl \
    vla_exec python /opt/vla/libero_render_smoke.py --out "$OUT/egl"
EGL_RC=$?

echo "=== OSMesa (CPU fallback)"
APPTAINERENV_MUJOCO_GL=osmesa APPTAINERENV_PYOPENGL_PLATFORM=osmesa \
    vla_exec python /opt/vla/libero_render_smoke.py --out "$OUT/osmesa"
OSM_RC=$?

echo "RESULT egl_rc=$EGL_RC osmesa_rc=$OSM_RC  (0 = works). Frames in $OUT"
