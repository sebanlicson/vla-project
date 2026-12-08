# Source this on the RWTH cluster (login node or inside a job):  source cluster/env.sh
# Paths: big, re-downloadable things on $HPCWORK. Edit VLA_ROOT if you prefer $WORK.

export VLA_ROOT="${VLA_ROOT:-$HPCWORK/vla}"
export VLA_REPO="${VLA_REPO:-$HOME/vla-project}"        # your git checkout of the project repo
export SIF="${SIF:-$VLA_ROOT/containers/vla.sif}"

export HF_HOME="$VLA_ROOT/hf"                          # models, datasets, trackio db
export APPTAINER_CACHEDIR="$VLA_ROOT/apptainer/cache"
export APPTAINER_TMPDIR="$VLA_ROOT/apptainer/tmp"
mkdir -p "$VLA_ROOT"/{containers,outputs,logs} "$HF_HOME" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"

# Things Apptainer passes into the container (APPTAINERENV_ prefix -> plain name inside).
export APPTAINERENV_HF_HOME="$HF_HOME"

# Run a command inside the image with the GPU and the work dirs visible.
#   vla_exec python -c "import torch; print(torch.cuda.is_available())"
vla_exec() {
    apptainer exec --nv \
        --bind "$VLA_ROOT" --bind "$VLA_REPO" \
        --pwd "$VLA_REPO" \
        "$SIF" "$@"
}
