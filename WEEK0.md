# Week 0 checklist (setup checks)

Re-checked on 7 Dec 2026 against the project scope statement (v1.0) and PyPI: LeRobot v0.7.0 is
still the latest release, hf-libero 0.1.5. Goal: by the end, one published SmolVLA LIBERO
checkpoint has run end to end on both machines, with videos, a success count and latency
numbers, and the results are committed. Budget: 1 to 2 days (target 7 to 8 Dec).

**Changed on 7 Dec:** new step R (the project repo exists from day one, because the scope
requires every number to come from a committed file); `prefetch.sh` now also downloads the VLM
that `smolvla_base` uses (a different repo from the Week 0 checkpoint's) and π0.5 for Week 1;
the end-to-end test uses LIBERO-Spatial, which has an outside reference number; record p90
latency as well as p50; new step S saves the results to the repo.

Bundle layout (the repo root):

```
.gitignore
cluster/   vla.def  env.sh  build_sif.sh  prefetch.sh  w0_render.slurm  w0_eval_smolvla.slurm
laptop/    setup_laptop.sh
scripts/   libero_setup.py  libero_render_smoke.py  eval_timed.py
```

## A. Accounts (do first, some of these wait on other people)

- [ ] **RWTH GPU quota. This is the biggest risk in the whole plan.** Since June 2026 every
      account's "default" project gets only 10 GPU-h on the GPU nodes, and since August 2026
      new RWTH-S applications with an ML context are rejected and redirected to WestAI projects.
      10 GPU-h covers Week 0 and roughly one SmolVLA fine-tune, not π0.5 plus all the evals.
      Today: run `r_wlm_usage -q` on a login node to see your projects and GPU-h, then email your
      thesis supervisor or the MMI chair and ask to be added to an existing GPU/WestAI project
      (or whether they'd apply for one with you). A student can't count on getting a project
      alone. Until that's sorted, keep cluster GPU-hours for training and run evals on Kaggle,
      JarvisLabs (L4 is enough for LIBERO evals) or the laptop.
- [ ] **Hugging Face:** create a write token, then on both machines run `hf auth login`.
- [ ] **PaliGemma license** (π0.5's tokenizer is gated; needed by `prefetch.sh` in C4): accept it
      on https://huggingface.co/google/paligemma-3b-pt-224 with the same account.

## R. Project repo (10 min)

Create an empty **private** repository on GitHub (it goes public at v0.1). Then on the laptop,
with the bundle downloaded:

```bash
mkdir -p ~/vla-project && cd ~/vla-project
tar xzf ~/Downloads/vla-week0.tar.gz --strip-components=1
git init -b main && git add -A && git commit -m "Week 0 setup bundle"
git remote add origin git@github.com:<github-user>/<repo>.git
git push -u origin main
```

Run every laptop command below from `~/vla-project`. The repo is private, so the cluster needs
its own access: create an SSH key on the cluster (`ssh-keygen -t ed25519`) and add the public key
to your GitHub account before C3.

## L. Laptop (native Ubuntu, GTX 1650)

**L1. NVIDIA driver.** LeRobot 0.7's default PyTorch wheels are CUDA 13 builds and need driver
580.65 or newer. Turing (sm_75) is still supported.

```bash
nvidia-smi                      # top right: "Driver Version"
sudo ubuntu-drivers list        # shows nvidia-driver-5xx candidates
sudo apt install -y nvidia-driver-580   # or the newest listed >= 580; then reboot
```

If you can't move to 580, keep your driver and use `TORCH_INDEX=cu126` in L2 (torch 2.14, CUDA 12).

**L2. Environment (Python 3.12, LeRobot v0.7.0, LIBERO, SmolVLA).**

```bash
bash laptop/setup_laptop.sh                     # first run may install conda and ask you to reopen the terminal
# fallback if the GPU check at the end fails ("no kernel image", or CUDA unavailable):
TORCH_INDEX=cu126 bash laptop/setup_laptop.sh
conda activate vla
hf auth login
```

**L3. Render one LIBERO episode, no policy.**

```bash
MUJOCO_GL=egl python scripts/libero_render_smoke.py --out ~/vla/smoke_egl
xdg-open ~/vla/smoke_egl/first_frame.png        # should show the Franka on the table, both cameras
```

If EGL fails, try `MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa` (CPU, slower). Note the steps/s
number in the log.

**L4. Published SmolVLA checkpoint on the laptop, with latency.** 1 task, 2 episodes, batch size 1.

```bash
export MUJOCO_GL=egl
python scripts/eval_timed.py \
  --policy.path=HuggingFaceVLA/smolvla_libero \
  --env.type=libero --env.task=libero_spatial --env.task_ids='[0]' \
  --eval.n_episodes=2 --eval.batch_size=1 --seed=1000 \
  --output_dir=$HOME/vla/outputs/w0_laptop
# in a 2nd terminal while it runs:
watch -n1 nvidia-smi
```

Record `inference_calls.p50_ms`, `inference_calls.p90_ms` and `max_gpu_mem_gb` from
`latency.json`, and `eval_ep_s` from `eval_info.json`. Watch the videos in
`outputs/w0_laptop/videos/`. If it runs out of the 4 GB, say so in the log; laptop inference is a
nice-to-have, not a requirement.

## C. RWTH cluster (from India)

**C1. Connect.** Cisco Secure Client, server `vpn.rwth-aachen.de` (VPN MFA from the IdM
Selfservice token manager). HPC login has its own MFA via RegApp. Upload your SSH public key in
RegApp so you don't type the second factor on every login; keys expire, so note the date.
Add this to `~/.ssh/config` on the laptop so one MFA login is reused by later ssh/scp/rsync:

```
# replace ab123456 with your HPC username
Host claix
    HostName login23-1.hpc.itc.rwth-aachen.de
    User ab123456
    ControlMaster auto
    ControlPath ~/.ssh/cm-%r@%h:%p
    ControlPersist 8h
    ServerAliveInterval 60
Host claix-gpu
    HostName login23-g-1.hpc.itc.rwth-aachen.de
    User ab123456
    ControlMaster auto
    ControlPath ~/.ssh/cm-%r@%h:%p
    ControlPersist 8h
```

Work inside `tmux` on the login node so a dropped connection from India doesn't kill a build.

**C2. Facts to check once (write the answers into the log).**

```bash
ssh claix-gpu nvidia-smi --query-gpu=name,driver_version --format=csv   # need >= 580.65 for the default image
ssh claix 'apptainer --version; echo $HPCWORK $WORK; r_wlm_usage -q'
```

If the driver is below 580.65, build the image with `TORCH_INDEX=cu126` in C3.

**C3. Build the image (15 to 30 min, run in tmux on `claix`).**

```bash
git clone git@github.com:<github-user>/<repo>.git ~/vla-project && cd ~/vla-project
bash cluster/build_sif.sh                       # or: TORCH_INDEX=cu126 bash cluster/build_sif.sh
```

The image contains LeRobot v0.7.0 with the libero, smolvla, pi, peft and training extras, the
LIBERO assets, a non-interactive LIBERO config, and `/opt/vla/pip-freeze.txt` for the README.
If the build fails on permissions, retry with `apptainer build --fakeroot ...`; if it's killed
on the login node, ask the IT servicedesk where they want user builds to run.

**C4. Download models and data once (login node).** Jobs then run offline. About 17 GB in total,
14.5 GB of it `lerobot/pi05_base` for Week 1; the PaliGemma tokenizer needs the license from A.

```bash
bash cluster/prefetch.sh                        # prints the lerobot/libero revision: put it in the README
SKIP_PI05=1 bash cluster/prefetch.sh            # alternative if the license isn't through yet
```

**C5. Quick interactive check on the GPU login node** (GPU processes are killed after 30 min).

```bash
ssh claix-gpu
cd ~/vla-project && source cluster/env.sh
vla_exec python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
vla_exec python /opt/vla/libero_render_smoke.py --out $VLA_ROOT/outputs/w0_login_egl
```

**C6. Headless rendering in a real batch job (EGL, then OSMesa).** The login node is not proof:
batch jobs see only their allocated GPU, which is where EGL usually breaks.

```bash
mkdir -p logs && sbatch cluster/w0_render.slurm
tail -f logs/w0-render-*.out                    # last line: egl_rc=0 means EGL works
```

If only OSMesa works, use `MUJOCO_GL=osmesa sbatch ...` for now and tell me; we'll debug EGL
device selection before the big eval runs.

**C7. End-to-end pipeline test: published SmolVLA checkpoint, a few episodes.**

```bash
sbatch cluster/w0_eval_smolvla.slurm                       # libero_spatial, 10 tasks x 3 episodes + latency run
SUITE=libero_10 N_EP=2 sbatch cluster/w0_eval_smolvla.slurm  # optional: the long-horizon suite
```

The summary at the end of the log gives the success count with a 95% CI, seconds per episode,
p50 and p90 latency and the video file names. Pull videos to the laptop with
`rsync -av "claix:$(ssh claix 'echo $HPCWORK')/vla/outputs/" ~/vla/cluster_outputs/`.

How to read it: 30 episodes is a plumbing check, not a result, and the model card doesn't say
how this checkpoint was trained, so it's a third-party checkpoint, not a reproduction. One outside
reference: a community re-run of this checkpoint reported 79 of 100 on LIBERO-Spatial with
`n_action_steps=1`, the setting in its config (re-plans every step, so it's slow). If the true
rate is about 79%, 30 episodes land between 19 and 28 successes 95% of the time; fewer than 19
points to a setup problem worth checking before Week 1.

**C8. Experiment tracking: Trackio replaces W&B in LeRobot 0.7.** Quick check that it logs:

```bash
source cluster/env.sh
vla_exec python -c "import trackio; trackio.init(project='w0-test'); trackio.log({'x': 1}); trackio.finish(); print('trackio ok')"
```

In Week 1 training you'll pass `--trackio.enable=true --trackio.project=vla`, and later
`--trackio.space_id=<user>/vla-dashboard` for a public dashboard (it creates a public Space
unless you pass `--trackio.private=true`).

## S. Save the results to the repo (5 min)

The scope's rule: every number traces to a committed file. On the laptop, in `~/vla-project`
with `conda activate vla` (replace JOBID with the C7 job id):

```bash
mkdir -p results/w0/laptop results/w0/h100 env
cp ~/vla/outputs/w0_laptop/eval_info.json ~/vla/outputs/w0_laptop/latency.json results/w0/laptop/
H=$(ssh claix 'echo $HPCWORK')
scp "claix:$H/vla/outputs/w0_eval_libero_spatial_JOBID/batch/eval_info.json" results/w0/h100/
scp "claix:$H/vla/outputs/w0_eval_libero_spatial_JOBID/latency/latency.json" results/w0/h100/
pip freeze > env/pip-freeze-laptop.txt
ssh claix 'cd ~/vla-project && source cluster/env.sh && apptainer exec "$SIF" cat /opt/vla/pip-freeze.txt' > env/pip-freeze-cluster.txt
git add results env && git commit -m "Week 0 results" && git push
```

Then send me the C2 facts and the two job logs; I'll put the headline numbers in your Notion
notes as Experiment rows.

## Done when

- [ ] Repo created and pushed; Week 0 eval files and both pip freezes committed.
- [ ] Laptop: LIBERO frame renders; SmolVLA runs 2 episodes; p50, p90 and memory recorded.
- [ ] Cluster: image built and pinned; EGL (or OSMesa) works in a batch job; 30-episode eval
      finished with videos; H100 p50 and p90 recorded; lerobot/libero revision recorded.
- [ ] Week 1 models downloaded (SmolVLA base and its VLM; π0.5 base and tokenizer, or the
      license request pending).
- [ ] GPU quota confirmed (or a project application sent).

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `EOFError` at `input()` on import | LIBERO config missing | `python scripts/libero_setup.py` (laptop); the image sets `LIBERO_CONFIG_PATH=/opt/libero` |
| `no kernel image is available` / CUDA unavailable | driver < 580.65 or wheel without sm_75 | driver 580, or `TORCH_INDEX=cu126` |
| Black frames or EGL error only in batch jobs | EGL picks a GPU the job can't access | try `MUJOCO_GL=osmesa`; send me the log |
| `MUJOCO_EGL_DEVICE_ID needs to be ...` assertion | robosuite checks it against `CUDA_VISIBLE_DEVICES` | unset `MUJOCO_EGL_DEVICE_ID` |
| Feature/key mismatch when loading a policy | checkpoint camera names differ from env keys | pass `--rename_map='{"observation.images.X": "observation.images.Y"}'` |
| Hub errors inside a job | jobs run with `HF_HUB_OFFLINE=1` | add the repo to `cluster/prefetch.sh` and re-run it on the login node |
| `GatedRepoError` for paligemma in C4 | PaliGemma license not accepted, or not logged in | accept it on the model page, `hf auth login`, re-run C4 |
