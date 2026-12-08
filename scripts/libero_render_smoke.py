#!/usr/bin/env python3
"""Render one LIBERO episode headlessly and save it, without any policy.

Checks the simulator + renderer stack on its own, before a VLA is involved:
robosuite, MuJoCo, EGL (or OSMesa), assets, init states.

Usage:
    MUJOCO_GL=egl    python libero_render_smoke.py --out smoke_out
    MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa python libero_render_smoke.py --out smoke_out
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--res", type=int, default=256)
    p.add_argument("--out", default="smoke_out")
    args = p.parse_args()

    print(
        f"MUJOCO_GL={os.environ.get('MUJOCO_GL')} "
        f"PYOPENGL_PLATFORM={os.environ.get('PYOPENGL_PLATFORM')} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} "
        f"MUJOCO_EGL_DEVICE_ID={os.environ.get('MUJOCO_EGL_DEVICE_ID')}"
    )

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(args.task_id)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    print(f"task: {task.language}")

    t0 = time.perf_counter()
    env = OffScreenRenderEnv(
        bddl_file_name=bddl, camera_heights=args.res, camera_widths=args.res
    )
    env.seed(0)
    env.reset()
    obs = env.set_init_state(suite.get_task_init_states(args.task_id)[0])
    print(f"env build + reset: {time.perf_counter() - t0:.1f}s")

    frames = []
    t0 = time.perf_counter()
    action = np.zeros(7, dtype=np.float32)
    action[-1] = -1.0  # keep gripper open
    for _ in range(args.steps):
        obs, _, _, _ = env.step(action)
        # LIBERO images come out upside down; flip for viewing.
        frames.append(
            np.concatenate(
                [obs["agentview_image"][::-1, ::-1], obs["robot0_eye_in_hand_image"][::-1, ::-1]],
                axis=1,
            )
        )
    dt = time.perf_counter() - t0
    print(f"{args.steps} steps with 2 cameras rendered: {args.steps / dt:.1f} steps/s")
    env.close()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from PIL import Image

    Image.fromarray(frames[0]).save(out / "first_frame.png")
    try:
        from lerobot.utils.io_utils import write_video

        write_video(out / "episode.mp4", frames, fps=20)
        print(f"saved {out / 'first_frame.png'} and {out / 'episode.mp4'}")
    except Exception as e:  # video encoding is not what we are testing here
        print(f"saved {out / 'first_frame.png'} (mp4 failed: {e})")

    mean = float(frames[0].mean())
    if mean < 2.0:
        raise SystemExit(f"FAIL: first frame is black (mean pixel {mean:.2f}); renderer is broken")
    print(f"OK: mean pixel value {mean:.1f}")


if __name__ == "__main__":
    main()
