#!/usr/bin/env python3
"""Run `lerobot-eval` unchanged, but time every policy.select_action() call.

All arguments are passed straight to lerobot-eval. Use --eval.batch_size=1 for latency numbers,
otherwise one call covers several environments.

With action chunking (n_action_steps > 1) most calls only pop a queued action; the report
splits calls into "inference" (slow) and "queue pops" (fast) so the chunk cost is visible.

Example:
    python eval_timed.py --policy.path=HuggingFaceVLA/smolvla_libero --env.type=libero \
        --env.task=libero_object --env.task_ids='[0]' --eval.n_episodes=2 --eval.batch_size=1 \
        --output_dir=outputs/w0_laptop_latency
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import lerobot.scripts.lerobot_eval as le

TIMES: list[float] = []
_orig_make_policy = le.make_policy


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _timed_make_policy(*args, **kwargs):
    policy = _orig_make_policy(*args, **kwargs)
    orig = policy.select_action

    def timed(*a, **k):
        _sync()
        t0 = time.perf_counter()
        out = orig(*a, **k)
        _sync()
        TIMES.append(time.perf_counter() - t0)
        return out

    policy.select_action = timed  # instance attribute shadows the method
    return policy


def _report() -> None:
    if not TIMES:
        print("[eval_timed] no select_action calls recorded")
        return
    t = np.array(TIMES[3:] if len(TIMES) > 10 else TIMES) * 1000.0  # drop warm-up calls
    thresh = max(2.0, float(np.median(t)) * 3) if len(t) > 1 else 0.0
    infer = t[t > thresh] if (t > thresh).any() and (t <= thresh).any() else t
    pops = t[t <= thresh] if (t > thresh).any() and (t <= thresh).any() else np.array([])

    def stats(x):
        if len(x) == 0:
            return None
        return {
            "n": int(len(x)),
            "mean_ms": round(float(x.mean()), 2),
            "p50_ms": round(float(np.percentile(x, 50)), 2),
            "p90_ms": round(float(np.percentile(x, 90)), 2),
            "p99_ms": round(float(np.percentile(x, 99)), 2),
        }

    res = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "all_calls": stats(t),
        "inference_calls": stats(infer),
        "queue_pops": stats(pops),
        "max_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
        if torch.cuda.is_available()
        else None,
        "argv": sys.argv[1:],
    }
    print("[eval_timed]", json.dumps(res, indent=2))
    out_dir = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--output_dir=")), None)
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "latency.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    le.make_policy = _timed_make_policy
    sys.argv = ["lerobot-eval"] + sys.argv[1:]
    try:
        le.main()
    finally:
        _report()
