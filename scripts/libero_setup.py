#!/usr/bin/env python3
"""Make LIBERO (hf-libero) usable non-interactively.

Two problems this solves:
  1. `import libero.libero` calls input() when <LIBERO_CONFIG_PATH>/config.yaml is missing.
     Inside a SLURM job that input() gets EOF and the whole eval crashes.
  2. The scene assets (meshes, textures) are downloaded lazily from the Hub on first use.
     Compute nodes may not reach the Hub, so we fetch them up front.

The assets go into the package's own `assets/` folder, which is the first place hf-libero
looks, and config.yaml points at the same folder. Revision pinned to the one LeRobot v0.7.0
uses in docker/Dockerfile.sim.

Usage:
    python libero_setup.py                       # config in $LIBERO_CONFIG_PATH or ~/.libero
    python libero_setup.py --config-dir /opt/libero
"""

import argparse
import importlib.util
import os
from pathlib import Path

ASSETS_REPO = "lerobot/libero-assets"
ASSETS_REVISION = "0b3ea86be5fe169d0fd036ae63d1070ec09e90f6"


def libero_benchmark_root() -> Path:
    # find_spec on the top-level package does not run libero/libero/__init__.py,
    # so this does not trigger the interactive prompt.
    spec = importlib.util.find_spec("libero")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("hf-libero is not installed (pip install 'lerobot[libero]').")
    return Path(list(spec.submodule_search_locations)[0]) / "libero"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--config-dir",
        default=os.environ.get("LIBERO_CONFIG_PATH", os.path.expanduser("~/.libero")),
    )
    p.add_argument("--skip-assets", action="store_true")
    args = p.parse_args()

    root = libero_benchmark_root()
    assets = root / "assets"

    if not args.skip_assets:
        from huggingface_hub import snapshot_download

        if assets.exists() and any(assets.iterdir()):
            print(f"[libero_setup] assets already present: {assets}")
        else:
            print(f"[libero_setup] downloading {ASSETS_REPO}@{ASSETS_REVISION[:7]} -> {assets}")
            snapshot_download(
                repo_id=ASSETS_REPO,
                repo_type="dataset",
                revision=ASSETS_REVISION,
                local_dir=str(assets),
            )

    cfg_dir = Path(args.config_dir)
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg = cfg_dir / "config.yaml"
    cfg.write_text(
        f"benchmark_root: {root}\n"
        f"bddl_files: {root / 'bddl_files'}\n"
        f"init_states: {root / 'init_files'}\n"
        f"datasets: {root.parent / 'datasets'}\n"
        f"assets: {assets}\n"
    )
    print(f"[libero_setup] wrote {cfg}")
    print(cfg.read_text())


if __name__ == "__main__":
    main()
