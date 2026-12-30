#!/usr/bin/env python3
"""Run the sampling-step sweep and write one .npz per target.

    python scripts/03_run_sweep.py
    python scripts/03_run_sweep.py --targets 7QAB 7LDF
    python scripts/03_run_sweep.py --steps 10 25 50 --samples 3

This is the GPU step and the only part that needs a checkpoint. Each target is
written to work/sweeps/{target}.npz as soon as it finishes, so an interrupted
run resumes where it stopped rather than starting over.

Six step counts times five samples times eight targets is 240 predictions.
On one A100 that is a few hours, most of it at 500 steps.
"""

import argparse
import sys
import time
from pathlib import Path

from boltzcal.config import DATA_DIR, N_SAMPLES, SEED, STEP_COUNTS, SWEEP_DIR, WORK_DIR
from boltzcal.references import load_all
from boltzcal.sweep import (
    build_batch,
    featurize,
    load_model,
    run_sampling_sweep,
    save_sweep,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=DATA_DIR, type=Path)
    parser.add_argument("--work-dir", default=WORK_DIR, type=Path)
    parser.add_argument("--sweep-dir", default=SWEEP_DIR, type=Path)
    parser.add_argument("--targets", nargs="+", default=None,
                        help="subset of target names (default: all)")
    parser.add_argument("--steps", nargs="+", type=int, default=STEP_COUNTS)
    parser.add_argument("--samples", type=int, default=N_SAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", default=None, help="cuda, cpu, or omit to detect")
    parser.add_argument("--force", action="store_true",
                        help="rerun targets that already have a .npz")
    args = parser.parse_args()

    references = load_all(args.data_dir)
    names = args.targets or sorted(references)
    unknown = sorted(set(names) - set(references))
    if unknown:
        print(f"unknown targets: {', '.join(unknown)}")
        return 1

    args.sweep_dir.mkdir(parents=True, exist_ok=True)
    pending = [
        name for name in names
        if args.force or not (args.sweep_dir / f"{name}.npz").exists()
    ]
    if not pending:
        print(f"all {len(names)} targets already in {args.sweep_dir}")
        return 0
    print(f"{len(pending)} of {len(names)} targets to run: {', '.join(pending)}")

    dataset, index = featurize(args.work_dir / "inputs", args.work_dir)
    model, device = load_model(args.device)
    print(f"model on {device}\n")

    for name in pending:
        if name not in index:
            print(f"{name}  not featurized, skipping")
            continue

        started = time.time()
        batch = build_batch(dataset, index, name, device)
        sweep = run_sampling_sweep(
            model, batch,
            step_counts=args.steps,
            n_samples=args.samples,
            seed=args.seed,
        )
        path = save_sweep(sweep, args.sweep_dir / f"{name}.npz")
        print(f"{name}  {len(sweep)} step counts in {time.time() - started:.0f}s "
              f"-> {path.name}")

    print(f"\nsweeps in {args.sweep_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
