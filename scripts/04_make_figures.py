#!/usr/bin/env python3
"""Rebuild every figure and table from the saved sweeps.

    python scripts/04_make_figures.py

Reads data/structures/*.cif and work/sweeps/*.npz. Needs neither a GPU nor
boltz. Writes PNGs to figures/ and CSVs to tables/.
"""

import argparse
import sys
from pathlib import Path

from boltzcal.config import (
    DATA_DIR,
    FIGURE_DIR,
    N_SAMPLES,
    REFERENCE_STEP_COUNT,
    SWEEP_DIR,
    TABLE_DIR,
)
from boltzcal.figures import build_all, save_all
from boltzcal.references import load_all
from boltzcal.summarize import (
    correlation_table,
    overlays_all,
    paired_all,
    spreads_all,
    summarize_all,
    summary_table,
)
from boltzcal.sweep import load_all_sweeps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=DATA_DIR, type=Path)
    parser.add_argument("--sweep-dir", default=SWEEP_DIR, type=Path)
    parser.add_argument("--figure-dir", default=FIGURE_DIR, type=Path)
    parser.add_argument("--table-dir", default=TABLE_DIR, type=Path)
    parser.add_argument("--steps", type=int, default=REFERENCE_STEP_COUNT,
                        help="step count for the single-slice figures")
    args = parser.parse_args()

    references = load_all(args.data_dir)
    sweeps = load_all_sweeps(args.sweep_dir)

    missing = sorted(set(sweeps) - set(references))
    if missing:
        print(f"sweeps with no reference structure: {', '.join(missing)}")
        return 1
    references = {name: references[name] for name in sweeps}
    print(f"{len(sweeps)} targets")

    summaries = summarize_all(sweeps, references)
    paired = paired_all(sweeps, references, args.steps)
    spreads = spreads_all(sweeps, references, args.steps)
    overlays = overlays_all(sweeps, references, args.steps)
    correlations = correlation_table(sweeps, references)

    args.table_dir.mkdir(parents=True, exist_ok=True)
    summary_table(summaries).to_csv(args.table_dir / "summary.csv")
    correlations.to_csv(args.table_dir / "correlations.csv")
    print(f"tables in {args.table_dir}")

    figures = build_all(summaries, paired, spreads, overlays, correlations,
                        n_samples=N_SAMPLES)
    written = save_all(figures, args.figure_dir)
    for path in written:
        print(f"  {path.name}")
    print(f"{len(written)} figures in {args.figure_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
