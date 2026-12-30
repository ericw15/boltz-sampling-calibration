#!/usr/bin/env python3
"""Write Boltz YAML inputs, fetch MSAs, and featurize.

    python scripts/02_featurize.py

Sequences come from the deposited SEQRES of each structure, so the prediction
is indexed the same way as the experiment. MSAs are fetched once from the
ColabFold server and cached under work/processed/msa, which is the slow part of
this step.

Needs boltz installed. It does not need a GPU.
"""

import argparse
import shutil
import sys
from pathlib import Path

from boltzcal.config import DATA_DIR, WORK_DIR
from boltzcal.references import load_all
from boltzcal.sweep import featurize, write_yaml_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=DATA_DIR, type=Path)
    parser.add_argument("--work-dir", default=WORK_DIR, type=Path)
    parser.add_argument("--force", action="store_true",
                        help="delete cached featurization and rebuild it")
    parser.add_argument("--no-msa-server", action="store_true",
                        help="featurize without MSAs (single-sequence mode)")
    args = parser.parse_args()

    references = load_all(args.data_dir)
    print(f"{len(references)} references loaded")
    for reference in references.values():
        summary = reference.summary()
        print(f"  {summary['target']}  {summary['residues']} residues, "
              f"{summary['conformers']} conformers, "
              f"{summary['resolved_in_all']} modeled in all")

    processed = args.work_dir / "processed"
    if args.force and processed.exists():
        shutil.rmtree(processed)
        print(f"\nremoved {processed}")

    input_dir = write_yaml_inputs(references, args.work_dir / "inputs")
    print(f"\nYAML inputs in {input_dir}")

    dataset, index = featurize(
        input_dir, args.work_dir, use_msa_server=not args.no_msa_server
    )
    print(f"featurized {len(index)} targets into {processed}")

    missing = sorted(set(references) - set(index))
    if missing:
        print(f"\nnot featurized: {', '.join(missing)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
