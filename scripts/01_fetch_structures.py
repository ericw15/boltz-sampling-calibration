#!/usr/bin/env python3
"""Download the eight experimental NMR ensembles from RCSB.

    python scripts/01_fetch_structures.py

Writes data/structures/{PDB_ID}.cif. Files already present are left alone
unless --force is given.
"""

import argparse
import csv
import sys
import urllib.error
import urllib.request
from pathlib import Path

from boltzcal.config import DATA_DIR, REPO_ROOT
from boltzcal.references import load_reference

TARGET_LIST = REPO_ROOT / "data" / "targets.csv"
DOWNLOAD_URL = "https://files.rcsb.org/download/{pdb_id}.cif"


def read_target_list(path=TARGET_LIST):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def download(pdb_id, destination):
    url = DOWNLOAD_URL.format(pdb_id=pdb_id)
    with urllib.request.urlopen(url, timeout=120) as response:
        destination.write_bytes(response.read())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true",
                        help="re-download files that are already present")
    parser.add_argument("--data-dir", default=DATA_DIR, type=Path)
    args = parser.parse_args()

    data_dir = args.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)

    targets = read_target_list()
    failures = []

    for target in targets:
        pdb_id = target["pdb_id"]
        destination = data_dir / f"{pdb_id}.cif"

        if destination.exists() and not args.force:
            print(f"{pdb_id}  already present")
            continue

        try:
            download(pdb_id, destination)
        except urllib.error.URLError as error:
            print(f"{pdb_id}  download failed: {error}")
            failures.append(pdb_id)
            continue

        reference = load_reference(destination)
        expected = int(target["residues"])
        flag = "" if reference.n_residues == expected else f"  (expected {expected})"
        print(f"{pdb_id}  {reference.n_residues} residues, "
              f"{reference.n_conformers} conformers{flag}")

    if failures:
        print(f"\n{len(failures)} download(s) failed: {', '.join(failures)}")
        return 1

    print(f"\n{len(targets)} structures in {data_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
