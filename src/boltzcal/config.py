"""Experiment configuration.

Every number that defines the experiment lives here, so a reader does not have
to hunt through figure captions to find out what was run.
"""

from pathlib import Path

# --- the sweep ------------------------------------------------------------
STEP_COUNTS = [10, 25, 50, 100, 200, 500]
N_SAMPLES = 5
SEED = 0
RECYCLING_STEPS = 3

# step count used for the per-residue figures
REFERENCE_STEP_COUNT = 200

# --- lDDT, matching Boltz-1's internal confidence supervision -------------
INCLUSION_RADIUS = 15.0                      # angstroms
LDDT_THRESHOLDS = (0.5, 1.0, 2.0, 4.0)       # angstroms

# Boltz-1 res_to_center_atom is CA for every amino acid.
# Boltz-1 res_to_disto_atom is CB, except glycine where it is CA.
CENTER_ATOM = "CA"


def representative_atom(residue_name):
    """The atom Boltz-1 uses as the row atom of its lDDT."""
    return "CA" if residue_name == "GLY" else "CB"


# --- target selection -----------------------------------------------------
# Boltz-1 trained on PDB entries released before this date. Every target in
# this study was released after it.
BOLTZ1_TRAINING_CUTOFF = "2021-09-30"

# --- MSAs -----------------------------------------------------------------
MSA_SERVER_URL = "https://api.colabfold.com"
MSA_PAIRING_STRATEGY = "greedy"

# --- paths ----------------------------------------------------------------
# Resolved relative to the repository root unless overridden on the command line.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "structures"      # experimental mmCIF files
WORK_DIR = REPO_ROOT / "work"                     # YAMLs and featurized inputs
SWEEP_DIR = REPO_ROOT / "work" / "sweeps"         # saved sampling results
FIGURE_DIR = REPO_ROOT / "figures"
TABLE_DIR = REPO_ROOT / "tables"
BOLTZ_CACHE_DIR = Path("~/.boltz").expanduser()   # checkpoint and CCD


def caption():
    """Standard provenance line for every figure."""
    return (
        f"{N_SAMPLES} diffusion samples per point, seed {SEED}, "
        "MSAs from the ColabFold server"
    )
