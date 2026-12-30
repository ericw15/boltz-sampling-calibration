"""Diffusion sampling steps and pLDDT calibration in Boltz-1.

The package splits into a part that needs a GPU and a part that does not.
`sweep` loads Boltz-1 and runs the sampler. Everything else reads the .npz
files that `sweep` writes, so figures and tables can be rebuilt on a laptop.
"""

from .config import N_SAMPLES, REFERENCE_STEP_COUNT, SEED, STEP_COUNTS
from .metrics import (
    correlation,
    mean_pairwise_rmsd,
    per_residue_lddt,
    per_residue_spread,
    rmsd,
    superpose,
)
from .references import Reference, load_all, load_reference
from .summarize import (
    build_overlay,
    confidence_versus_spread,
    correlation_table,
    lddt_against_best_conformer,
    overlays_all,
    paired_all,
    paired_scores,
    spreads_all,
    summarize_all,
    summarize_target,
    summary_table,
)
from .sweep import SampleSet, load_all_sweeps, load_sweep, save_sweep

__version__ = "1.0.0"

__all__ = [
    "N_SAMPLES",
    "REFERENCE_STEP_COUNT",
    "SEED",
    "STEP_COUNTS",
    "Reference",
    "SampleSet",
    "build_overlay",
    "confidence_versus_spread",
    "correlation",
    "correlation_table",
    "lddt_against_best_conformer",
    "load_all",
    "load_all_sweeps",
    "load_reference",
    "load_sweep",
    "mean_pairwise_rmsd",
    "overlays_all",
    "paired_all",
    "paired_scores",
    "per_residue_lddt",
    "per_residue_spread",
    "rmsd",
    "save_sweep",
    "spreads_all",
    "summarize_all",
    "summarize_target",
    "summary_table",
    "superpose",
]
