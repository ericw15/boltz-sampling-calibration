"""Reducing a sweep to the rows and arrays the figures consume.

Everything here is restricted to residues modeled in every conformer of the
reference ensemble, so lDDT denominators are identical at every point of a
sweep.
"""

import numpy as np
import pandas as pd

from .config import REFERENCE_STEP_COUNT, STEP_COUNTS
from .metrics import (
    correlation,
    mean_pairwise_rmsd,
    per_residue_lddt,
    per_residue_spread,
    rmsd,
    superpose,
)


def lddt_against_best_conformer(samples, reference):
    """Per-sample per-residue lDDT against the best-matching conformer.

    An NMR ensemble is a set of models all consistent with the restraint data,
    so a prediction is not penalized for matching one member rather than
    another. The conformer is chosen once per sample by mean score, not per
    residue: a per-residue maximum over the ensemble would inflate the result
    and correspond to no single experimental model.

    Returns (scores (n_samples, n_residues), chosen_conformer (n_samples,)).
    """
    resolved = reference.resolved
    n_samples = samples.n_samples
    n_conformers = reference.n_conformers

    scores = np.full((n_samples, n_conformers, reference.n_residues), np.nan)
    for sample_index in range(n_samples):
        for conformer_index in range(n_conformers):
            scores[sample_index, conformer_index] = per_residue_lddt(
                samples.representative_atoms[sample_index],
                samples.center_atoms[sample_index],
                reference.representative_atoms[conformer_index],
                reference.center_atoms[conformer_index],
                resolved,
            )

    mean_per_conformer = np.nanmean(scores, axis=2)
    chosen = np.nanargmax(mean_per_conformer, axis=1)
    return scores[np.arange(n_samples), chosen], chosen


def summarize_target(sweep, reference):
    """One row per step count."""
    resolved = reference.resolved
    rows = []
    for steps in sorted(sweep):
        samples = sweep[steps]
        lddt_scores, chosen = lddt_against_best_conformer(samples, reference)
        confidence = samples.plddt[:, resolved]

        distance_to_experiment = [
            rmsd(samples.center_atoms[sample][resolved],
                 reference.center_atoms[chosen[sample]][resolved])
            for sample in range(samples.n_samples)
        ]

        rows.append({
            "steps": steps,
            "lddt": float(np.nanmean(lddt_scores)),
            "lddt_sd": float(np.nanstd(np.nanmean(lddt_scores, axis=1))),
            "ca_rmsd": float(np.mean(distance_to_experiment)),
            "ca_rmsd_sd": float(np.std(distance_to_experiment)),
            "plddt": float(np.nanmean(confidence)),
            "bias": float(np.nanmean(confidence) - np.nanmean(lddt_scores)),
            "sample_rmsd": mean_pairwise_rmsd(samples.center_atoms, resolved),
        })
    return rows


def paired_scores(sweep, reference, steps):
    """(confidence, accuracy), each (n_samples, n_resolved_residues)."""
    resolved = reference.resolved
    samples = sweep[steps]
    lddt_scores, _ = lddt_against_best_conformer(samples, reference)
    return samples.plddt[:, resolved], lddt_scores[:, resolved]


def confidence_versus_spread(sweep, reference, steps):
    """(mean confidence per residue, spread per residue in angstroms)."""
    resolved = reference.resolved
    samples = sweep[steps]
    return (
        samples.plddt[:, resolved].mean(axis=0),
        per_residue_spread(samples.center_atoms, resolved),
    )


def build_overlay(sweep, reference, steps, sample_index=0):
    """Superposed (predicted, experimental, lddt, mean_lddt) over resolved residues."""
    resolved = reference.resolved
    samples = sweep[steps]
    scores, chosen = lddt_against_best_conformer(samples, reference)

    conformer = chosen[sample_index]
    score = scores[sample_index]

    experimental = reference.center_atoms[conformer][resolved]
    predicted = superpose(samples.center_atoms[sample_index][resolved], experimental)

    return (predicted, experimental, np.nan_to_num(score[resolved]),
            float(np.nanmean(score)))


# --------------------------------------------------------------------------
# collections across all targets
# --------------------------------------------------------------------------

def summarize_all(sweeps, references):
    return {name: summarize_target(sweeps[name], references[name]) for name in sweeps}


def paired_all(sweeps, references, steps=REFERENCE_STEP_COUNT):
    return {name: paired_scores(sweeps[name], references[name], steps) for name in sweeps}


def spreads_all(sweeps, references, steps=REFERENCE_STEP_COUNT):
    return {
        name: confidence_versus_spread(sweeps[name], references[name], steps)
        for name in sweeps
    }


def overlays_all(sweeps, references, steps=REFERENCE_STEP_COUNT):
    return {
        name: build_overlay(sweeps[name], references[name], steps) for name in sweeps
    }


def summary_table(summaries):
    """Long-form table, one row per (target, step count)."""
    return pd.concat(
        {name: pd.DataFrame(rows).set_index("steps") for name, rows in summaries.items()},
        names=["target"],
    )


def correlation_table(sweeps, references, step_counts=STEP_COUNTS):
    """Pearson r between per-residue pLDDT and lDDT, within each cell."""
    table = pd.DataFrame(index=list(sweeps), columns=step_counts, dtype=float)
    for name in sweeps:
        for steps in step_counts:
            confidence, accuracy = paired_scores(sweeps[name], references[name], steps)
            table.loc[name, steps] = correlation(confidence.ravel(), accuracy.ravel())
    return table
