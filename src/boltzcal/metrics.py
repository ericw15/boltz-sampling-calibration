"""Structure comparison metrics.

lDDT follows the definition Boltz-1 uses internally when supervising its
confidence head: row atoms are the representative atoms, column atoms are the
center atoms of resolved residues, inclusion is decided on the experimental
distances, and four tolerance thresholds are averaged at equal weight. pLDDT is
the model's estimate of exactly this quantity, so the two are measured on the
same scale.
"""

import numpy as np

from .config import INCLUSION_RADIUS, LDDT_THRESHOLDS


def superpose(mobile, target):
    """Rotate and translate `mobile` onto `target`. Rows must correspond."""
    mobile_center = mobile.mean(axis=0)
    target_center = target.mean(axis=0)

    correlation = (mobile - mobile_center).T @ (target - target_center)
    left, _, right_transposed = np.linalg.svd(correlation)

    # guard against a reflection
    handedness = np.sign(np.linalg.det(right_transposed.T @ left.T))
    rotation = right_transposed.T @ np.diag([1.0, 1.0, handedness]) @ left.T

    return (rotation @ (mobile - mobile_center).T).T + target_center


def rmsd(coords_a, coords_b):
    """Kabsch RMSD between two (n_points, 3) arrays."""
    aligned = superpose(coords_a, coords_b)
    squared_error = ((aligned - coords_b) ** 2).sum()
    return float(np.sqrt(squared_error / len(coords_b)))


def per_residue_lddt(predicted_representative, predicted_center,
                     experimental_representative, experimental_center,
                     resolved):
    """Per-residue lDDT. Returns (n_residues,), NaN where nothing is scored."""
    experimental_distances = np.linalg.norm(
        experimental_representative[:, None, :] - experimental_center[None, :, :],
        axis=-1,
    )
    predicted_distances = np.linalg.norm(
        predicted_representative[:, None, :] - predicted_center[None, :, :],
        axis=-1,
    )

    not_self = ~np.eye(len(resolved), dtype=bool)
    scorable_pair = resolved[:, None] & resolved[None, :] & not_self
    included = (experimental_distances < INCLUSION_RADIUS) & scorable_pair

    deviation = np.abs(experimental_distances - predicted_distances)
    fraction_within_tolerance = np.mean(
        [deviation < threshold for threshold in LDDT_THRESHOLDS], axis=0
    )

    n_included = included.sum(axis=1)
    scores = np.full(len(resolved), np.nan)
    scored = n_included > 0
    scores[scored] = (
        (fraction_within_tolerance * included).sum(axis=1)[scored] / n_included[scored]
    )
    return scores


def mean_pairwise_rmsd(coords, residue_mask):
    """Mean CA-RMSD over every pair of samples."""
    selected = coords[:, residue_mask]
    distances = []
    for first in range(len(selected)):
        for second in range(first + 1, len(selected)):
            distances.append(rmsd(selected[first], selected[second]))
    if not distances:
        return np.nan
    return float(np.mean(distances))


def per_residue_spread(coords, residue_mask):
    """Root-mean-square fluctuation of each residue across samples, in angstroms."""
    selected = coords[:, residue_mask]
    aligned = np.stack([superpose(sample, selected[0]) for sample in selected])
    displacement = aligned - aligned.mean(axis=0)
    return np.sqrt((displacement ** 2).sum(axis=-1).mean(axis=0))


def correlation(first, second):
    """Pearson r between two flat arrays, ignoring NaN."""
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    usable = ~np.isnan(first) & ~np.isnan(second)
    first, second = first[usable], second[usable]
    if first.size < 3 or first.std() == 0 or second.std() == 0:
        return np.nan
    return float(np.corrcoef(first, second)[0, 1])
