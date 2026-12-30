"""The metrics, checked against cases with a known answer."""

import numpy as np
import pytest

from boltzcal.config import INCLUSION_RADIUS
from boltzcal.metrics import (
    correlation,
    mean_pairwise_rmsd,
    per_residue_lddt,
    per_residue_spread,
    rmsd,
    superpose,
)

from .conftest import helix


def random_rotation(seed=0):
    rng = np.random.default_rng(seed)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    return rotation


# --------------------------------------------------------------------------
# superposition
# --------------------------------------------------------------------------

def test_superpose_recovers_a_rigid_transform():
    target = helix(30)
    moved = (random_rotation(3) @ target.T).T + np.array([11.0, -4.0, 2.5])
    assert rmsd(moved, target) == pytest.approx(0.0, abs=1e-8)


def test_superpose_is_identity_for_identical_coordinates():
    coords = helix(20)
    assert np.allclose(superpose(coords, coords), coords, atol=1e-8)


def test_superpose_does_not_reflect():
    """A mirrored helix is not superposable, so the RMSD must stay large."""
    target = helix(30)
    mirrored = target * np.array([1.0, 1.0, -1.0])
    assert rmsd(mirrored, target) > 1.0


def test_rmsd_matches_hand_computation_for_a_pure_offset():
    coords = helix(12)
    shifted = coords + np.array([0.0, 0.0, 3.0])
    # a constant offset is removed by the superposition
    assert rmsd(shifted, coords) == pytest.approx(0.0, abs=1e-8)


def test_rmsd_of_isotropic_displacement():
    """Displacing one point by d in n points gives d / sqrt(n) before fitting."""
    coords = helix(50)
    perturbed = coords.copy()
    perturbed[10] += np.array([1.0, 0.0, 0.0])
    assert 0.0 < rmsd(perturbed, coords) <= 1.0 / np.sqrt(50) + 1e-6


# --------------------------------------------------------------------------
# lDDT
# --------------------------------------------------------------------------

def test_lddt_is_one_for_a_perfect_prediction():
    representative = helix(20) + 1.0
    center = helix(20)
    resolved = np.ones(20, dtype=bool)

    scores = per_residue_lddt(representative, center, representative, center, resolved)
    assert np.allclose(scores, 1.0)


def test_lddt_is_invariant_to_rigid_motion():
    """lDDT is built from internal distances, so it needs no superposition."""
    representative = helix(20) + 1.0
    center = helix(20)
    resolved = np.ones(20, dtype=bool)

    rotation = random_rotation(7)
    moved_representative = (rotation @ representative.T).T + 5.0
    moved_center = (rotation @ center.T).T + 5.0

    scores = per_residue_lddt(
        moved_representative, moved_center, representative, center, resolved
    )
    assert np.allclose(scores, 1.0)


def test_lddt_falls_as_the_prediction_degrades():
    center = helix(24)
    representative = center + 1.0
    resolved = np.ones(24, dtype=bool)
    rng = np.random.default_rng(0)

    previous = 1.1
    for noise in (0.1, 0.5, 2.0, 8.0):
        perturbed = center + rng.normal(scale=noise, size=center.shape)
        score = np.nanmean(per_residue_lddt(
            perturbed + 1.0, perturbed, representative, center, resolved
        ))
        assert score < previous
        previous = score


def test_lddt_is_nan_where_a_residue_is_unresolved():
    center = helix(20)
    representative = center + 1.0
    resolved = np.ones(20, dtype=bool)
    resolved[5] = False

    scores = per_residue_lddt(representative, center, representative, center, resolved)
    assert np.isnan(scores[5])
    assert not np.isnan(scores[[4, 6]]).any()


def test_lddt_excludes_self_pairs():
    """A residue scored against itself would add a free perfect pair."""
    center = np.zeros((2, 3))
    center[1] = [100.0, 0.0, 0.0]   # second residue beyond the inclusion radius
    representative = center.copy()
    resolved = np.ones(2, dtype=bool)

    scores = per_residue_lddt(representative, center, representative, center, resolved)
    assert np.isnan(scores).all()


def test_lddt_inclusion_uses_experimental_distances():
    """A pair outside the radius in the experiment is never scored."""
    experimental_center = np.array([[0.0, 0, 0], [INCLUSION_RADIUS + 5, 0, 0]])
    predicted_center = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    resolved = np.ones(2, dtype=bool)

    scores = per_residue_lddt(
        predicted_center, predicted_center,
        experimental_center, experimental_center,
        resolved,
    )
    assert np.isnan(scores).all()


def test_lddt_threshold_weighting():
    """A uniform 1.5 A distance error passes two of four thresholds."""
    experimental = np.array([[0.0, 0, 0], [5.0, 0, 0]])
    predicted = np.array([[0.0, 0, 0], [6.5, 0, 0]])
    resolved = np.ones(2, dtype=bool)

    scores = per_residue_lddt(
        predicted, predicted, experimental, experimental, resolved
    )
    assert np.allclose(scores, 0.5)


# --------------------------------------------------------------------------
# agreement between samples
# --------------------------------------------------------------------------

def test_mean_pairwise_rmsd_is_zero_for_identical_samples():
    coords = np.stack([helix(20)] * 4)
    mask = np.ones(20, dtype=bool)
    assert mean_pairwise_rmsd(coords, mask) == pytest.approx(0.0, abs=1e-8)


def test_mean_pairwise_rmsd_needs_two_samples():
    coords = helix(20)[None]
    assert np.isnan(mean_pairwise_rmsd(coords, np.ones(20, dtype=bool)))


def test_mean_pairwise_rmsd_grows_with_noise():
    rng = np.random.default_rng(0)
    base = helix(30)
    mask = np.ones(30, dtype=bool)

    values = [
        mean_pairwise_rmsd(
            base + rng.normal(scale=noise, size=(5,) + base.shape), mask
        )
        for noise in (0.1, 0.5, 2.0)
    ]
    assert values == sorted(values)


def test_per_residue_spread_is_zero_for_identical_samples():
    coords = np.stack([helix(15)] * 3)
    spread = per_residue_spread(coords, np.ones(15, dtype=bool))
    assert np.allclose(spread, 0.0, atol=1e-8)


def test_per_residue_spread_finds_the_mobile_residue():
    rng = np.random.default_rng(1)
    base = helix(20)
    coords = np.stack([base.copy() for _ in range(6)])
    coords[:, 7] += rng.normal(scale=4.0, size=(6, 3))

    spread = per_residue_spread(coords, np.ones(20, dtype=bool))
    assert int(np.argmax(spread)) == 7


def test_per_residue_spread_honors_the_mask():
    coords = np.stack([helix(10)] * 3)
    mask = np.zeros(10, dtype=bool)
    mask[2:6] = True
    assert per_residue_spread(coords, mask).shape == (4,)


# --------------------------------------------------------------------------
# correlation
# --------------------------------------------------------------------------

def test_correlation_of_a_line_is_one():
    values = np.linspace(0, 1, 40)
    assert correlation(values, 3 * values + 2) == pytest.approx(1.0)
    assert correlation(values, -values) == pytest.approx(-1.0)


def test_correlation_ignores_nan_pairs():
    first = np.array([1.0, 2.0, 3.0, 4.0, np.nan])
    second = np.array([2.0, 4.0, 6.0, 8.0, 1.0])
    assert correlation(first, second) == pytest.approx(1.0)


def test_correlation_is_nan_without_variation():
    assert np.isnan(correlation(np.ones(10), np.arange(10.0)))
    assert np.isnan(correlation([1.0, 2.0], [2.0, 4.0]))
