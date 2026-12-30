"""Reduction of a sweep to rows, arrays and tables."""

import numpy as np
import pytest

from boltzcal.summarize import (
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

from .conftest import STEP_COUNTS, make_reference, make_sweep


def test_best_conformer_is_chosen_once_per_sample(reference, sweep):
    scores, chosen = lddt_against_best_conformer(sweep[200], reference)
    assert scores.shape == (5, reference.n_residues)
    assert chosen.shape == (5,)
    assert set(chosen) <= set(range(reference.n_conformers))


def test_best_conformer_beats_every_other_conformer(reference, sweep):
    """Whatever is chosen must have the highest mean score for that sample."""
    from boltzcal.metrics import per_residue_lddt

    samples = sweep[200]
    scores, chosen = lddt_against_best_conformer(samples, reference)

    for sample in range(samples.n_samples):
        per_conformer = [
            np.nanmean(per_residue_lddt(
                samples.representative_atoms[sample],
                samples.center_atoms[sample],
                reference.representative_atoms[conformer],
                reference.center_atoms[conformer],
                reference.resolved,
            ))
            for conformer in range(reference.n_conformers)
        ]
        assert chosen[sample] == int(np.argmax(per_conformer))
        assert np.nanmean(scores[sample]) == pytest.approx(max(per_conformer))


def test_unresolved_residues_are_never_scored(reference, sweep):
    scores, _ = lddt_against_best_conformer(sweep[200], reference)
    assert np.isnan(scores[:, ~reference.resolved]).all()


# --------------------------------------------------------------------------

def test_summary_rows_cover_every_step_count(reference, sweep):
    rows = summarize_target(sweep, reference)
    assert [row["steps"] for row in rows] == STEP_COUNTS
    for row in rows:
        assert set(row) == {
            "steps", "lddt", "lddt_sd", "ca_rmsd", "ca_rmsd_sd",
            "plddt", "bias", "sample_rmsd",
        }


def test_summary_values_are_finite_and_in_range(reference, sweep):
    for row in summarize_target(sweep, reference):
        assert 0.0 <= row["lddt"] <= 1.0
        assert 0.0 <= row["plddt"] <= 1.0
        assert row["ca_rmsd"] >= 0.0
        assert row["sample_rmsd"] >= 0.0
        assert np.isfinite(list(row.values())).all()


def test_accuracy_rises_and_disagreement_falls_with_step_count(reference, sweep):
    """The fixture builds in this trend, so the reduction must preserve it."""
    rows = summarize_target(sweep, reference)
    assert rows[0]["lddt"] < rows[-1]["lddt"]
    assert rows[0]["ca_rmsd"] > rows[-1]["ca_rmsd"]
    assert rows[0]["sample_rmsd"] > rows[-1]["sample_rmsd"]


def test_bias_is_confidence_minus_accuracy(reference, sweep):
    for row in summarize_target(sweep, reference):
        assert row["bias"] == pytest.approx(row["plddt"] - row["lddt"])


def test_a_perfect_prediction_scores_one_and_has_no_error():
    """An exact copy of conformer 0 should come back as lDDT 1 and RMSD 0."""
    reference = make_reference(n_conformers=2, unmodeled=())
    sweep = make_sweep(reference, step_counts=[200], n_samples=2)
    samples = sweep[200]
    samples.center_atoms[:] = reference.center_atoms[0]
    samples.representative_atoms[:] = reference.representative_atoms[0]

    row = summarize_target(sweep, reference)[0]
    assert row["lddt"] == pytest.approx(1.0)
    assert row["ca_rmsd"] == pytest.approx(0.0, abs=1e-6)
    assert row["sample_rmsd"] == pytest.approx(0.0, abs=1e-6)


# --------------------------------------------------------------------------

def test_paired_scores_are_restricted_to_resolved_residues(reference, sweep):
    confidence, accuracy = paired_scores(sweep, reference, 200)
    n_resolved = int(reference.resolved.sum())
    assert confidence.shape == accuracy.shape == (5, n_resolved)
    assert not np.isnan(accuracy).any()


def test_spread_arrays_line_up(reference, sweep):
    confidence, spread = confidence_versus_spread(sweep, reference, 200)
    n_resolved = int(reference.resolved.sum())
    assert confidence.shape == spread.shape == (n_resolved,)
    assert (spread >= 0).all()


def test_overlay_is_superposed_and_scored(reference, sweep):
    predicted, experimental, score, mean_score = build_overlay(sweep, reference, 200)
    n_resolved = int(reference.resolved.sum())
    assert predicted.shape == experimental.shape == (n_resolved, 3)
    assert score.shape == (n_resolved,)
    assert not np.isnan(score).any()
    assert 0.0 <= mean_score <= 1.0

    # superposition means the two centroids coincide
    assert np.allclose(predicted.mean(axis=0), experimental.mean(axis=0), atol=1e-8)


# --------------------------------------------------------------------------

def test_collections_cover_every_target(sweeps, references):
    assert set(summarize_all(sweeps, references)) == set(sweeps)
    assert set(paired_all(sweeps, references)) == set(sweeps)
    assert set(spreads_all(sweeps, references)) == set(sweeps)
    assert set(overlays_all(sweeps, references)) == set(sweeps)


def test_summary_table_shape(sweeps, references):
    table = summary_table(summarize_all(sweeps, references))
    assert len(table) == len(sweeps) * len(STEP_COUNTS)
    assert list(table.index.names) == ["target", "steps"]


def test_correlation_table_shape_and_range(sweeps, references):
    table = correlation_table(sweeps, references, STEP_COUNTS)
    assert table.shape == (len(sweeps), len(STEP_COUNTS))
    finite = table.to_numpy(dtype=float)
    finite = finite[~np.isnan(finite)]
    assert ((finite >= -1.0) & (finite <= 1.0)).all()
