"""Saving and reloading a sweep.

The sweep is the expensive artifact, so the round trip has to be exact. These
tests also pin the fact that nothing in the analysis path imports torch.
"""

import sys

import numpy as np
import pytest

from boltzcal.sweep import SampleSet, load_all_sweeps, load_sweep, save_sweep

from .conftest import STEP_COUNTS, make_reference, make_sweep


def test_round_trip_is_exact(tmp_path):
    original = make_sweep(make_reference())
    path = save_sweep(original, tmp_path / "TEST.npz")
    restored = load_sweep(path)

    assert sorted(restored) == sorted(original)
    for steps in original:
        assert restored[steps].steps == steps
        for field in ("center_atoms", "representative_atoms", "plddt"):
            np.testing.assert_array_equal(
                getattr(restored[steps], field), getattr(original[steps], field)
            )


def test_save_creates_missing_directories(tmp_path):
    sweep = make_sweep(make_reference(), step_counts=[10])
    path = save_sweep(sweep, tmp_path / "a" / "b" / "TEST.npz")
    assert path.exists()


def test_load_all_keys_on_the_file_stem(tmp_path):
    for name in ("AAAA", "BBBB"):
        save_sweep(make_sweep(make_reference(name)), tmp_path / f"{name}.npz")
    sweeps = load_all_sweeps(tmp_path)
    assert sorted(sweeps) == ["AAAA", "BBBB"]
    assert sorted(sweeps["AAAA"]) == STEP_COUNTS


def test_load_all_explains_an_empty_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="03_run_sweep"):
        load_all_sweeps(tmp_path)


def test_sample_set_reports_its_own_shape():
    samples = SampleSet(
        steps=50,
        center_atoms=np.zeros((4, 12, 3)),
        representative_atoms=np.zeros((4, 12, 3)),
        plddt=np.zeros((4, 12)),
    )
    assert samples.n_samples == 4
    assert samples.n_residues == 12


def test_the_analysis_path_does_not_import_torch():
    """Figures and tables must rebuild on a laptop with no checkpoint."""
    assert "torch" not in sys.modules
    assert "boltz" not in sys.modules
