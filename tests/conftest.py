"""Synthetic fixtures.

Nothing in the test suite touches a GPU, a checkpoint, or the network. A
reference is a helix with a couple of unmodeled residues, and a sweep is that
helix with noise whose amplitude falls as the step count rises, which is the
qualitative behavior the real sweep shows.
"""

import numpy as np
import pytest

from boltzcal.references import Reference
from boltzcal.sweep import SampleSet

STEP_COUNTS = [10, 25, 50, 100, 200, 500]


def helix(n_residues, rise=1.5, radius=2.3, turn=1.75, offset=0.0):
    angle = np.arange(n_residues) * turn + offset
    return np.stack(
        [radius * np.cos(angle), radius * np.sin(angle), rise * np.arange(n_residues)],
        axis=-1,
    )


def make_reference(name="TEST", n_residues=24, n_conformers=4, unmodeled=(0, 23),
                   seed=0):
    """A small NMR-like ensemble with NaN slots for unmodeled residues."""
    rng = np.random.default_rng(seed)
    backbone = helix(n_residues)

    center = np.stack([
        backbone + rng.normal(scale=0.25, size=backbone.shape)
        for _ in range(n_conformers)
    ])
    representative = center + rng.normal(scale=0.1, size=center.shape) + 1.2

    for residue in unmodeled:
        center[:, residue] = np.nan
        representative[:, residue] = np.nan

    return Reference(
        name=name,
        sequence="A" * n_residues,
        center_atoms=center,
        representative_atoms=representative,
    )


def make_sweep(reference, step_counts=STEP_COUNTS, n_samples=5, seed=1):
    """Noise falls with step count, so accuracy rises and spread falls."""
    rng = np.random.default_rng(seed)
    truth_center = np.nan_to_num(reference.center_atoms[0], nan=0.0)
    truth_representative = np.nan_to_num(reference.representative_atoms[0], nan=0.0)
    shape = (n_samples,) + truth_center.shape

    sweep = {}
    for steps in step_counts:
        noise = 3.0 / np.sqrt(steps)
        center = truth_center + rng.normal(scale=noise, size=shape)
        representative = truth_representative + rng.normal(scale=noise, size=shape)
        plddt = np.clip(
            rng.normal(loc=1.0 - noise / 4, scale=0.05, size=shape[:2]), 0.0, 1.0
        )
        sweep[steps] = SampleSet(
            steps=steps,
            center_atoms=center,
            representative_atoms=representative,
            plddt=plddt,
        )
    return sweep


@pytest.fixture
def reference():
    return make_reference()


@pytest.fixture
def sweep(reference):
    return make_sweep(reference)


@pytest.fixture
def references():
    return {name: make_reference(name, seed=index)
            for index, name in enumerate(["AAAA", "BBBB", "CCCC"])}


@pytest.fixture
def sweeps(references):
    return {name: make_sweep(ref, seed=index)
            for index, (name, ref) in enumerate(references.items())}
