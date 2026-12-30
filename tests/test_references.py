"""Reading experimental ensembles.

The fixtures are written with gemmi and read back through the real loader, so
the SEQRES indexing, the glycine rule and the altloc filter are exercised
against actual mmCIF rather than a mock.
"""

import gemmi
import numpy as np
import pytest

from boltzcal.config import representative_atom
from boltzcal.references import load_all, load_reference, one_letter_code

SEQUENCE = ["MET", "ALA", "GLY", "SER", "LEU", "LYS", "GLY", "PHE"]
ATOM_OFFSET = {"N": 0.0, "CA": 1.0, "C": 2.0, "CB": 3.0}


def write_ensemble(path, sequence=SEQUENCE, n_conformers=3, missing=(),
                   altloc_residue=None):
    """A small NMR-style ensemble.

    `missing` lists zero-based sequence positions left out of every conformer.
    `altloc_residue` puts an A and a B conformation on one residue's CA.
    """
    structure = gemmi.Structure()
    structure.name = path.stem
    structure.spacegroup_hm = "P 1"

    for conformer_index in range(n_conformers):
        model = gemmi.Model(str(conformer_index + 1))
        chain = gemmi.Chain("A")

        for position, residue_name in enumerate(sequence):
            if position in missing:
                continue
            residue = gemmi.Residue()
            residue.name = residue_name
            residue.seqid = gemmi.SeqId(position + 1, " ")
            residue.label_seq = position + 1

            for atom_name in ATOM_OFFSET:
                if residue_name == "GLY" and atom_name == "CB":
                    continue
                atom = gemmi.Atom()
                atom.name = atom_name
                atom.element = gemmi.Element("C")
                atom.pos = gemmi.Position(
                    position * 3.0, conformer_index * 0.5, ATOM_OFFSET[atom_name]
                )
                if position == altloc_residue and atom_name == "CA":
                    atom.altloc = "A"
                    residue.add_atom(atom)

                    alternate = gemmi.Atom()
                    alternate.name = "CA"
                    alternate.element = gemmi.Element("C")
                    alternate.altloc = "B"
                    alternate.pos = gemmi.Position(999.0, 999.0, 999.0)
                    residue.add_atom(alternate)
                    continue
                residue.add_atom(atom)

            chain.add_residue(residue)
        model.add_chain(chain)
        structure.add_model(model)

    structure.setup_entities()
    structure.entities[0].full_sequence = list(sequence)
    structure.make_mmcif_document().write_file(str(path))
    return path


@pytest.fixture
def ensemble_path(tmp_path):
    return write_ensemble(tmp_path / "TEST.cif")


# --------------------------------------------------------------------------

def test_sequence_and_shape(ensemble_path):
    reference = load_reference(ensemble_path)
    assert reference.name == "TEST"
    assert reference.sequence == "MAGSLKGF"
    assert reference.n_residues == len(SEQUENCE)
    assert reference.n_conformers == 3
    assert reference.center_atoms.shape == (3, len(SEQUENCE), 3)
    assert reference.representative_atoms.shape == (3, len(SEQUENCE), 3)


def test_everything_is_resolved_when_nothing_is_missing(ensemble_path):
    assert load_reference(ensemble_path).resolved.all()


def test_missing_residues_hold_nan_slots_rather_than_shifting(tmp_path):
    """The point of SEQRES indexing: a gap does not move later residues."""
    full = load_reference(write_ensemble(tmp_path / "FULL.cif"))
    gapped = load_reference(write_ensemble(tmp_path / "GAP.cif", missing=(1,)))

    assert gapped.n_residues == full.n_residues
    assert not gapped.resolved[1]
    assert np.isnan(gapped.center_atoms[:, 1]).all()
    assert np.allclose(gapped.center_atoms[:, 5], full.center_atoms[:, 5])


def test_glycine_uses_ca_as_its_representative_atom(ensemble_path):
    reference = load_reference(ensemble_path)
    for position, residue_name in enumerate(SEQUENCE):
        if residue_name == "GLY":
            assert np.allclose(
                reference.representative_atoms[:, position],
                reference.center_atoms[:, position],
            )
        else:
            assert not np.allclose(
                reference.representative_atoms[:, position],
                reference.center_atoms[:, position],
            )


def test_representative_atom_rule():
    assert representative_atom("GLY") == "CA"
    assert representative_atom("ALA") == "CB"


def test_only_the_first_altloc_is_kept(tmp_path):
    path = write_ensemble(tmp_path / "ALT.cif", altloc_residue=3)
    reference = load_reference(path)
    assert reference.center_atoms[0, 3, 0] < 100.0


def test_one_letter_code_falls_back_to_x():
    assert one_letter_code("ALA") == "A"
    assert one_letter_code("NOTAREALRESIDUE") == "X"


def test_summary_counts_add_up(tmp_path):
    reference = load_reference(write_ensemble(tmp_path / "S.cif", missing=(0, 7)))
    summary = reference.summary()
    assert summary["resolved_in_all"] + summary["unresolved"] == summary["residues"]
    assert summary["unresolved"] == 2


def test_load_all_reads_a_directory(tmp_path):
    for name in ("AAAA", "BBBB"):
        write_ensemble(tmp_path / f"{name}.cif")
    references = load_all(tmp_path)
    assert sorted(references) == ["AAAA", "BBBB"]


def test_load_all_explains_an_empty_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="01_fetch_structures"):
        load_all(tmp_path)
