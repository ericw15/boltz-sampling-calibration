"""Experimental NMR ensembles, indexed by SEQRES position.

Coordinates are indexed by position in the deposited polymer sequence rather
than by walking the atom records. A residue present in the deposited sequence
but missing from the coordinates (an expression tag, a disordered terminus)
occupies a slot filled with NaN instead of shifting every residue after it.
Predicted arrays follow the input sequence, so the two line up by index with no
alignment step.
"""

from dataclasses import dataclass
from pathlib import Path

import gemmi
import numpy as np

from .config import representative_atom


@dataclass
class Reference:
    """One experimental NMR ensemble."""

    name: str
    sequence: str
    center_atoms: np.ndarray           # (n_conformers, n_residues, 3), CA
    representative_atoms: np.ndarray   # (n_conformers, n_residues, 3), CB / CA for GLY

    @property
    def n_conformers(self):
        return self.center_atoms.shape[0]

    @property
    def n_residues(self):
        return len(self.sequence)

    @property
    def resolved(self):
        """Residues modeled in every conformer of the ensemble."""
        center_present = ~np.isnan(self.center_atoms[..., 0]).any(axis=0)
        representative_present = ~np.isnan(self.representative_atoms[..., 0]).any(axis=0)
        return center_present & representative_present

    def summary(self):
        return {
            "target": self.name,
            "residues": self.n_residues,
            "conformers": self.n_conformers,
            "resolved_in_all": int(self.resolved.sum()),
            "unresolved": int((~self.resolved).sum()),
        }


def one_letter_code(residue_name):
    info = gemmi.find_tabulated_residue(residue_name)
    if info is None or not info.one_letter_code.isalpha():
        return "X"
    return info.one_letter_code.upper()


def load_reference(path):
    """Read an mmCIF NMR ensemble into a Reference."""
    structure = gemmi.read_structure(str(path))
    structure.setup_entities()

    polymer_entities = [
        entity for entity in structure.entities
        if entity.entity_type == gemmi.EntityType.Polymer
    ]
    if not polymer_entities:
        raise ValueError(f"{path}: no polymer entity")
    entity = max(polymer_entities, key=lambda e: len(e.full_sequence))

    # microheterogeneity is written "ALA,GLY", so take the first
    residue_names = [item.split(",")[0] for item in entity.full_sequence]
    sequence = "".join(one_letter_code(name) for name in residue_names)
    representative_name = [representative_atom(name) for name in residue_names]

    n_conformers = len(structure)
    n_residues = len(residue_names)
    center = np.full((n_conformers, n_residues, 3), np.nan)
    representative = np.full((n_conformers, n_residues, 3), np.nan)

    for conformer_index, conformer in enumerate(structure):
        for chain in conformer:
            for residue in chain:
                position_in_sequence = residue.label_seq
                if position_in_sequence is None:
                    continue
                if not 1 <= position_in_sequence <= n_residues:
                    continue
                row = position_in_sequence - 1
                for atom in residue:
                    if atom.altloc not in ("\0", " ", "", "A"):
                        continue
                    xyz = (atom.pos.x, atom.pos.y, atom.pos.z)
                    if atom.name == "CA":
                        center[conformer_index, row] = xyz
                    if atom.name == representative_name[row]:
                        representative[conformer_index, row] = xyz

    return Reference(
        name=Path(path).stem,
        sequence=sequence,
        center_atoms=center,
        representative_atoms=representative,
    )


def load_all(data_dir):
    """Every .cif in a directory, keyed by file stem."""
    paths = sorted(Path(data_dir).glob("*.cif"))
    if not paths:
        raise FileNotFoundError(
            f"no .cif files in {data_dir}. Run scripts/01_fetch_structures.py first."
        )
    return {path.stem: load_reference(path) for path in paths}
