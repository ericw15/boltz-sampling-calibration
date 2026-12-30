"""Running Boltz-1 across a grid of sampling step counts.

This is the only module that needs a GPU, torch, or boltz installed. Results
are written to disk as .npz so that every downstream figure and table can be
regenerated without rerunning the model.

The sampler is stochastic. The starting coordinates are noise, and a fresh
random rotation and a fresh noise term enter at every step, so repeated
sampling from one input gives a distribution of structures. The seed is reset
before each call, which pins the starting noise. It cannot pin more than that:
runs at different step counts consume different numbers of random draws and
diverge from the first step onward.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import (
    BOLTZ_CACHE_DIR,
    MSA_PAIRING_STRATEGY,
    MSA_SERVER_URL,
    N_SAMPLES,
    RECYCLING_STEPS,
    SEED,
    STEP_COUNTS,
)


@dataclass
class SampleSet:
    """`n_samples` independent draws at one step count."""

    steps: int
    center_atoms: np.ndarray          # (n_samples, n_residues, 3)
    representative_atoms: np.ndarray  # (n_samples, n_residues, 3)
    plddt: np.ndarray                 # (n_samples, n_residues)

    @property
    def n_samples(self):
        return self.center_atoms.shape[0]

    @property
    def n_residues(self):
        return self.center_atoms.shape[1]


# --------------------------------------------------------------------------
# persistence
# --------------------------------------------------------------------------

def save_sweep(sweep, path):
    """Write {steps: SampleSet} to a single compressed .npz."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"step_counts": np.array(sorted(sweep), dtype=int)}
    for steps, samples in sweep.items():
        arrays[f"{steps}/center"] = samples.center_atoms
        arrays[f"{steps}/representative"] = samples.representative_atoms
        arrays[f"{steps}/plddt"] = samples.plddt
    np.savez_compressed(path, **arrays)
    return path


def load_sweep(path):
    """Read back a sweep written by `save_sweep`."""
    with np.load(path) as arrays:
        step_counts = [int(value) for value in arrays["step_counts"]]
        return {
            steps: SampleSet(
                steps=steps,
                center_atoms=arrays[f"{steps}/center"],
                representative_atoms=arrays[f"{steps}/representative"],
                plddt=arrays[f"{steps}/plddt"],
            )
            for steps in step_counts
        }


def load_all_sweeps(sweep_dir):
    """Every {target}.npz in a directory, keyed by file stem."""
    paths = sorted(Path(sweep_dir).glob("*.npz"))
    if not paths:
        raise FileNotFoundError(
            f"no sweep files in {sweep_dir}. Run scripts/03_run_sweep.py first."
        )
    return {path.stem: load_sweep(path) for path in paths}


# --------------------------------------------------------------------------
# model and inputs
# --------------------------------------------------------------------------

def default_device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(device=None, cache_dir=BOLTZ_CACHE_DIR):
    """Download the Boltz-1 checkpoint if needed and load it in eval mode.

    `predict_args` is a plain dict that `predict_step` reads on every call, so
    `sampling_steps` and `diffusion_samples` can be changed between predictions
    without reloading. `step_scale` is not in that dict. It goes into the
    diffusion module at construction, so changing it would need a reload.
    """
    from dataclasses import asdict

    from boltz.main import BoltzDiffusionParams, download_boltz1
    from boltz.model.models.boltz1 import Boltz1

    device = device or default_device()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = cache_dir / "boltz1_conf.ckpt"
    if not checkpoint_path.exists():
        download_boltz1(cache_dir)

    predict_args = {
        "recycling_steps": RECYCLING_STEPS,
        "sampling_steps": 200,
        "diffusion_samples": 1,
        "max_parallel_samples": 1,
        "write_confidence_summary": True,
        "write_full_pae": False,
        "write_full_pde": False,
    }

    model = Boltz1.load_from_checkpoint(
        checkpoint_path,
        strict=True,
        predict_args=predict_args,
        map_location=device,
        diffusion_process_args=asdict(BoltzDiffusionParams()),
        ema=False,
    )
    model.eval()
    return model, device


def write_yaml_inputs(references, input_dir):
    """One YAML per target.

    The `msa` key is left out on purpose. An explicit `msa: empty` sets the
    chain's msa_id to -1, and only chains with msa_id 0 are sent to the MSA
    server, so writing it would silently disable `use_msa_server`.
    """
    import yaml

    input_dir = Path(input_dir)
    input_dir.mkdir(parents=True, exist_ok=True)
    for reference in references.values():
        document = {
            "version": 1,
            "sequences": [{"protein": {"id": "A", "sequence": reference.sequence}}],
        }
        (input_dir / f"{reference.name}.yaml").write_text(
            yaml.safe_dump(document, sort_keys=False)
        )
    return input_dir


def featurize(input_dir, output_dir, cache_dir=BOLTZ_CACHE_DIR, use_msa_server=True):
    """Fetch MSAs and write featurized inputs.

    `process_inputs` skips any target whose record already exists under
    `processed/records/`, keyed by YAML stem, so a changed sequence silently
    reuses stale featurization. Delete `output_dir` to force a rebuild.
    """
    from boltz.data.module.inference import PredictionDataset
    from boltz.data.types import Manifest
    from boltz.main import check_inputs, process_inputs

    output_dir = Path(output_dir)
    cache_dir = Path(cache_dir)

    process_inputs(
        data=check_inputs(Path(input_dir)),
        out_dir=output_dir,
        ccd_path=cache_dir / "ccd.pkl",
        mol_dir=cache_dir / "mols",
        use_msa_server=use_msa_server,
        msa_server_url=MSA_SERVER_URL,
        msa_pairing_strategy=MSA_PAIRING_STRATEGY,
    )

    manifest = Manifest.load(output_dir / "processed" / "manifest.json")
    dataset = PredictionDataset(
        manifest=manifest,
        target_dir=output_dir / "processed" / "structures",
        msa_dir=output_dir / "processed" / "msa",
    )
    index = {record.id: position for position, record in enumerate(manifest.records)}
    return dataset, index


# --------------------------------------------------------------------------
# inference
# --------------------------------------------------------------------------

def to_residue_coordinates(batch, atom_coordinates):
    """Atom-level (n_samples, n_atoms, 3) to per-residue (representative, center).

    The batch carries the one-hot maps Boltz uses internally for this
    reduction, so applying them here guarantees the row and column atoms match
    what the confidence head was trained against.
    """
    import torch

    representative_map = batch["token_to_rep_atom"][0].float()
    center_map = batch["r_set_to_rep_atom"][0].float()

    coords = atom_coordinates.float()
    if coords.dim() == 4:            # (1, n_samples, n_atoms, 3)
        coords = coords[0]

    representative = torch.matmul(representative_map, coords)
    center = torch.matmul(center_map, coords)
    return representative.cpu().numpy(), center.cpu().numpy()


def build_batch(dataset, index, target_name, device):
    import torch
    from boltz.data.module.inference import collate

    batch = collate([dataset[index[target_name]]])
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def run_sampling_sweep(model, batch, step_counts=STEP_COUNTS,
                       n_samples=N_SAMPLES, seed=SEED):
    """One SampleSet per step count, everything moved to CPU as numpy."""
    import torch

    sweep = {}
    for steps in step_counts:
        model.predict_args["sampling_steps"] = steps
        model.predict_args["diffusion_samples"] = n_samples
        model.predict_args["max_parallel_samples"] = n_samples
        torch.manual_seed(seed)

        with torch.no_grad():
            prediction = model.predict_step(batch, 0)

        representative, center = to_residue_coordinates(batch, prediction["coords"])
        plddt = prediction["plddt"].float().cpu().numpy()
        if plddt.ndim == 1:
            plddt = plddt[None]

        sweep[steps] = SampleSet(
            steps=steps,
            center_atoms=center,
            representative_atoms=representative,
            plddt=plddt,
        )

        del prediction
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return sweep
