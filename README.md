# Boltz-1 Sampling Calibration

Measures how the number of diffusion sampling steps affects Boltz-1's accuracy,
and whether its pLDDT confidence score is calibrated against the lDDT it
predicts. Runs eight solution-NMR targets over six step counts, five samples
each. The report is in [`paper/report.pdf`](paper/report.pdf).

## Install

```bash
pip install -e .            # analysis only
pip install -e ".[sweep]"   # adds boltz and torch, needed to run the model
```

## Usage

```bash
python scripts/01_fetch_structures.py   # mmCIF from RCSB, already committed
python scripts/02_featurize.py          # MSAs from the ColabFold server
python scripts/03_run_sweep.py          # inference, needs a GPU
python scripts/04_make_figures.py       # writes figures/ and tables/
```

Or `make structures featurize sweep figures`. All scripts take `--help`.

To rerun part of the sweep:

```bash
python scripts/03_run_sweep.py --targets 7QAB 7LDF --steps 10 25 50 --samples 3
```

## Project structure

```
src/boltzcal/
  config.py       experiment constants
  references.py   mmCIF parsing, indexed by SEQRES position
  metrics.py      lDDT, Kabsch RMSD, per-residue spread, Pearson r
  sweep.py        Boltz-1 inference and .npz checkpointing
  summarize.py    sweeps to rows and tables
  figures.py      the report figures
scripts/          the pipeline, run in order
tests/            pytest suite, no GPU required
data/             the eight target structures and their metadata
paper/            LaTeX source and the submitted PDF
notebooks/        exploratory notebook
```

`sweep.py` is the only module that imports torch or boltz, and it imports them
inside functions. Everything else reads the `.npz` files it writes to
`work/sweeps/`, so figures rebuild without a GPU or a checkpoint and an
interrupted sweep resumes per target.

Scoring conventions (lDDT definition, conformer selection, SEQRES indexing) are
in section 2.3 of the paper.

## Development

```bash
make test
make lint
```

## License

MIT. Structures in `data/` come from the PDB under its own terms. Boltz-1 is
MIT licensed and is not vendored here.
