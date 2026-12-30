"""Every figure in the report, drawn from synthetic data.

These are smoke tests with teeth: they draw the real functions, check the
panel count and the saved files, and fail on any matplotlib warning. They do
not check that a figure looks right, which is what `make figures` is for.
"""

import warnings

import matplotlib
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from boltzcal.figures import build_all, figure_overlays, save_all  # noqa: E402
from boltzcal.summarize import (  # noqa: E402
    correlation_table,
    overlays_all,
    paired_all,
    spreads_all,
    summarize_all,
)

EXPECTED = {
    "accuracy_and_confidence",
    "lddt_to_experiment",
    "ca_rmsd_to_experiment",
    "ca_rmsd_between_samples",
    "calibration_gap",
    "calibration_per_residue",
    "correlation_heatmap",
    "self_consistency",
    "backbone_overlays",
}


@pytest.fixture
def figure_inputs(sweeps, references):
    summaries = summarize_all(sweeps, references)
    return (
        summaries,
        paired_all(sweeps, references),
        spreads_all(sweeps, references),
        overlays_all(sweeps, references),
        correlation_table(sweeps, references),
    )


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_build_all_draws_the_whole_report_set(figure_inputs):
    figures = build_all(*figure_inputs)
    assert set(figures) == EXPECTED
    assert all(isinstance(fig, plt.Figure) for fig in figures.values())


def test_one_panel_per_target(figure_inputs, sweeps):
    figures = build_all(*figure_inputs)
    for slug, fig in figures.items():
        if slug == "correlation_heatmap":
            continue
        visible = [ax for ax in fig.axes
                   if ax.get_visible() and ax.get_title(loc="left")]
        assert len(visible) == len(sweeps), slug


def test_panel_titles_name_the_targets(figure_inputs, sweeps):
    fig = build_all(*figure_inputs)["calibration_gap"]
    titles = [ax.get_title(loc="left") for ax in fig.axes if ax.get_visible()]
    assert sorted(titles) == sorted(sweeps)


def test_heatmap_cell_count(figure_inputs, sweeps):
    correlations = figure_inputs[-1]
    fig = build_all(*figure_inputs)["correlation_heatmap"]
    labels = [text.get_text() for text in fig.axes[0].texts]
    assert len(labels) == correlations.notna().to_numpy().sum()


def test_save_all_writes_one_png_per_figure(figure_inputs, tmp_path):
    written = save_all(build_all(*figure_inputs), tmp_path)
    assert {path.stem for path in written} == EXPECTED
    assert all(path.stat().st_size > 0 for path in written)


def test_save_all_creates_the_directory(figure_inputs, tmp_path):
    target = tmp_path / "does" / "not" / "exist"
    save_all(build_all(*figure_inputs), target)
    assert target.is_dir()


def test_overlays_handle_an_odd_target_count(sweeps, references):
    """The grid hides unused panels rather than drawing empty axes."""
    name = sorted(sweeps)[0]
    fig = figure_overlays(overlays_all({name: sweeps[name]}, {name: references[name]}))
    assert sum(ax.get_visible() for ax in fig.axes) < len(fig.axes)


def test_figures_draw_without_warnings(figure_inputs):
    """A matplotlib warning here means a layout or data problem, so fail on it."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        build_all(*figure_inputs)
