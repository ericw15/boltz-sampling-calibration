"""Figures.

Eight targets in a 2 x 4 grid, one panel per target. Identity comes from the
panel title, so color is free to carry the series distinction instead. The
three series colors are checked for color-vision separation.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from .config import REFERENCE_STEP_COUNT, caption
from .metrics import correlation

ACCURACY_COLOR = "#0072B2"
CONFIDENCE_COLOR = "#D55E00"
SPREAD_COLOR = "#009E73"
EXPERIMENT_COLOR = "#9AA3AB"
GUIDE_COLOR = "#6B7280"
GRID_COLOR = "#D8DCE0"
INK = "#2B2F33"

FIGURE_DPI = 200
PANEL_WIDTH = 2.7
PANEL_HEIGHT = 2.3


# --------------------------------------------------------------------------
# shared furniture
# --------------------------------------------------------------------------

def style_axes(ax):
    """Light grid, no top or right spine."""
    ax.set_axisbelow(True)
    ax.grid(True, color=GRID_COLOR, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#B4BAC0")
    ax.tick_params(colors=GUIDE_COLOR, labelsize=7.5)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def panel_grid(n_panels, title, note=None, rows=2, projection=None):
    """A rows x ceil(n/rows) grid with unused panels hidden."""
    note = caption() if note is None else note
    cols = int(np.ceil(n_panels / rows))
    fig, axes = plt.subplots(
        rows, cols,
        figsize=(cols * PANEL_WIDTH, rows * PANEL_HEIGHT + 0.6),
        dpi=FIGURE_DPI,
        subplot_kw=None if projection is None else {"projection": projection},
    )
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n_panels:]:
        ax.set_visible(False)

    fig.suptitle(title, fontsize=12, color=INK, x=0.012, ha="left", y=0.985)
    if note:
        fig.text(0.012, 0.005, note, fontsize=7.5, color=GUIDE_COLOR)
    return fig, axes[:n_panels]


def label_step_axis(ax, step_counts):
    ax.set_xscale("log")
    ax.set_xticks(step_counts)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.tick_params(axis="x", labelsize=6.5)


def label_edges(axes, xlabel, ylabel, cols=4):
    for ax in axes[-cols:]:
        ax.set_xlabel(xlabel, fontsize=8)
    for ax in axes[::cols]:
        ax.set_ylabel(ylabel, fontsize=8)


# --------------------------------------------------------------------------
# one summary column at a time
# --------------------------------------------------------------------------

def figure_metric(summaries, key, ylabel, title, color=ACCURACY_COLOR,
                  spread_key=None, ylim=None):
    names = list(summaries)
    fig, axes = panel_grid(len(names), title)

    if ylim is None:
        values = [row[key] for rows in summaries.values() for row in rows]
        pad = 0.08 * (max(values) - min(values)) or 0.05
        ylim = (min(values) - pad, max(values) + pad)

    for ax, name in zip(axes, names, strict=True):
        rows = summaries[name]
        step_counts = [row["steps"] for row in rows]
        values = np.array([row[key] for row in rows])

        if spread_key is not None:
            spread = np.array([row[spread_key] for row in rows])
            ax.fill_between(step_counts, values - spread, values + spread,
                            color=color, alpha=0.15, linewidth=0)

        ax.plot(step_counts, values, color=color, linewidth=1.8, marker="o",
                markersize=3.5, markeredgecolor="white", markeredgewidth=0.7)
        ax.set_title(name, fontsize=9.5, color=INK, loc="left", pad=4)
        ax.set_ylim(*ylim)
        label_step_axis(ax, step_counts)
        style_axes(ax)

    label_edges(axes, "sampling steps", ylabel)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    return fig


# --------------------------------------------------------------------------
# accuracy against stated confidence
# --------------------------------------------------------------------------

def figure_accuracy_and_confidence(summaries):
    """Both quantities are on the lDDT scale, so the vertical gap is the bias."""
    names = list(summaries)
    fig, axes = panel_grid(
        len(names), "Accuracy and stated confidence against diffusion sampling steps"
    )

    for ax, name in zip(axes, names, strict=True):
        rows = summaries[name]
        step_counts = [row["steps"] for row in rows]
        accuracy = np.array([row["lddt"] for row in rows])
        accuracy_sd = np.array([row["lddt_sd"] for row in rows])
        confidence = np.array([row["plddt"] for row in rows])

        ax.fill_between(step_counts, accuracy - accuracy_sd, accuracy + accuracy_sd,
                        color=ACCURACY_COLOR, alpha=0.15, linewidth=0)
        ax.plot(step_counts, accuracy, color=ACCURACY_COLOR, linewidth=1.8,
                marker="o", markersize=3.5, markeredgecolor="white",
                markeredgewidth=0.7, label="lDDT (actual)")
        ax.plot(step_counts, confidence, color=CONFIDENCE_COLOR, linewidth=1.8,
                linestyle="--", marker="s", markersize=3.5,
                markeredgecolor="white", markeredgewidth=0.7,
                label="pLDDT (claimed)")

        ax.set_title(name, fontsize=9.5, color=INK, loc="left", pad=4)
        ax.set_ylim(0, 1)
        label_step_axis(ax, step_counts)
        style_axes(ax)

    label_edges(axes, "sampling steps", "score")
    axes[0].legend(frameon=False, fontsize=7, labelcolor=INK, loc="lower right")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    return fig


def figure_calibration_gap(summaries):
    names = list(summaries)
    fig, axes = panel_grid(len(names), "Calibration gap against diffusion sampling steps")

    all_bias = [row["bias"] for rows in summaries.values() for row in rows]
    limit = max(0.05, 1.15 * max(abs(value) for value in all_bias))

    for ax, name in zip(axes, names, strict=True):
        rows = summaries[name]
        step_counts = [row["steps"] for row in rows]
        bias = [row["bias"] for row in rows]

        ax.axhline(0, color=GUIDE_COLOR, linewidth=1, linestyle="--", zorder=0)
        ax.plot(step_counts, bias, color=CONFIDENCE_COLOR, linewidth=1.8,
                marker="o", markersize=3.5, markeredgecolor="white",
                markeredgewidth=0.7)

        ax.set_title(name, fontsize=9.5, color=INK, loc="left", pad=4)
        ax.set_ylim(-limit, limit)
        label_step_axis(ax, step_counts)
        style_axes(ax)

    label_edges(axes, "sampling steps", "pLDDT \u2212 lDDT")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    return fig


# --------------------------------------------------------------------------
# per-residue calibration
# --------------------------------------------------------------------------

def figure_calibration(paired, steps=REFERENCE_STEP_COUNT):
    """The diagonal is perfect calibration, below it is overconfident."""
    names = list(paired)
    fig, axes = panel_grid(
        len(names), "Per-residue confidence against per-residue accuracy",
        note=f"{steps} sampling steps, residues modeled in every conformer",
    )

    for ax, name in zip(axes, names, strict=True):
        confidence, accuracy = paired[name]
        ax.plot([0, 1], [0, 1], color=GUIDE_COLOR, linewidth=1,
                linestyle="--", zorder=0)
        ax.scatter(confidence.ravel(), accuracy.ravel(), s=6,
                   color=ACCURACY_COLOR, alpha=0.35, linewidths=0)

        r = correlation(confidence.ravel(), accuracy.ravel())
        bias = float(np.nanmean(confidence - accuracy))
        ax.set_title(f"{name}   r = {r:.2f}   bias = {bias:+.2f}",
                     fontsize=8.5, color=INK, loc="left", pad=4)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        style_axes(ax)

    label_edges(axes, "pLDDT", "lDDT")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    return fig


def figure_correlation_heatmap(table):
    values = table.to_numpy(dtype=float)
    rows, cols = values.shape
    fig, ax = plt.subplots(figsize=(0.85 * cols + 2.0, 0.5 * rows + 1.4),
                           dpi=FIGURE_DPI)
    mesh = ax.imshow(values, cmap="Blues", vmin=0, vmax=1, aspect="auto")

    for row in range(rows):
        for col in range(cols):
            value = values[row, col]
            if not np.isnan(value):
                ax.text(col, row, f"{value:.2f}", ha="center", va="center",
                        fontsize=7.5, color="white" if value > 0.6 else INK)

    ax.set_xticks(range(cols), [str(c) for c in table.columns], fontsize=7.5)
    ax.set_yticks(range(rows), [str(i) for i in table.index], fontsize=7.5)
    ax.tick_params(length=0, colors=GUIDE_COLOR)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("sampling steps", fontsize=8, color=INK)
    ax.set_title("pLDDT against lDDT, Pearson r per target and step count",
                 fontsize=11, color=INK, loc="left", pad=10)

    bar = fig.colorbar(mesh, ax=ax, shrink=0.8, pad=0.02)
    bar.set_label("r", fontsize=8)
    bar.ax.tick_params(labelsize=7)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# self-consistency
# --------------------------------------------------------------------------

def figure_self_consistency(spreads, steps=REFERENCE_STEP_COUNT, n_samples=None):
    """Needs no experimental structure. What it measures is reproducibility."""
    names = list(spreads)
    note = f"{steps} sampling steps"
    if n_samples is not None:
        note += f", {n_samples} samples"
    fig, axes = panel_grid(
        len(names), "Stated confidence against disagreement between samples", note=note
    )

    all_spread = np.concatenate([values for _, values in spreads.values()])
    low, high = np.nanmin(all_spread), np.nanmax(all_spread)
    ticks = [t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10) if low / 1.5 <= t <= high * 1.5]

    for ax, name in zip(axes, names, strict=True):
        confidence, spread = spreads[name]
        ax.scatter(confidence, spread, s=9, color=SPREAD_COLOR,
                   alpha=0.5, linewidths=0)
        ax.set_yscale("log")
        ax.set_xlim(0, 1)
        ax.set_ylim(low / 1.4, high * 1.4)
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set_title(name, fontsize=9.5, color=INK, loc="left", pad=4)
        style_axes(ax)

    label_edges(axes, "mean pLDDT", "spread (\u00c5)")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    return fig


# --------------------------------------------------------------------------
# superposed backbones
# --------------------------------------------------------------------------

def frame_cube(ax, points, zoom=1.45):
    """Equal aspect, axes hidden, framed around the points."""
    center = points.mean(axis=0)
    radius = np.abs(points - center).max() * 1.05
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    try:
        ax.set_box_aspect([1, 1, 1], zoom=zoom)
    except TypeError:
        ax.set_box_aspect([1, 1, 1])
    ax.set_axis_off()


def draw_scored_trace(ax, coords, score, linewidth=2.6):
    """Backbone trace colored by a per-residue score in [0, 1]."""
    segments = np.stack([coords[:-1], coords[1:]], axis=1)
    segment_score = 0.5 * (score[:-1] + score[1:])
    collection = Line3DCollection(
        segments, cmap="viridis", norm=plt.Normalize(0.0, 1.0),
        linewidths=linewidth, capstyle="round",
    )
    collection.set_array(segment_score)
    ax.add_collection3d(collection)
    return collection


def figure_overlays(overlays, view=(18, -60), steps=REFERENCE_STEP_COUNT):
    names = list(overlays)
    fig, axes = panel_grid(
        len(names),
        "Predicted backbone (colored by lDDT) on experiment (gray)",
        note=f"sample 0 at {steps} sampling steps",
        projection="3d",
    )

    collection = None
    for ax, name in zip(axes, names, strict=True):
        predicted, experimental, score, mean_score = overlays[name]
        ax.plot(*experimental.T, color=EXPERIMENT_COLOR, lw=1.6,
                solid_capstyle="round")
        collection = draw_scored_trace(ax, predicted, score)
        ax.view_init(*view)
        frame_cube(ax, np.vstack([predicted, experimental]))
        ax.set_title(f"{name}   lDDT {mean_score:.2f}", fontsize=9,
                     color=INK, loc="left", pad=-2)

    bar = fig.colorbar(collection, ax=list(axes), shrink=0.45, pad=0.01, aspect=30)
    bar.set_label("lDDT", fontsize=8)
    bar.ax.tick_params(labelsize=7)
    return fig


# --------------------------------------------------------------------------
# the whole set
# --------------------------------------------------------------------------

def build_all(summaries, paired, spreads, overlays, correlations, n_samples=None):
    """Every figure in the report, keyed by the slug it is saved under."""
    return {
        "accuracy_and_confidence": figure_accuracy_and_confidence(summaries),
        "lddt_to_experiment": figure_metric(
            summaries, "lddt", "lDDT", "lDDT to experiment", spread_key="lddt_sd"),
        "ca_rmsd_to_experiment": figure_metric(
            summaries, "ca_rmsd", "CA-RMSD (A)", "CA-RMSD to experiment",
            color=CONFIDENCE_COLOR, spread_key="ca_rmsd_sd"),
        "ca_rmsd_between_samples": figure_metric(
            summaries, "sample_rmsd", "CA-RMSD (A)", "CA-RMSD between samples",
            color=SPREAD_COLOR),
        "calibration_gap": figure_calibration_gap(summaries),
        "calibration_per_residue": figure_calibration(paired),
        "correlation_heatmap": figure_correlation_heatmap(correlations),
        "self_consistency": figure_self_consistency(spreads, n_samples=n_samples),
        "backbone_overlays": figure_overlays(overlays),
    }


def save_all(figures, figure_dir):
    """Write every figure as a PNG with a slugged filename."""
    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for slug, fig in figures.items():
        path = figure_dir / f"{slug}.png"
        fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
        plt.close(fig)
        written.append(path)
    return written
