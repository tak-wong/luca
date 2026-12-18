"""Files, figures and text for the reliability of the AI predictions (:mod:`rficlib.ai_uq`)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from rficlib.ai_uq import AIUQ
from rficlib.prep.data import jsonable
from rficlib.prep.report import INK, SERIES, SURFACE, _colorbar, _f, _map_axes, _table, colormaps

MISSING = "#c4c4c4"
"""Colour of pixels without a value; must differ from the light end of the colour scale."""


def ai_uq_markdown(uq: AIUQ) -> str:
    """Text of the analysis: consistency, disagreement and their limits."""
    m, tau = uq.metrics, uq.settings.tau_px
    dx, dy = uq.offset_xy_px
    several = "spread_px" in uq.maps
    lines = [
        f"How reliable are the AI predictions? Prediction: {uq.prediction}, "
        f"{uq.shape[0]} x {uq.shape[1]} px. The models ran in both directions on the same "
        "preprocessed images. All values are in px of these images, without the registration "
        f"offset ({dx:+d}, {dy:+d}) px (x, y).",
        "",
        "## Consistency",
        "",
        _table(
            ["", "value"],
            [
                ["median round-trip error (px)", m["fb_median_px"]],
                ["95 % of the pixels are below (px)", m["fb_p95_px"]],
                [f"**flagged for review, error above {tau:g} px (%)**", m["review_pct_valid"]],
                ["usable area with a valid round trip (%)", m["valid_pct_roi"]],
            ],
        ),
        "",
        "- Round-trip error: follow the forward prediction, then the backward prediction from "
        "there, and measure the distance to the start.",
        f"- Confidence: 1 for no error, 0.5 at {tau:g} px. It is a consistency score, **not a "
        "probability and not an accuracy**.",
        "",
    ]
    if uq.members:
        lines += [
            _table(
                ["model", "median error (px)", "95 % below (px)", f"above {tau:g} px (%)"],
                [
                    [k["name"], k["fb_median_px"], k["fb_p95_px"], k["review_pct_valid"]]
                    for k in uq.members
                ],
            ),
            "",
        ]
    if several:
        lines += [
            "## Disagreement between the models",
            "",
            f"RMS distance of the {m['n_models']} forward predictions from their mean: median "
            f"{_f(m['spread_median_px'])} px, 95 % of the pixels below "
            f"{_f(m['spread_p95_px'])} px.",
            "",
            "- The review flag uses only the round-trip error, not this spread. Look at both maps: "
            "a model can be consistent with itself and still disagree with the others.",
            "",
        ]
    lines += ["## Limits", "", *[f"- {n}" for n in uq.notes], ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------


def _grid(uq: AIUQ, n: int, title: str, max_cols: int):
    from matplotlib.figure import Figure

    cols = min(n, max_cols)
    rows = math.ceil(n / cols)
    width = 12.0 if cols > 1 else 5.0
    height = rows * (width / cols * 0.8 * uq.shape[0] / uq.shape[1] + 0.4) + 0.6
    fig = Figure(figsize=(width, height), layout="constrained", facecolor=SURFACE)
    axes = fig.subplots(rows, cols, squeeze=False).ravel()
    for ax in axes[n:]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    return fig, axes[:n]


def _show(ax, data: np.ndarray, title: str, cmap, vmax: float, max_side_px: int = 1000):
    step = max(1, math.ceil(max(data.shape) / max_side_px))
    rows, cols = data.shape
    im = ax.imshow(
        data[::step, ::step],
        cmap=cmap.with_extremes(bad=MISSING),
        vmin=0,
        vmax=vmax,
        extent=(-0.5, cols - 0.5, rows - 0.5, -0.5),
        interpolation="nearest",
    )
    ax.set_title(title, fontsize=9, loc="left")
    _map_axes(ax)
    return im


def plot_maps(uq: AIUQ):
    """Round-trip error, confidence, review flag and, with several models, their spread."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    tau = uq.settings.tau_px
    seq, _ = colormaps()
    several = "spread_px" in uq.maps
    fig, axes = _grid(
        uq,
        4 if several else 3,
        f"Reliability of the AI prediction ({uq.prediction}). Gray: no value. Pixel scales end at "
        f"{2 * tau:g} px. Consistency, not accuracy",
        max_cols=2 if several else 3,
    )
    _colorbar(
        fig,
        _show(axes[0], uq.maps["fb_px"], "Round-trip error", seq, 2 * tau),
        axes[0],
        "px",
    )
    _colorbar(
        fig,
        _show(axes[1], uq.maps["confidence"], "Confidence (consistency)", seq, 1.0),
        axes[1],
        "",
    )
    review = np.where(uq.maps["valid"], uq.maps["review"], np.nan)
    colors = ("#efefef", SERIES[1])
    _show(axes[2], review, "Flagged for review", ListedColormap(colors), 1.0)
    axes[2].legend(
        handles=[
            Patch(facecolor=c, edgecolor=MISSING, label=label)
            for c, label in zip(colors, (f"up to {tau:g} px", f"above {tau:g} px"), strict=True)
        ],
        loc="upper left",
        bbox_to_anchor=(0, -0.01),
        ncols=2,
        fontsize=7,
        frameon=False,
        labelcolor=INK,
    )
    if several:
        im = _show(axes[3], uq.maps["spread_px"], "Disagreement between models", seq, 2 * tau)
        _colorbar(fig, im, axes[3], "px")
    return fig


def plot_members(uq: AIUQ):
    """Round-trip error of every single model with one common range."""
    tau = uq.settings.tau_px
    fig, axes = _grid(
        uq,
        len(uq.members),
        f"Round-trip error of every model. Gray: no value. The scale ends at {2 * tau:g} px",
        max_cols=3,
    )
    for ax, m, data in zip(axes, uq.members, uq.maps["member_fb_px"], strict=True):
        im = _show(ax, data, f"{m['name']}: median {_f(m['fb_median_px'], 2)} px",
                   colormaps()[0], 2 * tau)  # fmt: skip
    _colorbar(fig, im, axes.tolist(), "px")
    return fig


# --------------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------------


def save_ai_uq(uq: AIUQ, directory: str | Path, figures: bool = True, dpi: int = 150) -> Path:
    """Write the analysis to a directory (created if needed).

    ``ai_uq.json``, ``report.md``, ``maps.npz`` (all maps in full resolution), ``maps.png`` and,
    with several models, ``members.png``. The caller checks that the directory is suitable.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    text = json.dumps(jsonable(uq.to_dict()), indent=1, allow_nan=False)
    (directory / "ai_uq.json").write_text(text, encoding="utf-8")
    np.savez_compressed(directory / "maps.npz", **uq.maps)
    report = "# AI predictions: uncertainty and consistency\n\n" + ai_uq_markdown(uq)
    if figures:
        plots = {"maps": plot_maps}
        if "member_fb_px" in uq.maps:
            plots["members"] = plot_members
        for name, plot in plots.items():
            plot(uq).savefig(directory / f"{name}.png", dpi=dpi, facecolor=SURFACE)
            report += f"\n![{name}]({name}.png)\n"
    (directory / "report.md").write_text(report, encoding="utf-8")
    return directory
