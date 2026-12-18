"""Files, figures and text for the displacement and strain uncertainty (:mod:`rficlib.field_uq`)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from rficlib.field_uq import DISPLACEMENT, LEVELS, STRAIN, FieldUQ
from rficlib.prep.data import jsonable
from rficlib.prep.report import INK, SURFACE, _colorbar, _f, _map_axes, _table, colormaps

MISSING = "#c4c4c4"
"""Colour of pixels without a value."""
LEVEL_NAMES = {"raw": "image noise", "preprocessing": "preprocessing", "ai": "models"}


def _percent(x: float | None) -> float | None:
    return None if x is None else 100 * x


def field_uq_markdown(uq: FieldUQ) -> str:
    """Text of the analysis: uncertainty of displacement and strain, its sources and limits."""
    m, win = uq.metrics, uq.settings.strain_window_px
    n_raw, n_prep, n_ai = uq.counts
    total = n_raw * n_prep * n_ai
    draws = n_raw > 1
    lines = [
        "How does uncertainty propagate into the measurements? Spread of "
        f"{total} complete displacement fields on {uq.shape[0]} x {uq.shape[1]} px: "
        f"{n_raw} noise draw(s) x {n_prep} preprocessing x {n_ai} model(s)"
        + (f" ({', '.join(uq.members)})" if uq.members else "")
        + ".",
        "",
    ]
    if uq.not_explored:
        names = ", ".join(LEVEL_NAMES[k] for k in uq.not_explored)
        lines += [f"**Not varied: {names}.** Its contribution is unknown, not zero.", ""]

    lines += ["## Uncertainty (standard deviation)", ""]
    header = ["", "median", "95 % of the area below"]
    if draws:
        header.append("median from image noise alone")
    rows = []
    for names, unit, suffix, scale in (
        (DISPLACEMENT, "px", "_px", lambda x: x),
        (STRAIN, "% strain", "", _percent),
    ):
        for name in names:
            e = m[name]
            row = [
                f"{name} ({unit})",
                scale(e[f"std_median{suffix}"]),
                scale(e[f"std_p95{suffix}"]),
            ]
            if draws:
                row.append(scale(e[f"std_noise_median{suffix}"]))
            rows.append(row)
    lines += [
        _table(header, rows),
        "",
        f"- Strain: plane fit in a window of {win} x {win} px, applied to every field separately. "
        "0.1 % strain = 1000 microstrain. exy is half of the engineering shear.",
        f"- Valid area: displacement {_f(m['displacement_valid_pct_roi'], 1)} %, strain "
        f"{_f(m['strain_valid_pct_roi'], 1)} % of the usable area. A strain value needs a complete "
        "window.",
        "",
    ]
    if draws:
        rows = []
        for name in (*DISPLACEMENT, *STRAIN):
            share = m[name]["variance_share_pct"]
            rows.append(
                [name] + ["not varied" if k in uq.not_explored else _f(share[k], 1) for k in LEVELS]
            )
        lines += [
            "## Where it comes from",
            "",
            "Share of the mean variance in the valid area (%):",
            "",
            _table(["", *(LEVEL_NAMES[k] for k in LEVELS)], rows),
            "",
            "- Image noise: common reaction of all models to the noise. Models: everything else, "
            "also the part of the noise to which each model reacts differently.",
            "- The mean is dominated by places with large variance, for example cracks.",
            "",
        ]
        single = m.get("members_noise_median_px")
        if single:
            lines += [
                "Reaction of every model to the image noise (median standard deviation, px):",
                "",
                _table(["model", "u", "v"], [[k, *(v or (None, None))] for k, v in single.items()]),
                "",
            ]
    shift = uq.info.get("shift_of_the_mean_px")
    if shift:
        lines += [
            "Check: the mean of all draws differs from the mean without added noise by "
            f"{_f(shift['u'])} px (u) and {_f(shift['v'])} px (v), median. Much smaller than the "
            "standard deviation means that the added noise does not move the result to one side.",
            "",
        ]
    noise = uq.info.get("noise")
    if noise:
        drawn = uq.info["immerkaer_of_drawn_images_gl"]
        lines += [
            "Noise drawn on the raw images (GL):",
            "",
            _table(
                [
                    "",
                    "measured (Immerkaer)",
                    "added",
                    "measured after adding",
                    "correlation x, y (px)",
                ],
                [
                    [
                        name,
                        noise[k]["measured_immerkaer_gl"],
                        noise[k]["drawn_sigma_gl"],
                        drawn[k],
                        ", ".join(_f(c, 2) for c in noise[k]["corr_xy_px"]),
                    ]
                    for k, name in (("ref", "reference"), ("cur", "current"))
                ],
            ),
            "",
        ]
    lines += ["## Limits", "", *[f"- {n}" for n in uq.notes], ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------------------------


def plot_quantity(uq: FieldUQ, kind: str, max_side_px: int = 1000):
    """Mean (top) and standard deviation (below) of ``"displacement"`` or ``"strain"``.

    With several noise draws, a third row shows the part from image noise alone. All standard
    deviations share one colour range.
    """
    from matplotlib.figure import Figure

    names = DISPLACEMENT if kind == "displacement" else STRAIN
    factor, unit = (1.0, "px") if kind == "displacement" else (100.0, "% strain")
    seq, div = colormaps()
    stats = ["mean", "std", *(["std_noise"] if f"{kind}_std_noise" in uq.maps else [])]
    titles = {"mean": "mean", "std": "standard deviation", "std_noise": "from image noise alone"}
    rows, cols = uq.shape
    step = max(1, math.ceil(max(rows, cols) / max_side_px))
    valid = uq.maps[f"{kind}_valid"]
    width = 12.0 if len(names) == 3 else 9.0
    fig = Figure(
        figsize=(width, len(stats) * (width / len(names) * 0.8 * rows / cols + 0.4) + 0.6),
        layout="constrained",
        facecolor=SURFACE,
    )
    axes = fig.subplots(len(stats), len(names), squeeze=False)
    spread = factor * uq.maps[f"{kind}_std"]
    top = float(np.nanpercentile(spread, 98)) if valid.any() else 1.0
    for row, stat in zip(axes, stats, strict=True):
        for i, (ax, name) in enumerate(zip(row, names, strict=True)):
            data = factor * uq.maps[f"{kind}_{stat}"][i]
            title, cmap, lo, hi = f"{name}: {titles[stat]}", seq, 0.0, max(top, 1e-6)
            if stat == "mean":
                center = float(np.median(data[valid])) if valid.any() else 0.0
                center = center if kind == "displacement" else 0.0
                data = data - center
                hi = float(np.nanpercentile(np.abs(data), 98)) if valid.any() else 1.0
                lo, hi, cmap = -max(hi, 1e-6), max(hi, 1e-6), div
                if kind == "displacement":
                    title = f"{name}: mean, deviation from {center:+.2f} px"
            im = ax.imshow(
                data[::step, ::step],
                cmap=cmap.with_extremes(bad=MISSING),
                vmin=lo,
                vmax=hi,
                extent=(-0.5, cols - 0.5, rows - 0.5, -0.5),
                interpolation="nearest",
            )
            ax.set_title(title, fontsize=9, loc="left")
            _map_axes(ax)
            _colorbar(fig, im, ax, unit)
    window = f", window {uq.settings.strain_window_px} px" if kind == "strain" else ""
    fig.suptitle(
        f"{kind.capitalize()} and its uncertainty ({math.prod(uq.counts)} fields{window}). "
        "Gray: no value. Scales end at the 98th percentile",
        fontsize=10,
        color=INK,
        x=0.01,
        ha="left",
    )
    return fig


# --------------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------------


def save_field_uq(uq: FieldUQ, directory: str | Path, figures: bool = True, dpi: int = 150) -> Path:
    """Write the analysis to a directory (created if needed).

    ``field_uq.json``, ``report.md``, ``maps.npz`` (all maps in full resolution),
    ``displacement.png`` and ``strain.png``. The caller checks that the directory is suitable.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    text = json.dumps(jsonable(uq.to_dict()), indent=1, allow_nan=False)
    (directory / "field_uq.json").write_text(text, encoding="utf-8")
    np.savez_compressed(directory / "maps.npz", **uq.maps)
    report = "# Displacement and strain uncertainty\n\n" + field_uq_markdown(uq)
    if figures:
        for name in ("displacement", "strain"):
            plot_quantity(uq, name).savefig(directory / f"{name}.png", dpi=dpi, facecolor=SURFACE)
            report += f"\n![{name}]({name}.png)\n"
    (directory / "report.md").write_text(report, encoding="utf-8")
    return directory
