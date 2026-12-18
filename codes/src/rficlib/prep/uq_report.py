"""Files, figures and text for the preprocessing uncertainty (:mod:`rficlib.prep.uq`)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from rficlib.prep.data import jsonable
from rficlib.prep.report import AXIS, INK, INK2, SURFACE, _f, _table, colormaps
from rficlib.prep.uq import PreprocessingUQ, Record

LABELS = {
    "ref_mean_gl": "reference mean (GL)",
    "cur_mean_gl": "current mean (GL)",
    "ref_contrast_gl": "reference contrast (GL)",
    "cur_contrast_gl": "current contrast (GL)",
    "ref_neighbour_rms_gl": "reference neighbour RMS (GL)",
    "cur_neighbour_rms_gl": "current neighbour RMS (GL)",
    "abs_mean_gap_gl": "absolute mean gap (GL)",
    "pair_zncc": "pair ZNCC",
}
RATIOS = {"disp_ratio": "displacement ratio", "strain_ratio": "strain ratio", "objective": "J"}


def _interval(lo: float | None, hi: float | None) -> str:
    return "n/a" if lo is None or hi is None else f"[{_f(lo)}, {_f(hi)}]"


def uq_markdown(uq: PreprocessingUQ) -> str:
    """Text of the analysis: held-out ratios, mean image changes and their limits."""
    s, v = uq.settings, uq.validation
    decision = {True: "accepted", False: "not accepted", None: "decision unknown"}[uq.accepted]
    lines = [
        f"Held-out ratios of the candidate `{v['candidate']}` ({decision}) against the baseline "
        f"`{v['baseline']}`, synthetic ground truth. Below 1 is better. The intervals resample "
        f"the {v['n_cases']} cases ({s.draws} draws, seed {s.seed}); with so few cases they are "
        "rough.",
        "",
    ]
    if v["bootstrap"]:
        rows = [
            [RATIOS[k], b["estimate"], _interval(*b["ci95"])] for k, b in v["bootstrap"].items()
        ]
        lines += [_table(["", "estimate", "95 % interval"], rows), ""]
    else:
        lines += [f"No intervals: {v['note']}.", ""]

    if uq.unavailable:
        return "\n".join([*lines, f"Image changes were not analysed: {uq.unavailable}.", ""])

    c, sup = uq.local, uq.support
    original = "artefact-corrected" if uq.artefacts_removed else "raw"
    lines += [
        f"Image changes by `{uq.pipeline}`, measured on identical pixels "
        f"({100 * sup['fraction']:.1f} % of the image). Original = {original} image; the current "
        f"image is read at the recorded offset {tuple(uq.shift_xy_px)} px (x, y). Mean over tiles "
        f"of {s.tile_px} px; the intervals resample blocks of {s.group * s.tile_px} px.",
        "",
        _table(
            ["tile metric", "original", "processed", "change", "95 % interval of the change"],
            [
                [
                    LABELS[m["metric"]],
                    m["original"],
                    m["final"],
                    m["change"],
                    _interval(m["ci95_low"], m["ci95_high"]),
                ]
                for m in uq.metrics
            ],
        ),
        "",
        f"Single tiles: the brightness gap between the two images became smaller in "
        f"{c['gap_decreased']} of {c['n_tiles']} tiles. Its 95 % interval lies below zero in "
        f"{c['gap_below_zero']} and above zero in {c['gap_above_zero']} of "
        f"{c['n_gap_intervals']} tiles with an interval. For ZNCC it lies above zero in "
        f"{c['zncc_above_zero']} and below zero in {c['zncc_below_zero']} of "
        f"{c['n_zncc_intervals']}.",
        "",
        "How to read this:",
        "",
        "- Contrast is the standard deviation within a tile. Neighbour RMS is the difference "
        "between adjacent pixels; it mixes fine pattern and noise.",
        "- Pair ZNCC uses one global offset, so deformation and cracks lower it. A lower value "
        "does not mean worse displacements.",
        "- The intervals describe sampling within this one image pair. They are not the "
        "uncertainty of a displacement and not a confidence map for DIC.",
        "- Neighbouring blocks are correlated, so the intervals can be too narrow. If they widen "
        "with the block size in `block_sensitivity.csv`, take them as a lower bound.",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------
# Maps
# --------------------------------------------------------------------------------------------


def tile_maps(uq: PreprocessingUQ) -> dict[str, np.ndarray]:
    """Every tile measurement as an array (tile rows, tile columns); NaN where missing."""
    tile = uq.settings.tile_px
    dims = tuple((n + tile - 1) // tile for n in uq.shape)
    maps = {
        k: np.array([r.get(k, np.nan) for r in uq.tiles], dtype=float).reshape(dims)
        for k in sorted({k for r in uq.tiles for k in r})
    }
    maps["support_fraction"] = maps["n_valid"] / maps["area_px"]
    return maps


def _plot_maps(uq: PreprocessingUQ, title: str, panels: list[tuple[str, str, str, str]]):
    """Six tile maps. A panel is (key, title, unit, scale).

    Scale ``fraction``: 0 to 1. ``signed``: symmetric around 0. ``size``: from 0. The panels of
    the reference and the current image share one range.
    """
    from matplotlib.figure import Figure

    maps = tile_maps(uq)
    seq, div = colormaps()
    rows, cols = uq.shape
    width = 11.0
    fig = Figure(
        figsize=(width, 2 * (width / 3 * 0.7 * rows / cols + 0.55) + 0.4),
        layout="constrained",
        facecolor=SURFACE,
    )
    axes = fig.subplots(2, 3).ravel()
    tile = uq.settings.tile_px
    ny, nx = maps["n_valid"].shape
    extent = (-0.5, nx * tile - 0.5, ny * tile - 0.5, -0.5)

    def largest(key: str) -> float:
        both = (key.replace("cur_", "ref_"), key.replace("ref_", "cur_"))
        values = np.concatenate([np.abs(maps[k][np.isfinite(maps[k])]) for k in both])
        return float(values.max()) if values.size and values.max() > 0 else 1.0

    for ax, (key, name, unit, scale) in zip(axes, panels, strict=True):
        lim = 1.0 if scale == "fraction" else largest(key)
        im = ax.imshow(
            maps[key],
            cmap=div if scale == "signed" else seq,
            vmin=-lim if scale == "signed" else 0.0,
            vmax=lim,
            extent=extent,
            interpolation="nearest",
        )
        ax.set_xlim(-0.5, cols - 0.5)
        ax.set_ylim(rows - 0.5, -0.5)
        ax.set_title(name, fontsize=9, color=INK, loc="left")
        ax.tick_params(colors=INK2, labelsize=7, width=0.6, length=3)
        ax.locator_params(nbins=4)
        for side in ax.spines.values():
            side.set_color(AXIS)
            side.set_linewidth(0.6)
        bar = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02)
        bar.set_label(unit, fontsize=8, color=INK2)
        bar.ax.tick_params(colors=INK2, labelsize=7, width=0.6, length=2)
        bar.outline.set_visible(False)
    for ax in axes[3:]:
        ax.set_xlabel("column (px)", fontsize=8, color=INK2)
    for ax in axes[::3]:
        ax.set_ylabel("row (px)", fontsize=8, color=INK2)
    fig.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    return fig


def plot_changes(uq: PreprocessingUQ):
    """Where the filters changed the images: size of the change, sharpness, ZNCC."""
    return _plot_maps(
        uq,
        f"Image change per {uq.settings.tile_px} px tile, processed minus original. "
        "White: no value.",
        [
            ("ref_rms_change_gl", "Reference: RMS change", "GL", "size"),
            ("cur_rms_change_gl", "Current: RMS change", "GL", "size"),
            ("support_fraction", "Usable pixels", "fraction", "fraction"),
            ("change_ref_neighbour_rms_gl", "Reference: neighbour RMS", "GL", "signed"),
            ("change_cur_neighbour_rms_gl", "Current: neighbour RMS", "GL", "signed"),
            ("change_pair_zncc", "Pair ZNCC", "correlation", "signed"),
        ],
    )


def plot_local(uq: PreprocessingUQ):
    """How consistent the change is within each tile."""
    return _plot_maps(
        uq,
        "Consistency within each tile, from resampling its sub-blocks. Not a confidence in "
        "displacements. White: no value.",
        [
            ("change_abs_mean_gap_gl", "Brightness gap: change", "GL", "signed"),
            ("local_gap_gl_width", "Brightness gap: width of 95 % interval", "GL", "size"),
            ("local_gap_gl_fraction", "Draws with a smaller gap", "fraction", "fraction"),
            ("change_pair_zncc", "Pair ZNCC: change", "correlation", "signed"),
            ("local_zncc_width", "Pair ZNCC: width of 95 % interval", "correlation", "size"),
            ("local_zncc_fraction", "Draws with a higher ZNCC", "fraction", "fraction"),
        ],
    )


# --------------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------------


def _write_csv(path: Path, rows: list[Record]) -> None:
    names = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8", newline="") as file:
        table = csv.DictWriter(file, fieldnames=names)
        table.writeheader()
        table.writerows(jsonable(rows))


def save_uq(
    uq: PreprocessingUQ, directory: str | Path, figures: bool = True, dpi: int = 150
) -> Path:
    """Write the analysis to a directory (created if needed).

    Always: ``uq.json``, ``report.md``, ``validation_cases.csv``. With an image analysis also
    ``metrics.csv`` (mean changes), ``block_sensitivity.csv``, ``tiles.csv``, ``tile_maps.npz``
    and the figures ``spatial_uq.png`` and ``local_uq.png``. The caller checks that the directory
    is a suitable place.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "uq.json").write_text(json.dumps(uq.to_dict(), indent=1), encoding="utf-8")
    text = "# Uncertainty of the preprocessing\n\n" + uq_markdown(uq)
    _write_csv(directory / "validation_cases.csv", uq.cases)
    if not uq.unavailable:
        _write_csv(directory / "metrics.csv", uq.metrics)
        _write_csv(directory / "block_sensitivity.csv", uq.sensitivity)
        _write_csv(directory / "tiles.csv", uq.tiles)
        np.savez_compressed(directory / "tile_maps.npz", **tile_maps(uq))
        if figures:
            for name, plot in (("spatial_uq", plot_changes), ("local_uq", plot_local)):
                plot(uq).savefig(directory / f"{name}.png", dpi=dpi, facecolor=SURFACE)
                text += f"\n![{name}]({name}.png)\n"
    (directory / "report.md").write_text(text, encoding="utf-8")
    return directory
