"""Files, figures and text for the final field (:mod:`rficlib.uncertainty`)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from rficlib.field_uq import DISPLACEMENT, STRAIN
from rficlib.field_uq_report import MISSING
from rficlib.prep.data import jsonable
from rficlib.prep.report import INK, SURFACE, _colorbar, _f, _map_axes, _table, colormaps
from rficlib.uncertainty import FORMAT, FORMAT_VERSION, FinalField


def final_markdown(final: FinalField) -> str:
    """Text: which model was chosen and why, its displacement and strain, and the limits."""
    meta, m = final.metadata, final.metrics()
    ranking, best = meta["ranking"], meta["best_by_rule"]
    lines = [f"**Chosen model: {final.model}**, {final.shape[0]} x {final.shape[1]} px.", ""]
    if meta["forced"]:
        rule = f"The rule would choose {best}." if best else "The predictions were not checked."
        lines += [f"The model was set by the user (`--select`). {rule}", ""]
    if ranking:
        lines += [
            "## Choice",
            "",
            f"Rule: {meta['rule']}.",
            "",
            _table(
                ["model", "mean consistency", "median round trip (px)", "95 % below (px)"],
                [
                    [
                        f"**{r['name']}**" if r["name"] == final.model else r["name"],
                        _f(r["consistency_mean"], 4),
                        r["fb_median_px"],
                        r["fb_p95_px"],
                    ]
                    for r in ranking
                ],
            ),
            "",
        ]
        if len(ranking) > 1:
            others = {
                text: min(ranking, key=lambda r, k=key: r[k])["name"]
                for text, key in (("median", "fb_median_px"), ("95 % value", "fb_p95_px"))
            }
            differ = [f"the {k} would choose {v}" for k, v in others.items() if v != best]
            gap = ranking[0]["consistency_mean"] - ranking[1]["consistency_mean"]
            lines += [
                f"- Lead over {ranking[1]['name']}: {gap:.4f}.",
                "- The choice depends on the criterion: " + " and ".join(differ) + "."
                if differ
                else f"- The median and the 95 % value also choose {best}.",
                "",
            ]
    uncertainty = meta["uncertainty"]
    header = ["", "median value"]
    if uncertainty:
        header += ["uncertainty, median", "uncertainty, 95 % of the area below"]
    rows = []
    for names, unit, suffix, factor in (
        (DISPLACEMENT, "px", "_px", 1),
        (STRAIN, "% strain", "", 100),
    ):
        for name in names:
            values = [m[name][f"median{suffix}"]]
            if uncertainty:
                values += [m[name][f"uncertainty_{k}{suffix}"] for k in ("median", "p95")]
            rows.append([f"{name} ({unit})", *(None if x is None else factor * x for x in values)])
    lines += ["## Displacement and strain", "", _table(header, rows), ""]
    if uncertainty:
        raw, prep, ai = uncertainty["counts_raw_prep_ai"]
        lines += [
            f"- Uncertainty: RMS distance of {raw * prep * ai} fields from the chosen one: {raw} "
            f"noise draw(s) x {prep} preprocessing x {ai} models (`{uncertainty['source']}/`).",
        ]
        if raw == 1:
            lines += ["- Image noise is not contained; it needs `--draws`."]
    else:
        lines += ["- No uncertainty: it needs at least two models and the stage `field_uq`."]
    lines += [
        f"- Strain: plane fit in a window of {meta['strain_window_px']} px. exy is half of the "
        "engineering shear.",
        "",
        "## Limits",
        "",
        *[f"- {n}" for n in meta["notes"]],
        "",
    ]
    return "\n".join(lines)


def plot_final(final: FinalField, kind: str, max_side_px: int = 1000):
    """Values (top) and uncertainty (below) of ``"displacement"`` or ``"strain"``.

    The figure of the displacement also shows the confidence.
    """
    from matplotlib.figure import Figure

    seq, div = colormaps()
    if kind == "displacement":
        names, unit, factor = DISPLACEMENT, "px", 1.0
        values, spread = np.stack([final.u_px, final.v_px]), final.displacement_uncertainty_px
    else:
        names, unit, factor = STRAIN, "% strain", 100.0
        values, spread = final.strain, final.strain_uncertainty
    values = factor * np.where(final.valid, values, np.nan)
    n_rows = 1 if spread is None else 2
    rows, cols = final.shape
    step = max(1, math.ceil(max(rows, cols) / max_side_px))
    fig = Figure(
        figsize=(12.0, n_rows * (4.0 * 0.8 * rows / cols + 0.4) + 0.6),
        layout="constrained",
        facecolor=SURFACE,
    )
    axes = fig.subplots(n_rows, 3, squeeze=False)

    def show(ax, data, title, cmap, lo, hi, label):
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
        _colorbar(fig, im, ax, label)

    def limit(data):
        finite = np.isfinite(data)
        return max(float(np.percentile(np.abs(data[finite]), 98)), 1e-6) if finite.any() else 1.0

    for i, name in enumerate(names):
        data, title = values[i], name
        if kind == "displacement" and np.isfinite(data).any():
            center = float(np.nanmedian(data))
            data, title = data - center, f"{name}: deviation from {center:+.2f} px"
        hi = limit(data)
        show(axes[0, i], data, title, div, -hi, hi, unit)
    if kind == "displacement":
        show(axes[0, 2], final.confidence, "confidence (consistency)", seq, 0.0, 1.0, "")
    if spread is not None:
        spread = factor * np.where(final.valid, spread, np.nan)
        hi = limit(spread)  # one range for all components
        for i, name in enumerate(names):
            show(axes[1, i], spread[i], f"{name}: uncertainty", seq, 0.0, hi, unit)
        if kind == "displacement":
            axes[1, 2].set_visible(False)
    window = f", window {final.metadata['strain_window_px']} px" if kind == "strain" else ""
    fig.suptitle(
        f"Final {kind}: {final.model}{window}. Gray: no value. Scales end at the 98th percentile",
        fontsize=10,
        color=INK,
        x=0.01,
        ha="left",
    )
    return fig


def save_final(
    final: FinalField, directory: str | Path, figures: bool = True, dpi: int = 150
) -> Path:
    """Write the final field to a directory (created if needed); existing files are replaced.

    ``report.md``, ``final.json``, ``final.npz`` (:meth:`FinalField.load`), ``displacement.png``
    and ``strain.png``. The caller checks that the directory is suitable.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    final.save(directory / "final.npz")
    record = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "model": final.model,
        "shape": list(final.shape),
        "metrics": final.metrics(),
        **final.metadata,
    }
    text = json.dumps(jsonable(record), indent=1, allow_nan=False)
    (directory / "final.json").write_text(text, encoding="utf-8")
    report = "# Final displacement and strain\n\n" + final_markdown(final)
    if figures:
        for name in ("displacement", "strain"):
            plot_final(final, name).savefig(directory / f"{name}.png", dpi=dpi, facecolor=SURFACE)
            report += f"\n![{name}]({name}.png)\n"
    (directory / "report.md").write_text(report, encoding="utf-8")
    return directory
