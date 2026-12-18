"""Files, figures and text for the raw image analysis (:mod:`rficlib.prep.raw_uq`)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from rficlib.prep.raw_uq import ROLES, RawUQ
from rficlib.prep.report import (
    INK,
    INK2,
    SERIES,
    SURFACE,
    _colorbar,
    _f,
    _map_axes,
    _table,
    colormaps,
)

NAMES = {"ref": "Reference", "cur": "Current"}
FLAGS = (
    ("low_texture", "low texture", SERIES[0]),
    ("near_limit", "near gray limit", SERIES[1]),
    ("border", "image border", SERIES[2]),
)


def raw_uq_markdown(raw: RawUQ) -> str:
    """Text of the analysis: quality, observability and their limits."""
    s = raw.settings
    q, o = ({r: raw.images[r][k] for r in ROLES} for k in ("quality", "observability"))
    noise = {r: q[r]["noise_gl"] for r in ROLES}
    change = raw.change_pct

    def row(name: str, values: list, change_pct: float | None = None, digits: int = 1) -> list:
        last = "" if change_pct is None else f"{change_pct:+.1f} %"
        return [name, *(_f(v, digits) for v in values), last]

    header = ["", "reference", "current", "change"]
    share = 100 * s.texture_quantile
    lines = [
        "How reliable are the raw images? Measured on the images as recorded, without data bar, "
        f"before any correction or filter, in blocks of {s.block_px} px "
        f"({raw.shape[0]} x {raw.shape[1]} px, GL = gray levels).",
        "",
        "## Image quality",
        "",
        _table(
            header,
            [
                row("mean (GL)", [q[r]["mean_gl"] for r in ROLES], change["mean"]),
                row(
                    "median block contrast (GL)",
                    [q[r]["median_contrast_gl"] for r in ROLES],
                    change["contrast"],
                ),
                row("noise, Haar proxy (GL)", [noise[r]["haar"]["median"] for r in ROLES]),
                row("noise, PCA proxy (GL)", [noise[r]["pca"]["estimate"] for r in ROLES]),
                row(
                    "residual around a plane (GL)",
                    [noise[r]["plane_residual"]["median"] for r in ROLES],
                ),
                row(
                    "pixels at the lowest gray value (%)",
                    [q[r]["at_minimum_pct"] for r in ROLES],
                    digits=2,
                ),
                row(
                    "pixels at the highest gray value (%)",
                    [q[r]["at_maximum_pct"] for r in ROLES],
                    digits=2,
                ),
                row(
                    "area near the gray limits (%)",
                    [q[r]["near_limit_area_pct"] for r in ROLES],
                ),
            ],
        ),
        "",
        "- The noise values are proxies. Haar includes very fine texture. PCA is too low if the "
        "noise of neighbouring pixels is correlated. The residual around a plane contains the "
        "pattern itself, so on speckle it is far above the noise.",
        "",
        "## Observability",
        "",
        "Can a displacement be seen, and in every direction? `lambda_min` is the gradient energy "
        "along the direction with the least texture.",
        "",
        _table(
            header,
            [
                row(
                    "median gradient RMS (GL/px)",
                    [o[r]["median_gradient_rms_gl_px"] for r in ROLES],
                    change["gradient_rms"],
                ),
                row(
                    "median `lambda_min` (GL²/px²)",
                    [o[r]["median_lambda_min"] for r in ROLES],
                    change["lambda_min"],
                ),
                row(
                    "of this from noise, estimate (GL²/px²)",
                    [o[r]["lambda_min_from_noise"] for r in ROLES],
                ),
                row(
                    "median direction ratio (1 = same in all directions)",
                    [o[r]["median_direction_ratio"] for r in ROLES],
                    digits=2,
                ),
                row(
                    "**low-texture area (%)**",
                    [o[r]["low_texture_area_pct"] for r in ROLES],
                ),
            ],
        ),
        "",
        f"- Low texture = `lambda_min` below {_f(o['ref']['lambda_min_threshold'], 1)}, the "
        f"{share:g} % quantile of the reference. The reference value is therefore about "
        f"{share:g} % by definition; only the current image can be judged against it. More than "
        f"{share:g} % means weaker gradients than in the reference: less texture, more blur, or "
        "only less noise.",
        "- Noise has gradients too. The row 'from noise' estimates its part of `lambda_min` from "
        "the Haar proxy (σ²/2, white noise). If that part is large or differs between the "
        "images, neither `lambda_min` nor the low-texture area measures the pattern alone.",
        "- Blocks at the same place do not show the same material in both images.",
        "",
        "## Limits",
        "",
        *[f"- {n}" for n in raw.notes],
        "- None of these numbers is the uncertainty of a displacement.",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------


def _figure(raw: RawUQ, title: str, panels: list[tuple[str, str, str, float | None]]):
    """One row per image, one column per panel (key, title, unit, upper limit or None).

    Both images share the range of a column; without an upper limit it ends at the 99.5 %
    quantile. The key ``flags`` draws the flags instead of a measurement.
    """
    from matplotlib.colors import ListedColormap
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    seq, _ = colormaps()
    rows, cols = raw.shape
    n, width = len(panels), 12.0
    fig = Figure(
        figsize=(width, 2 * (width / n * 0.78 * rows / cols + 0.3) + 0.9),
        layout="constrained",
        facecolor=SURFACE,
    )
    axes = fig.subplots(2, n, squeeze=False)
    size = raw.settings.block_px
    for k, (key, name, unit, upper) in enumerate(panels):
        if key != "flags":
            both = np.concatenate([raw.maps[r][key].ravel().astype(float) for r in ROLES])
            both = both[np.isfinite(both)]
            limit = upper or (float(np.quantile(both, 0.995)) if both.size else 1.0) or 1.0
        for i, role in enumerate(ROLES):
            ax, m = axes[i, k], raw.maps[role]
            ny, nx = m["n"].shape
            extent = (-0.5, nx * size - 0.5, ny * size - 0.5, -0.5)
            if key == "flags":
                data = np.zeros((ny, nx))
                for v, (flag, _, _) in reversed(list(enumerate(FLAGS, start=1))):
                    data[m[flag]] = v
                colors = ListedColormap(["#efefef", *(c for _, _, c in FLAGS)])
                ax.imshow(
                    data, cmap=colors, vmin=-0.5, vmax=3.5, extent=extent, interpolation="nearest"
                )
            else:
                im = ax.imshow(
                    m[key], cmap=seq, vmin=0, vmax=limit, extent=extent, interpolation="nearest"
                )
            ax.set_xlim(-0.5, cols - 0.5)
            ax.set_ylim(rows - 0.5, -0.5)
            ax.set_title(f"{NAMES[role]}: {name}", fontsize=9, loc="left")
            _map_axes(ax)
        if key == "flags":
            handles = [Patch(color=c, label=label) for _, label, c in FLAGS]
            axes[1, k].legend(
                handles=handles,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.02),
                ncols=3,
                fontsize=7,
                frameon=False,
                labelcolor=INK2,
                handlelength=1.0,
                columnspacing=1.0,
            )
        else:
            _colorbar(fig, im, axes[:, k].tolist(), unit)
    fig.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    return fig


def plot_quality(raw: RawUQ):
    """Brightness, contrast and noise proxies per block."""
    return _figure(
        raw,
        f"Image quality of the raw images, {raw.settings.block_px} px blocks. Both images share "
        "one range; the top 0.5 % of the values share the darkest colour.",
        [
            ("mean", "mean", "GL", None),
            ("contrast", "contrast", "GL", None),
            ("haar_noise", "noise proxy (Haar)", "GL", None),
            ("dark_fraction", "dark pixels", "fraction", None),
        ],
    )


def plot_observability(raw: RawUQ):
    """Texture in the weakest direction, its direction dependence and the flagged blocks."""
    return _figure(
        raw,
        "Observability in the raw images: is there texture in every direction? Not a "
        "displacement uncertainty",
        [
            ("lambda_min", "texture, weakest direction", "lambda_min (GL²/px²)", None),
            ("direction_ratio", "direction ratio", "lambda_min / lambda_max", 1.0),
            ("flags", "flagged blocks", "", None),
        ],
    )


# --------------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------------


def _write_blocks(path: Path, maps: dict[str, np.ndarray]) -> None:
    keys = [k for k in maps if k not in ("x_edges", "y_edges")]
    xe, ye = maps["x_edges"], maps["y_edges"]
    with path.open("w", encoding="utf-8", newline="") as file:
        table = csv.writer(file)
        table.writerow(["x0_px", "y0_px", "x1_px", "y1_px", *keys])
        for i in range(len(ye) - 1):
            for j in range(len(xe) - 1):
                edges = [xe[j], ye[i], xe[j + 1], ye[i + 1]]
                table.writerow(edges + [maps[k][i, j] for k in keys])


def save_raw_uq(raw: RawUQ, directory: str | Path, figures: bool = True, dpi: int = 150) -> Path:
    """Write the analysis to a directory (created if needed).

    ``raw_uq.json``, ``report.md``, per image ``<ref|cur>_blocks.csv`` and ``<ref|cur>_maps.npz``
    (all block maps and edges in raw image px), and the figures ``quality.png`` and
    ``observability.png``. The caller checks that the directory is a suitable place.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "raw_uq.json").write_text(json.dumps(raw.to_dict(), indent=1), encoding="utf-8")
    text = "# Raw images: quality and observability\n\n" + raw_uq_markdown(raw)
    for role, maps in raw.maps.items():
        np.savez_compressed(directory / f"{role}_maps.npz", **maps)
        _write_blocks(directory / f"{role}_blocks.csv", maps)
    if figures:
        for name, plot in (("quality", plot_quality), ("observability", plot_observability)):
            plot(raw).savefig(directory / f"{name}.png", dpi=dpi, facecolor=SURFACE)
            text += f"\n![{name}]({name}.png)\n"
    (directory / "report.md").write_text(text, encoding="utf-8")
    return directory
