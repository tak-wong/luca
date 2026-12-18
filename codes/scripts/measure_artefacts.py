"""Measure the 128 px seams ("artefacts") in the example images and test what removes them.

Prints (1) the strongest periodic seam of every image, (2) the stripes in the displacement fields
of every ensemble member, (3) the displacement error in the strips measured without any network,
for the raw TIFF pair and after several treatments of both images. Nothing is written.
Background and results: ``knowledge/notes/tiff-artefacts.md``.

Example, from the repository root::

    uv run --project codes python codes/scripts/measure_artefacts.py \\
        --fields .cache/fields/<run>/tif.npz --member raft-large

``--fields`` is a FieldSet of the full TIFF pair; ``--member`` must be one without stripes (RAFT),
because its smoothed field is the base that the strips are measured against.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, median_filter

from rficlib.artefacts import (
    PERIOD_PX,
    residual_profiles,
    respaced_positions,
    seam_contrast,
    strip_displacement,
)
from rficlib.ensemble import FieldSet
from rficlib.io import find_bottom_band, load_gray
from rficlib.paths import dataset_dir

TIF = ("Referenz oben.tif", "Test 1634N oben.tif")
BMP = ("Referenz 2500 oben.bmp", "Test 78k oben2500.bmp")
PROCESSED = ("processed_ref.tif", "processed_cur.tif")  # in <data root>/prep_results/
BAND_MARGIN_PX = 8  # black rows above the TIFF data bar (as in notebook 007)
REGION = np.s_[100:1150, 60:1850]  # rows, columns: away from the crack and the borders
BASE_SIGMA_PX = 20.0  # smoothing of the base field


def load(name: str) -> np.ndarray:
    """Load an example image as float, TIFFs without the data bar."""
    img = load_gray(dataset_dir("example") / name)
    band = find_bottom_band(img) if name.endswith(".tif") else None
    return (img if band is None else img[: band - BAND_MARGIN_PX]).astype(np.float64)


def print_contrast(label: str, img: np.ndarray) -> None:
    cells = []
    for axis, name in ((1, "columns"), (0, "rows")):
        c = seam_contrast(img, axis)
        cells.append(f"{name}: phase {c.phase:3d}, excess {100 * c.excess:5.1f} %, z {c.z:5.1f}")
    print(f"{label:24s} {' | '.join(cells)}")


def print_strips(label: str, su, sv) -> None:
    print(
        f"{label:30s} u strip {su.strip_px:+.3f} px (elsewhere rms {su.rest_rms_px:.3f}) | "
        f"v strip {sv.strip_px:+.3f} px (elsewhere rms {sv.rest_rms_px:.3f})"
    )


def interpolate_seams(img: np.ndarray, phase_col: int, phase_row: int) -> np.ndarray:
    """Replace the two pixels next to every seam by a linear interpolation across it."""
    out = img.copy()
    for axis, phase in ((1, phase_col), (0, phase_row)):
        a = np.moveaxis(out, axis, 0)  # view: writing to it changes out
        for c in range(phase or PERIOD_PX, a.shape[0] - 1, PERIOD_PX):
            step = (a[c + 1] - a[c - 2]) / 3
            a[c - 1], a[c] = a[c - 2] + step, a[c - 2] + 2 * step
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--fields", type=Path, required=True, help="FieldSet .npz, TIFF pair")
    parser.add_argument("--member", default="raft-large", help="stripe-free member (base field)")
    parser.add_argument("--gap-col", type=float, default=0.5, help="px re-spaced per column seam")
    parser.add_argument("--gap-row", type=float, default=0.25, help="px re-spaced per row seam")
    args = parser.parse_args(argv)

    print("== periodic seams in the images (phase: first pixel after the seam, modulo 128)")
    images = {name: load(name) for name in (*TIF, *BMP)}
    ref, cur = images[TIF[0]], images[TIF[1]]
    n_rows, n_cols = ref.shape
    for name, img in images.items():
        print_contrast(name, img)
    try:
        folder = dataset_dir("prep_results")
        for name in PROCESSED:
            print_contrast(name, load_gray(folder / name)[:n_rows])
    except FileNotFoundError as exc:
        print(f"processed pair skipped: {exc}")

    phase_col, phase_row = seam_contrast(ref, 1).phase, seam_contrast(ref, 0).phase
    fs = FieldSet.load(args.fields)
    if args.member not in fs.names:
        parser.error(f"{args.member} is not in {args.fields}; members: {', '.join(fs.names)}")
    u_all, v_all = fs.u_px[:, :n_rows], fs.v_px[:, :n_rows]
    base = fs.names.index(args.member)
    shift_u = float(np.nanmedian(u_all[base][REGION]))
    shift_v = float(np.nanmedian(v_all[base][REGION]))
    x, y = np.arange(n_cols, dtype=np.float64), np.arange(n_rows, dtype=np.float64)

    print(f"\n== stripes in the fields of {args.fields}")
    print(f"   rows {REGION[0].start}-{REGION[0].stop}, columns {REGION[1].start}-{REGION[1].stop}")
    print(f"   median displacement there: u {shift_u:.2f} px, v {shift_v:.2f} px")
    for i, name in enumerate(fs.names):
        u_prof = np.nanmedian(u_all[i][REGION], axis=0)
        v_prof = np.nanmedian(v_all[i][REGION], axis=1)
        print_strips(
            name,
            strip_displacement(u_prof, x[REGION[1]], phase_col, shift_u),
            strip_displacement(v_prof, y[REGION[0]], phase_row, shift_v),
        )

    def smooth_base(a: np.ndarray, fill: float) -> np.ndarray:
        return gaussian_filter(np.nan_to_num(a.astype(np.float64), nan=fill), BASE_SIGMA_PX)

    u0, v0 = smooth_base(u_all[base], shift_u), smooth_base(v_all[base], shift_v)

    print("\n== displacement error in the strips, measured without a network (TIFF pair)")

    def report(label, pair, base_field=(u0, v0), x_pos=x, y_pos=y):
        res_u, res_v = residual_profiles(*pair, *base_field, REGION)
        su = strip_displacement(res_u, x_pos[REGION[1]], phase_col, shift_u)
        sv = strip_displacement(res_v, y_pos[REGION[0]], phase_row, shift_v)
        print_strips(label, su, sv)
        return su, sv

    su, sv = report("raw", (ref, cur))
    print("   u at every single column seam:", np.round(su.per_seam_px, 2))
    print("   v at every single row seam:   ", np.round(sv.per_seam_px, 2))
    report(
        "seam pixels interpolated",
        [interpolate_seams(i, phase_col, phase_row) for i in (ref, cur)],
    )
    report("median 3 x 3", [median_filter(i, 3) for i in (ref, cur)])
    for sigma in (1.0, 2.0):
        report(f"Gaussian sigma {sigma:g} px", [gaussian_filter(i, sigma) for i in (ref, cur)])
    for factor in (0.5, 1.0, 1.5, -1.0):
        gap_col, gap_row = factor * args.gap_col, factor * args.gap_row
        px = respaced_positions(n_cols, phase_col, gap_col)
        py = respaced_positions(n_rows, phase_row, gap_row)
        grid = np.meshgrid(py, px, indexing="ij")
        report(
            f"re-spaced {gap_col:+.3f} / {gap_row:+.3f} px",
            [map_coordinates(i, grid, order=3, mode="nearest") for i in (ref, cur)],
            [map_coordinates(i, grid, order=1) for i in (u0, v0)],
            px,
            py,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
