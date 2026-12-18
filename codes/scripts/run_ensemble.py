"""Run the inference ensemble on one image pair and save the fields as a FieldSet (.npz).

Images are loaded with ``rficlib.io.load_gray`` from ``<data root>/<dataset>/``; the burned-in data
bar at the bottom (palette index 243 in the ``example`` TIFFs) is cut off unless
``--no-crop-bottom-band`` is given. ``--clip-gray`` clips both images to 0-255 (float images from
preprocessing that overshoot this range). No other preprocessing happens here.

Examples
--------
List the registered members and whether their weights are staged::

    uv run --project codes python codes/scripts/run_ensemble.py --list-members

CPU smoke test on a crop of the TIFF pair (login node)::

    uv run --project codes python codes/scripts/run_ensemble.py --dataset example \\
        --ref "Referenz oben.tif" --tar "Test 1634N oben.tif" --members dictr-v2s \\
        --device cpu --crop 600 800 768 768 --out .cache/fields/smoke-tif.npz

Full images on a GPU node: see ``codes/scripts/run_ensemble.slurm``.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from rficlib.dictr import CONFIGS, dictr_repo
from rficlib.ensemble import DEFAULT_MEMBERS, MEMBERS, MemberSpec, run_ensemble
from rficlib.io import find_bottom_band, load_gray
from rficlib.paths import dataset_dir, model_dir
from rficlib.raft import RAFT_CONFIGS
from rficlib.searaft import SEARAFT_CONFIGS
from rficlib.thirdparty import sha256_file


def checkpoint_path(spec: MemberSpec) -> Path | None:
    """Where the member's weights are expected; ``None`` if the model folder is missing."""
    try:
        if spec.family == "dictr":
            return dictr_repo() / CONFIGS[spec.key].checkpoint
        if spec.family == "raft":
            return model_dir("raft") / RAFT_CONFIGS[spec.key].weights_file
        if spec.family == "searaft":
            return model_dir("sea-raft") / SEARAFT_CONFIGS[spec.key].checkpoint
    except (FileNotFoundError, NotADirectoryError):
        return None
    return None


def list_members() -> None:
    print(f"{'member':<20} {'family':<8} {'key':<12} {'scale':<6} {'default':<8} staged")
    for name, spec in MEMBERS.items():
        path = checkpoint_path(spec)
        staged = "yes" if path is not None and path.is_file() else f"no ({path or 'no folder'})"
        default = "yes" if name in DEFAULT_MEMBERS else ""
        print(f"{name:<20} {spec.family:<8} {spec.key:<12} {spec.scale!s:<6} {default:<8} {staged}")


def summary(fs) -> None:
    print(f"\n{'member':<20} {'u median':>9} {'u p1..p99':>17} {'v median':>9} {'v p1..p99':>17}")
    for i, name in enumerate(fs.names):
        cells = []
        for a in (fs.u_px[i], fs.v_px[i]):
            p1, p50, p99 = np.nanpercentile(a, [1, 50, 99])
            cells.append(f"{p50:>9.3f} {p1:>8.3f}..{p99:<8.3f}")
        sigma = fs.sigma_px[i]
        extra = f"  sigma median {np.nanmedian(sigma):.3f} px" if np.isfinite(sigma).any() else ""
        print(f"{name:<20} {' '.join(cells)}{extra}")
    print(f"total runtime {fs.metadata['runtime_ms_total']:.0f} ms (px; NaN outside the overlap)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", default="example", help="dataset id under the data root")
    parser.add_argument("--ref", help="reference image file name")
    parser.add_argument("--tar", help="deformed image file name")
    parser.add_argument("--out", type=Path, help="output .npz path")
    parser.add_argument(
        "--members", help=f"comma-separated member names (default: {','.join(DEFAULT_MEMBERS)})"
    )
    parser.add_argument("--list-members", action="store_true", help="list members and exit")
    parser.add_argument("--skip-missing", action="store_true", help="skip unstaged members")
    parser.add_argument("--device", default="auto", help="auto (least used GPU), cpu, cuda[:n]")
    parser.add_argument(
        "--crop", nargs=4, type=int, metavar=("ROW0", "COL0", "ROWS", "COLS"), help="crop both"
    )
    parser.add_argument("--no-crop-bottom-band", action="store_true", help="keep the data bar")
    parser.add_argument("--clip-gray", action="store_true", help="clip both images to 0-255")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing output")
    args = parser.parse_args(argv)

    if args.list_members:
        list_members()
        return 0
    if not (args.ref and args.tar and args.out):
        parser.error("--ref, --tar and --out are required")
    out = args.out.with_suffix(".npz")
    if out.exists() and not args.overwrite:
        parser.error(f"{out} exists; pass --overwrite to replace it")

    folder = dataset_dir(args.dataset)
    ref_path, tar_path = (folder / args.ref).resolve(), (folder / args.tar).resolve()
    ref, tar = load_gray(ref_path), load_gray(tar_path)
    inputs = {
        "dataset": args.dataset,
        "ref_file": args.ref,
        "tar_file": args.tar,
        "ref_file_sha256": sha256_file(ref_path),
        "tar_file_sha256": sha256_file(tar_path),
        "file_shape": list(ref.shape),
    }
    for role, key, path, img in (
        ("reference", "ref", ref_path, ref),
        ("deformed", "tar", tar_path, tar),
    ):
        print(
            f"{role:<9} {path} ({img.shape[0]} x {img.shape[1]} px, {img.dtype}, "
            f"sha256 {inputs[f'{key}_file_sha256'][:12]})"
        )
    if not args.no_crop_bottom_band:
        bands = [find_bottom_band(img) for img in (ref, tar)]
        keep = min([b for b in bands if b is not None] + [ref.shape[0]])
        ref, tar = ref[:keep], tar[:keep]
        inputs["bottom_band_rows"] = bands
        print(f"bottom band starts at rows {bands}; keeping rows 0..{keep - 1}")
    if args.crop:
        r0, c0, h, w = args.crop
        ref, tar = ref[r0 : r0 + h, c0 : c0 + w], tar[r0 : r0 + h, c0 : c0 + w]
        inputs["crop"] = {"row0": r0, "col0": c0, "rows": h, "cols": w}
        print(f"crop {ref.shape[0]} x {ref.shape[1]} px from row {r0}, column {c0}")
    if args.clip_gray:
        clipped = [int(((img < 0) | (img > 255)).sum()) for img in (ref, tar)]
        ref, tar = np.clip(ref, 0, 255), np.clip(tar, 0, 255)
        inputs["clipped_to_0_255_pixels"] = clipped
        print(f"clipped {clipped} pixels (ref, tar) to 0-255")

    members = args.members.split(",") if args.members else None
    fs = run_ensemble(
        ref,
        tar,
        members,
        device=None if args.device == "auto" else args.device,
        missing="skip" if args.skip_missing else "error",
        inputs=inputs,
    )
    summary(fs)
    print(f"saved {fs.save(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
