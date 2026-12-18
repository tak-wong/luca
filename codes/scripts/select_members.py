"""Rank ensemble members on known-field pairs made from the real speckle; pick the best per family.

For each example pair a crop of the real reference image (away from the X mark and the crack) is
deformed with a known field (``rficlib.member_selection.KnownField``: shift (14, -12) px, 5 mrad,
exx 0.3 %, eyy -0.1 %, 0.5 px sine of 200 px period, as in the notebook 004 benchmark). Gaussian
noise brings the deformed image to the measured noise level of the real deformed image, then it is
rounded to 8 bit. Every candidate runs through the same ``Ensemble`` pipeline as in production
(pre-shift, scale, tiles); the score is the RMS error-vector length, averaged over the pairs.

Writes ``<out>.json`` (all numbers and settings) and ``<out>.members.txt`` (the recommended
comma-separated member list: the ``--per-family`` best members of each family, each from a
different checkpoint file). The default ``<out>`` is ``codes/selection/latest``, a folder tracked in
git, so that a selection can be committed; a new run replaces it. The host name and personal paths
are left out of the report.

Run on a GPU node (seconds there; far too slow for a login-node CPU), from the repository root::

    uv run --project codes python codes/scripts/select_members.py
    bash codes/scripts/run_ensemble_interactive.sh
"""

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from rficlib.ensemble import MEMBERS, Ensemble
from rficlib.io import load_gray
from rficlib.member_selection import KnownField, deform, field_errors, noise_sigma
from rficlib.paths import REPO_ROOT, data_root, dataset_dir

PAIRS = {
    # label: (reference, deformed, row0, col0) of the crop; away from the X mark and the crack
    # (crop origins of the 2026-12-16 preprocessing benchmark)
    "tif": ("Referenz oben.tif", "Test 1634N oben.tif", 300, 400),
    "bmp": ("Referenz 2500 oben.bmp", "Test 78k oben2500.bmp", 200, 1150),
}
MARGIN_PX = 32  # extra source pixels around the crop for the deformation
BORDER_PX = 48  # excluded from the error at the crop border


def make_pair(label: str, crop_px: int, rng: np.random.Generator) -> dict:
    ref_name, tar_name, r0, c0 = PAIRS[label]
    folder = dataset_dir("example")
    ref_img = load_gray(folder / ref_name).astype(np.float64)
    tar_img = load_gray(folder / tar_name).astype(np.float64)
    m = MARGIN_PX
    source = ref_img[r0 - m : r0 + crop_px + m, c0 - m : c0 + crop_px + m]
    center = ((crop_px - 1) / 2, (crop_px - 1) / 2)
    field = KnownField(center_px=center)
    ref, tar_clean = deform(source, field, m)
    sigma_target = noise_sigma(tar_img[r0 : r0 + crop_px, c0 : c0 + crop_px])
    sigma_clean = noise_sigma(tar_clean)
    sigma_add = float(np.sqrt(max(sigma_target**2 - sigma_clean**2, 0.0)))
    tar = np.clip(np.round(tar_clean + rng.normal(0.0, sigma_add, tar_clean.shape)), 0, 255)
    yy, xx = np.mgrid[0:crop_px, 0:crop_px].astype(np.float64)
    u_true, v_true = field(xx, yy)
    return {
        "ref": ref,
        "tar": tar,
        "u_true": u_true,
        "v_true": v_true,
        "info": {
            "ref_file": ref_name,
            "tar_file": tar_name,
            "crop": [r0, c0, crop_px, crop_px],
            "noise_ref_gl": noise_sigma(ref),
            "noise_target_gl": sigma_target,
            "noise_added_gl": sigma_add,
            "noise_tar_gl": noise_sigma(tar),
            "field": asdict(field),
        },
    }


def recommend(scores: dict[str, float], members_info, per_family: int) -> list[str]:
    """Best ``per_family`` members of each family by score, each from a different checkpoint."""
    checkpoint = {m.name: m.checkpoint for m in members_info}
    chosen = []
    for family in dict.fromkeys(MEMBERS[n].family for n in scores):
        used: set[str] = set()
        ranked = sorted((n for n in scores if MEMBERS[n].family == family), key=scores.get)
        for name in ranked:
            if len(used) == per_family:
                break
            if checkpoint[name] not in used:
                used.add(checkpoint[name])
                chosen.append(name)
    return chosen


def without_local_paths(text: str) -> str:
    """Replace the repository, data root and home folder in a message, for a committed report."""
    for path, label in (
        (REPO_ROOT, "<repo>"),
        (data_root(), "$RFIC_DATA_ROOT"),
        (Path.home(), "~"),
    ):
        text = text.replace(str(path), label)
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--members", help="comma-separated candidates (default: all registered)")
    parser.add_argument("--pairs", default="tif,bmp", help="comma-separated of: tif, bmp")
    parser.add_argument("--crop-px", type=int, default=768, help="side of the test crops")
    parser.add_argument("--per-family", type=int, default=2, help="members to pick per family")
    parser.add_argument("--seed", type=int, default=0, help="seed of the added noise")
    parser.add_argument("--device", default="auto", help="auto (least used GPU), cpu, cuda[:n]")
    parser.add_argument("--threads", type=int, help="torch CPU threads (be gentle on login nodes)")
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "codes" / "selection" / "latest",
        help="output path without suffix",
    )
    args = parser.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)

    candidates = args.members.split(",") if args.members else list(MEMBERS)
    labels = args.pairs.split(",")
    rng = np.random.default_rng(args.seed)
    pairs = {label: make_pair(label, args.crop_px, rng) for label in labels}
    for label, p in pairs.items():
        i = p["info"]
        print(
            f"{label}: crop {i['crop']}, noise ref {i['noise_ref_gl']:.1f} GL, deformed "
            f"{i['noise_tar_gl']:.1f} GL (target {i['noise_target_gl']:.1f}, "
            f"added {i['noise_added_gl']:.1f})"
        )

    t0 = time.perf_counter()
    ensemble = Ensemble(
        candidates, device=None if args.device == "auto" else args.device, missing="skip"
    )
    results: dict[str, dict] = {name: {} for name in ensemble.names}
    for label, p in pairs.items():
        print(f"\n=== {label}")
        fs = ensemble(p["ref"], p["tar"], inputs={"synthetic": p["info"]})
        inner = np.zeros(fs.shape, dtype=bool)
        inner[BORDER_PX:-BORDER_PX, BORDER_PX:-BORDER_PX] = True
        for i, m in enumerate(fs.members):
            mask = inner & np.isfinite(fs.u_px[i]) & np.isfinite(fs.v_px[i])
            err = field_errors(fs.u_px[i], fs.v_px[i], p["u_true"], p["v_true"], mask)
            results[m.name][label] = {**err, "runtime_ms": m.runtime_ms, "scale": m.scale}
    members_info = fs.members

    scores = {n: float(np.mean([r[lab]["rmse_px"] for lab in labels])) for n, r in results.items()}
    chosen = recommend(scores, members_info, args.per_family)
    print(f"\n{'member':<20} {'family':<8}", end="")
    for label in labels:
        print(f" {label + ' RMSE':>9} {'bias u':>7} {'bias v':>7}", end="")
    print(f" {'score':>7}  (px)")
    for family in dict.fromkeys(MEMBERS[n].family for n in scores):
        for name in sorted((n for n in scores if MEMBERS[n].family == family), key=scores.get):
            print(f"{name:<20} {family:<8}", end="")
            for label in labels:
                r = results[name][label]
                print(
                    f" {r['rmse_px']:>9.3f} {r['bias_u_px']:>7.3f} {r['bias_v_px']:>7.3f}", end=""
                )
            mark = "  <- selected" if name in chosen else ""
            print(f" {scores[name]:>7.3f}{mark}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "selected": chosen,
        "scores_px": scores,
        "results": results,
        "pairs": {label: p["info"] for label, p in pairs.items()},
        "settings": {
            "crop_px": args.crop_px,
            "margin_px": MARGIN_PX,
            "border_px": BORDER_PX,
            "seed": args.seed,
            "per_family": args.per_family,
            "score": "mean over pairs of the RMS error-vector length",
        },
        "skipped": [{**s, "reason": without_local_paths(s["reason"])} for s in ensemble.skipped],
        "environment": {k: v for k, v in fs.metadata["environment"].items() if k != "host"},
        "runtime_s": time.perf_counter() - t0,
    }
    json_path = args.out.with_suffix(".json")
    json_path.write_text(json.dumps(report, indent=2) + "\n")
    members_path = args.out.with_suffix(".members.txt")
    members_path.write_text(",".join(chosen) + "\n")
    print(f"\nselected: {','.join(chosen)}")
    print(f"wrote {json_path} and {members_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
