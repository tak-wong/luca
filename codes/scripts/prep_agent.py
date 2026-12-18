"""Run the RFIC preprocessing agent on an image pair or a sequence.

Examples (from the repository root)::

    # a pair from a staged dataset (paths resolved with rficlib.paths.dataset_dir)
    uv run --project codes python codes/scripts/prep_agent.py \
        --dataset example --ref "Referenz oben.tif" --cur "Test 1634N oben.tif" --data-bar auto

    # explicit files, quick settings, TV-L1 as downstream estimator
    uv run --project codes python codes/scripts/prep_agent.py ref.tif cur.tif \
        --config codes/configs/prep_quick.yaml --estimator tvl1

    # a sequence (frame 0 = reference), calibrate once, recalibrate on changed conditions
    uv run --project codes python codes/scripts/prep_agent.py --sequence f0.tif f1.tif f2.tif

Results go to a new directory (default ``.cache/prep_runs/<UTC time>-<name>``), never next to
the original images. Long runs (large budgets, DICTr on CPU) belong in a SLURM job; see
``codes/scripts/slurm/``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from rficlib import prep
from rficlib.paths import REPO_ROOT, dataset_dir
from rficlib.prep.agent import PreprocessingAgent
from rficlib.prep.config import AgentConfig, EstimatorConfig
from rficlib.prep.raw_uq_report import save_raw_uq


def _parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("images", nargs="*", help="reference and current image (pair mode)")
    p.add_argument("--dataset", help="dataset id; image names are then relative to its data folder")
    p.add_argument("--ref", help="reference image (with --dataset)")
    p.add_argument("--cur", help="current image (with --dataset)")
    p.add_argument("--sequence", nargs="+", help="frames of a sequence (frame 0 = reference)")
    p.add_argument("--mode", choices=("reference", "incremental"), default="reference")
    p.add_argument("--config", type=Path, help="agent configuration (YAML/JSON)")
    p.add_argument(
        "--estimator", help="override the downstream estimator (subset_dic, tvl1, ilk, dictr)"
    )
    p.add_argument("--mask", type=Path, help="ROI mask on the reference grid (nonzero = valid)")
    p.add_argument("--pixel-size-um", type=float, help="pixel size (recorded; results stay in px)")
    p.add_argument(
        "--data-bar",
        default="auto",
        help="burned-in data bar at the bottom: 'auto' (default; cropped only if detected), "
        "'none' or the first row of the bar",
    )
    p.add_argument(
        "--artefacts",
        choices=("auto", "off"),
        help="periodic seams: 'auto' checks the images and removes them only if needed (default), "
        "'off' never changes the images",
    )
    p.add_argument(
        "--no-raw-uq",
        action="store_true",
        help="skip the assessment of the raw images (folder raw_uq/, pairs only)",
    )
    p.add_argument(
        "--no-uq", action="store_true", help="skip the uncertainty analysis (folder uq/)"
    )
    p.add_argument("--out", type=Path, help="new output directory")
    p.add_argument("--no-images", action="store_true", help="do not write processed images")
    p.add_argument("--seed", type=int, help="override the optimiser seed")
    p.add_argument("-v", "--verbose", action="store_true", help="log every optimisation trial")
    return p.parse_args(argv)


def _resolve(args: argparse.Namespace) -> list[Path]:
    if args.sequence:
        return [Path(s) for s in args.sequence]
    if args.dataset:
        if not (args.ref and args.cur):
            raise SystemExit("--dataset needs --ref and --cur")
        root = dataset_dir(args.dataset)
        return [root / args.ref, root / args.cur]
    if len(args.images) != 2:
        raise SystemExit("give two images, --dataset with --ref/--cur, or --sequence")
    return [Path(s) for s in args.images]


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s"
    )
    paths = _resolve(args)
    cfg = AgentConfig.load(args.config) if args.config else AgentConfig()
    if args.estimator:
        cfg.estimator = EstimatorConfig(
            args.estimator, {} if args.estimator != "subset_dic" else cfg.estimator.params
        )
    if args.seed is not None:
        cfg.seed = args.seed
    if args.artefacts is not None:
        cfg.artefacts.enabled = args.artefacts == "auto"
    if args.no_uq:
        cfg.uq.enabled = False
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = (
        args.out
        or REPO_ROOT / ".cache" / "prep_runs" / f"{stamp}-{paths[0].stem.replace(' ', '_')}"
    )
    agent = PreprocessingAgent(cfg)
    t0 = time.perf_counter()
    if args.sequence:
        seq = prep.load_sequence(paths, mask=args.mask, pixel_size_um=args.pixel_size_um)
        result = agent.process_sequence(seq, mode=args.mode)
        out.mkdir(parents=True, exist_ok=False)
        (out / "sequence.json").write_text(json.dumps(result.to_dict(), indent=1))
        for k, cal in enumerate(result.calibrations):
            cal.save(out / f"calibration_{k:02d}", images=False)
        print(f"{len(result.frames)} frames, {result.n_recalibrations} recalibration(s)")
        n_removed = sum(f["artefacts_removed"] for f in result.frames)
        print(f"artefacts removed from {n_removed} of {len(result.frames)} pairs")
    else:
        bar = {"none": None, "auto": "auto"}.get(args.data_bar, None)
        if bar is None and args.data_bar not in ("none", "auto"):
            bar = int(args.data_bar)
        pair = prep.load_pair(
            paths[0],
            paths[1],
            mask=args.mask,
            pixel_size_um=args.pixel_size_um,
            exclude_rows_from=bar,
        )
        raw = None
        if cfg.raw_uq.enabled and not args.no_raw_uq:
            raw = prep.assess_raw(pair, cfg.raw_uq)
        result = agent.run(pair)
        result.save(out, images=not args.no_images)
        if raw is not None:
            save_raw_uq(raw, out / "raw_uq")
        if result.artefacts is None:
            print("artefacts: not checked")
        else:
            done = "removed" if result.artefacts_removed else "images not changed"
            print(f"artefacts: {done}. {result.artefacts.explain()}")
        print(f"final pipeline: {result.final.label()}")
        print(
            f"decision: {'accepted' if result.decision['accept'] else 'not accepted'}; "
            + "; ".join(result.decision["reasons"])
        )
        for c in result.caveats():
            print(f"caveat: {c}")
    print(f"results in {out} ({time.perf_counter() - t0:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
