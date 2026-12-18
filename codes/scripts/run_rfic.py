"""One command from an image pair to a set of displacement fields (preprocessing + DIC ensemble).

Examples, from the repository root::

    # full images (GPU recommended)
    uv run --project codes python codes/scripts/run_rfic.py ref.tif deformed.tif

    # quick test on a crop: first row, first column, rows, columns
    uv run --project codes python codes/scripts/run_rfic.py ref.tif deformed.tif \\
        --crop 600 800 768 768 --members dictr-v2s,raft-large

    # without filters, to see what they change
    uv run --project codes python codes/scripts/run_rfic.py ref.tif deformed.tif --prep artefacts

Results go to a new folder: ``fields.npz`` (one field per model), ``fields.png``, the images the
models saw, the assessment of the raw images, the preprocessing report, the reliability of the
predictions (``ai_uq/``), the uncertainty of displacement and strain (``field_uq/``), ``run.json``
and the final result (``final/``): displacement and strain of the most reliable model, with the
distance of all models from it as uncertainty.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

from rficlib.ai_uq import AIUQConfig
from rficlib.ensemble import DEFAULT_MEMBERS
from rficlib.field_uq import FieldUQConfig
from rficlib.field_uq_report import save_field_uq
from rficlib.final_report import save_final
from rficlib.paths import REPO_ROOT
from rficlib.workflow import (
    DEFAULT_CONFIG,
    DEFAULT_ESTIMATOR,
    check_output_dir,
    load_config,
    run_pair,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("ref", type=Path, help="reference image")
    parser.add_argument("cur", type=Path, help="deformed image")
    parser.add_argument(
        "--prep",
        choices=("agent", "artefacts", "none"),
        default="agent",
        help="agent: artefact check and filter selection (default); artefacts: artefact check "
        "only; none: raw images",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="agent settings (YAML)")
    parser.add_argument(
        "--estimator",
        default=DEFAULT_ESTIMATOR,
        help="DIC method the agent selects the filters for (default: %(default)s)",
    )
    parser.add_argument(
        "--no-raw-uq", action="store_true", help="skip the assessment of the raw images"
    )
    parser.add_argument(
        "--no-uq", action="store_true", help="skip the uncertainty analysis of the preprocessing"
    )
    parser.add_argument(
        "--no-ai-uq",
        action="store_true",
        help="skip the reliability of the predictions; halves the inference time",
    )
    parser.add_argument(
        "--tau-px",
        type=float,
        default=AIUQConfig.tau_px,
        help="round-trip error that gives confidence 0.5; larger errors are flagged "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--no-field-uq",
        action="store_true",
        help="skip the uncertainty of displacement and strain (spread of the models)",
    )
    parser.add_argument(
        "--draws",
        type=int,
        default=0,
        metavar="N",
        help="also propagate the image noise: repeat preprocessing and models on N noisy versions "
        "of the raw images (folder field_uq_joint/; N times the inference)",
    )
    parser.add_argument(
        "--members", help=f"comma-separated models (default: {','.join(DEFAULT_MEMBERS)})"
    )
    parser.add_argument(
        "--select",
        metavar="MODEL",
        help="take this model for the final result instead of the one with the best round trip",
    )
    parser.add_argument(
        "--crop",
        nargs=4,
        type=int,
        metavar=("ROW", "COL", "ROWS", "COLS"),
        help="run the ensemble on this window only; preprocessing uses the full image",
    )
    parser.add_argument("--device", default="auto", help="auto (least used GPU), cpu, cuda[:n]")
    parser.add_argument("--out", type=Path, help="new folder (default: output/runs/<time>-<name>)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    if args.draws < 0 or args.draws == 1:
        parser.error("--draws must be 0 (off) or at least 2.")
    members = args.members.split(",") if args.members else list(DEFAULT_MEMBERS)
    if args.select and args.select not in members:
        parser.error(f"--select {args.select} is not one of the models: {', '.join(members)}")
    for path in (args.ref, args.cur, args.config):
        if not path.is_file():
            parser.error(f"file not found: {path}")
    name = f"{time.strftime('%Y%m%d-%H%M%S')}-{args.ref.stem.replace(' ', '_')}"
    try:  # before the long computation
        ai_uq = AIUQConfig(enabled=not args.no_ai_uq, tau_px=args.tau_px)
        out = check_output_dir(
            args.out or REPO_ROOT / "output" / "runs" / name, {"ref": args.ref, "cur": args.cur}
        )
    except (ValueError, FileExistsError) as err:
        parser.error(str(err))

    config = load_config(args.config, args.estimator)
    if args.no_raw_uq:
        config.raw_uq.enabled = False
    if args.no_uq:
        config.uq.enabled = False
    result = run_pair(
        args.ref,
        args.cur,
        prep_mode=args.prep,
        config=config,
        estimator=args.estimator,
        members=members,
        device=None if args.device == "auto" else args.device,
        crop=tuple(args.crop) if args.crop else None,
        ai_uq=ai_uq,
        field_uq=FieldUQConfig(enabled=not args.no_field_uq),
        select=args.select,
    )
    result.save(out)
    if args.draws:
        from rficlib.field_uq_run import propagate_run

        print(f"propagating the image noise: {args.draws} draws", flush=True)
        folder = out / "field_uq_joint"
        device = None if args.device == "auto" else args.device
        joint = propagate_run(out, args.draws, folder, device=device)
        save_field_uq(joint, folder)
        if result.final is not None:  # now with the image noise
            result.final.set_uncertainty(
                joint.maps, joint.counts, joint.settings.strain_window_px, folder.name
            )
            save_final(result.final, out / "final")
    print(f"\n{'model':<20} {'median u (px)':>14} {'median v (px)':>14}")
    for row in result.summary():
        print(f"{row['member']:<20} {row['u_median_px']:>14.3f} {row['v_median_px']:>14.3f}")
    if result.final is not None:
        print(f"\nfinal result: {result.final.model}, see {out / 'final' / 'report.md'}")
    t = result.info["runtime_s"]
    print(
        f"\ntime: preprocessing {t['preprocess']:.0f} s, ensemble {t['ensemble']:.0f} s, "
        f"check of the predictions {t['ai_uq']:.0f} s, total {t['total']:.0f} s\nresults in {out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
