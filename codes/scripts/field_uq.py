"""Displacement and strain uncertainty: how does uncertainty propagate into the measurements?

Two ways, from the repository root::

    # from existing fields: spread of the models, no inference
    uv run --project codes python codes/scripts/field_uq.py --fields output/runs/<run>/fields.npz

    # over the whole workflow: new image noise, recorded preprocessing, every model
    uv run --project codes python codes/scripts/field_uq.py --run output/runs/<run> --draws 10

``--run`` takes a folder of ``run_rfic.py`` or ``prep_agent.py``. The filters are not searched
again. Every draw runs every model once, so use a GPU for full images. Results go to a new folder
(default ``.cache/field_uq/<time>-<name>``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from rficlib.ensemble import FieldSet
from rficlib.field_uq import FieldUQConfig, propagate_fields
from rficlib.field_uq_report import save_field_uq
from rficlib.paths import REPO_ROOT
from rficlib.prep.data import load_mask
from rficlib.prep.report import check_output_dir


def main(argv: list[str] | None = None) -> int:
    d = FieldUQConfig()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--fields", type=Path, help="fields.npz with at least two models")
    source.add_argument("--run", type=Path, help="folder of run_rfic.py or prep_agent.py")
    p.add_argument("--draws", type=int, default=10, help="noise draws, with --run (default: 10)")
    p.add_argument("--members", help="comma-separated models (default: as in the run, or all six)")
    p.add_argument(
        "--crop", nargs=4, type=int, metavar=("ROW", "COL", "ROWS", "COLS"), help="window"
    )
    p.add_argument("--mask", type=Path, help="usable pixels, for example without a crack (image)")
    p.add_argument(
        "--strain-window-px",
        type=int,
        default=d.strain_window_px,
        help="odd side of the strain window (default: %(default)s)",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto (least used GPU), cpu, cuda[:n]")
    p.add_argument("--out", type=Path, help="new folder (default: .cache/field_uq/<time>-<name>)")
    args = p.parse_args(argv)
    if args.fields and (args.members or args.crop):
        p.error("--members and --crop need --run.")
    given = args.fields or args.run
    name = given.resolve().parent.name if args.fields else given.resolve().name
    out = args.out or REPO_ROOT / ".cache" / "field_uq" / f"{time.strftime('%Y%m%d-%H%M%S')}-{name}"
    try:
        cfg = FieldUQConfig(strain_window_px=args.strain_window_px)
        if args.fields:
            check_output_dir(out, [])
            fields = FieldSet.load(args.fields)
            mask = None if args.mask is None else load_mask(args.mask, fields.shape)
            info = {"origin": str(args.fields.resolve())}
            uq = propagate_fields(fields, mask, cfg, info)
        else:
            from rficlib.field_uq_run import load_workflow, propagate_run

            pair = load_workflow(args.run).pair
            check_output_dir(out, [pair.ref_record.path, pair.cur_record.path])
            uq = propagate_run(
                args.run,
                args.draws,
                out,
                members=args.members.split(",") if args.members else None,
                device=None if args.device == "auto" else args.device,
                crop=tuple(args.crop) if args.crop else None,
                mask=None if args.mask is None else load_mask(args.mask, pair.shape),
                cfg=cfg,
                seed=args.seed,
            )
    except (OSError, ValueError, KeyError) as err:
        p.error(str(err))
    save_field_uq(uq, out)
    print((out / "report.md").read_text(encoding="utf-8"))
    print(f"summary: {json.dumps(uq.summary())[:400]} ...\nresults in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
