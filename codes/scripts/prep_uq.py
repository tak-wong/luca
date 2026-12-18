"""Uncertainty of the preprocessing for a saved run, without repeating the search.

New runs of ``prep_agent.py`` and ``run_rfic.py`` contain this analysis already (folder ``uq/``).
Use this script for older runs or other settings. From the repository root::

    uv run --project codes python codes/scripts/prep_uq.py --run output/runs/<run>

The recorded filters are applied again to the original images and checked against the record.
Results go to a new folder (default ``.cache/prep_uq/<run>``); the run is not changed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rficlib.paths import REPO_ROOT
from rficlib.prep.optimize import ObjectiveConfig
from rficlib.prep.report import check_output_dir
from rficlib.prep.uq import UQConfig, load_run, quantify
from rficlib.prep.uq_report import save_uq


def main(argv: list[str] | None = None) -> int:
    d = UQConfig()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", type=Path, required=True, help="folder of prep_agent.py or run_rfic.py")
    p.add_argument("--ref", type=Path, help="reference image, if it was moved")
    p.add_argument("--cur", type=Path, help="current image, if it was moved")
    p.add_argument("--mask", type=Path, help="ROI mask, if the run used one")
    p.add_argument("--out", type=Path, help="new folder (default: .cache/prep_uq/<run>)")
    p.add_argument(
        "--tile-px", type=int, default=d.tile_px, help="tile side (default: %(default)s)"
    )
    p.add_argument(
        "--group", type=int, default=d.group, help="block side in tiles (default: %(default)s)"
    )
    p.add_argument("--draws", type=int, default=d.draws, help="bootstrap draws")
    p.add_argument("--seed", type=int, default=d.seed)
    args = p.parse_args(argv)
    out = args.out or REPO_ROOT / ".cache" / "prep_uq" / args.run.resolve().name
    try:
        cfg = UQConfig(tile_px=args.tile_px, group=args.group, draws=args.draws, seed=args.seed)
        processed, result = load_run(args.run, args.ref, args.cur, args.mask)
        source = processed.source
        check_output_dir(out, [source.ref_record.path, source.cur_record.path], keep_out=[args.run])
    except (OSError, ValueError) as err:
        p.error(str(err))
    uq = quantify(
        processed,
        result["validation"],
        ObjectiveConfig(**result["provenance"]["config"]["objective"]),
        cfg,
        accepted=result["decision"]["accept"],
    )
    save_uq(uq, out)
    print((out / "report.md").read_text(encoding="utf-8"))
    print(f"results in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
