"""Final result of a saved run: displacement and strain of the most reliable model. No inference.

``run_rfic.py`` does this already. Use this script for older runs, or to take another model
afterwards, from the repository root::

    # the model with the best round trip
    uv run --project codes python codes/scripts/select_field.py --run output/runs/<run>

    # another model, in another folder
    uv run --project codes python codes/scripts/select_field.py --run output/runs/<run> \\
        --select searaft-spring-s --out .cache/final/<name>

It reads ``fields.npz``, ``ai_uq/`` and ``field_uq_joint/`` (else ``field_uq/``) of a folder of
``run_rfic.py`` and writes to a new folder, by default ``final/`` inside the run. Nothing else in
the run changes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tifffile

from rficlib.ai_uq import rank_members
from rficlib.ensemble import FieldSet
from rficlib.field_uq import FieldUQConfig
from rficlib.final_report import save_final
from rficlib.prep.report import check_output_dir
from rficlib.prep.transforms import PairTransform
from rficlib.uncertainty import FinalField, choose_model, select_field
from rficlib.workflow import confidence_to_source


def final_of_run(run: Path, select: str | None = None) -> FinalField:
    """Choose the model of a saved run and collect its field, strain and uncertainty."""
    fields = FieldSet.load(run / "fields.npz")
    mask = run / "roi_mask.tif"
    mask = tifffile.imread(mask).astype(bool) if mask.is_file() else None
    ranking, confidence = [], None
    if (run / "ai_uq" / "maps.npz").is_file():
        record = json.loads((run / "ai_uq" / "ai_uq.json").read_text(encoding="utf-8"))
        tau = record["settings"]["tau_px"]
        with np.load(run / "ai_uq" / "maps.npz", allow_pickle=False) as maps:
            several = "member_fb_px" in maps.files
            errors = maps["member_fb_px"] if several else maps["fb_px"][None]
        ranking = rank_members(errors, fields.names, tau)
        chosen = choose_model(fields.names, ranking, select)
        if errors.shape[1:] == fields.shape:  # same grid: the filters did not resize the images
            error = errors[fields.names.index(chosen)]
            whole = (0, 0, *fields.shape)
            confidence = confidence_to_source(
                fields, chosen, error, tau, PairTransform.identity(), whole
            )
        else:
            print("note: the filters resized the images; the confidence map is left out")
    stages = [k for k in ("field_uq_joint", "field_uq") if (run / k / "maps.npz").is_file()]
    record = None
    if stages:
        record = json.loads((run / stages[0] / "field_uq.json").read_text(encoding="utf-8"))
    window = record["settings"] if record else {"strain_window_px": FieldUQConfig.strain_window_px}
    window = window["strain_window_px"]
    final = select_field(
        fields,
        mask,
        ranking=ranking,
        confidence=confidence,
        select=select,
        strain_window_px=window,
    )
    if record:
        with np.load(run / stages[0] / "maps.npz", allow_pickle=False) as maps:
            final.set_uncertainty(maps, record["counts_raw_prep_ai"], window, stages[0])
    return final


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", type=Path, required=True, help="folder of run_rfic.py")
    p.add_argument("--select", metavar="MODEL", help="take this model instead of the best one")
    p.add_argument("--out", type=Path, help="new folder (default: <run>/final)")
    args = p.parse_args(argv)
    out = args.out or args.run / "final"
    try:
        info = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
        check_output_dir(out, [info["inputs"]["ref"], info["inputs"]["cur"]])
        final = final_of_run(args.run, args.select)
    except (OSError, ValueError) as err:
        p.error(str(err))
    save_final(final, out)
    print((out / "report.md").read_text(encoding="utf-8"))
    print(f"results in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
