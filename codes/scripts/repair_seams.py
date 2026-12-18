"""Repair the 128 px seams of image pairs that were filtered and registered earlier.

Nothing else is changed. The result is the input for run_rfic.py with ``--prep none``::

    uv run --project codes python codes/scripts/repair_seams.py \\
        figures/prep/processed_ref.tif figures/prep/processed_cur.tif \\
        --raw-ref "$RFIC_DATA_ROOT/example/Referenz oben.tif" \\
        --raw-cur "$RFIC_DATA_ROOT/example/Test 1634N oben.tif" \\
        --shift 14 -12 --out output/prep/processed-repaired
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import tifffile

from rficlib import prep
from rficlib.prep.data import jsonable
from rficlib.prep.raw_uq_report import save_raw_uq
from rficlib.prep.repair import repair_processed_pair
from rficlib.workflow import check_output_dir


def _record(path: Path) -> dict[str, str]:
    path = path.resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("ref", type=Path, help="filtered reference image")
    p.add_argument("cur", type=Path, help="filtered and registered current image")
    p.add_argument("--raw-ref", type=Path, required=True)
    p.add_argument("--raw-cur", type=Path, required=True)
    p.add_argument(
        "--shift",
        type=int,
        nargs=2,
        default=(0, 0),
        metavar=("DX", "DY"),
        help="registration stored in the current image: cur(x, y) = recorded(x + DX, y + DY)",
    )
    p.add_argument("--out", type=Path, required=True, help="new folder")
    args = p.parse_args(argv)
    try:
        for a, b in ((args.ref, args.cur), (args.raw_ref, args.raw_cur)):
            out = check_output_dir(args.out, {"ref": str(a), "cur": str(b)})
        raw = prep.load_pair(args.raw_ref, args.raw_cur, exclude_rows_from="auto")
        processed = prep.load_pair(args.ref, args.cur)
        result = repair_processed_pair(processed, raw, tuple(args.shift))
    except (OSError, ValueError) as err:
        p.error(str(err))
    quality = prep.assess_raw(raw)
    out.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(out / "ref.tif", result.pair.ref.astype(np.float32))
    tifffile.imwrite(out / "cur.tif", result.pair.cur.astype(np.float32))
    save_raw_uq(quality, out / "raw_uq")
    info = {
        "kind": "rfic_repaired_pair",
        "version": 1,
        "processed": {"ref": _record(args.ref), "cur": _record(args.cur)},
        "raw": {"ref": _record(args.raw_ref), "cur": _record(args.raw_cur)},
        "repaired_sha256": {r: _record(out / f"{r}.tif")["sha256"] for r in ("ref", "cur")},
        "shape": list(raw.shape),
        "undone_shift_xy_px": list(args.shift),
        "earlier_filters": None,
        "raw_images": quality.summary(),
        **result.to_dict(),
    }
    (out / "repair.json").write_text(json.dumps(jsonable(info), indent=1), encoding="utf-8")
    for name, (value, se) in result.before_px.items():
        left, left_se = result.after_px[name]
        print(f"{name}: jump {value:+.2f} ± {se:.2f} px, after {left:+.2f} ± {left_se:.2f} px")
    print(f"repaired pair in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
