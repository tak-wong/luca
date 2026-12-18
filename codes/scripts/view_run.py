"""Interactive HTML page for a saved run of run_rfic.py. Opens in a browser, needs no server.

Example, from the repository root::

    uv run --project codes python codes/scripts/view_run.py output/runs/<run> \\
        --pixel-size-nm 37.22 --zone-name crack

The page contains the microscope images. Check the permissions before you pass it on.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rficlib.viewer import save_viewer


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run", type=Path, help="folder written by run_rfic.py")
    p.add_argument("--out", type=Path, help="HTML file (default: <run>/viewer.html)")
    p.add_argument("--pixel-size-nm", type=float, help="show displacements also in µm")
    p.add_argument(
        "--zone-name",
        default="flagged zone",
        help="name of the flagged area in the texts, for example 'crack' (default: %(default)s)",
    )
    p.add_argument(
        "--max-side-px",
        type=int,
        default=1600,
        help="detail of the maps of large images; smaller makes a smaller file "
        "(default: %(default)s)",
    )
    p.add_argument(
        "--window",
        type=int,
        nargs=2,
        metavar=("ROW", "COL"),
        help="upper left corner of the movable window at the start (default: largest flagged area)",
    )
    p.add_argument("--window-size", type=int, help="side of the movable window in px")
    p.add_argument(
        "--processed",
        type=Path,
        help="folder of repair_seams.py: show these images instead of those of the run",
    )
    p.add_argument(
        "--backdrop",
        choices=("reference", "deformed"),
        default="reference",
        help="image under the maps; 'deformed' shows the image under load, moved back by the "
        "common shift, for example when a crack only opens under load (default: %(default)s)",
    )
    args = p.parse_args(argv)
    try:
        out = save_viewer(
            args.run,
            args.out,
            pixel_size_nm=args.pixel_size_nm,
            max_side_px=args.max_side_px,
            zone_name=args.zone_name,
            window=args.window,
            window_px=args.window_size,
            processed=args.processed,
            backdrop=args.backdrop,
        )
    except (OSError, ValueError) as err:
        p.error(str(err))
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB). It contains the microscope images.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
