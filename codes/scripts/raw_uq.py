"""How reliable are the raw images? Quality and observability of a pair, before preprocessing.

``run_rfic.py`` and ``prep_agent.py`` (pairs) do this already as their first stage (folder
``raw_uq/``). This script runs only this stage, in seconds and without models::

    uv run --project codes python codes/scripts/raw_uq.py reference.tif deformed.tif

Results go to a new folder (default ``.cache/raw_uq/<time>-<name>``).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from rficlib import prep
from rficlib.paths import REPO_ROOT
from rficlib.prep.config import AgentConfig
from rficlib.prep.raw_uq import assess
from rficlib.prep.raw_uq_report import save_raw_uq
from rficlib.prep.report import check_output_dir


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("ref", type=Path, help="reference image")
    p.add_argument("cur", type=Path, help="deformed image")
    p.add_argument("--config", type=Path, help="settings (YAML, section raw_uq)")
    p.add_argument("--out", type=Path, help="new folder (default: .cache/raw_uq/<time>-<name>)")
    args = p.parse_args(argv)
    name = f"{time.strftime('%Y%m%d-%H%M%S')}-{args.ref.stem.replace(' ', '_')}"
    out = args.out or REPO_ROOT / ".cache" / "raw_uq" / name
    try:
        check_output_dir(out, [str(args.ref), str(args.cur)])
        cfg = AgentConfig.load(args.config) if args.config else AgentConfig()
        pair = prep.load_pair(args.ref, args.cur, exclude_rows_from="auto")
    except (OSError, ValueError) as err:
        p.error(str(err))
    save_raw_uq(assess(pair, cfg.raw_uq), out)
    print((out / "report.md").read_text(encoding="utf-8"))
    print(f"results in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
