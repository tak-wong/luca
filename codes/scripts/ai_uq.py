"""How reliable are the AI predictions? Forward-backward consistency on a saved preprocessing run.

``run_rfic.py`` does this already after the ensemble (folder ``ai_uq/``). Use this script with a run
of ``prep_agent.py``, from the repository root, in one of two ways::

    # run the models in both directions on the processed images
    uv run --project codes python codes/scripts/ai_uq.py --run .cache/prep_runs/<run> \\
        --members dictr-v2s,raft-large

    # use fields that were predicted elsewhere
    uv run --project codes python codes/scripts/ai_uq.py --run .cache/prep_runs/<run> \\
        --forward forward.npy --backward backward.npy

Saved fields: (rows, columns, 2) or (2, rows, columns), right and down positive, in px of
``processed_ref.tif`` and without the registration offset. ``backward.npy`` must be predicted with
the two images swapped. Results go to a new folder (default ``.cache/ai_uq/<time>-<run>``).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from rficlib.ai_uq import AIUQConfig, load_processed_run, quantify, quantify_ensemble
from rficlib.ai_uq_report import save_ai_uq
from rficlib.paths import REPO_ROOT
from rficlib.prep.report import check_output_dir


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", type=Path, required=True, help="folder of prep_agent.py, with images")
    p.add_argument("--members", help="comma-separated models to run, or 'default' for all six")
    p.add_argument("--device", default="auto", help="auto (least used GPU), cpu, cuda[:n]")
    p.add_argument("--forward", type=Path, help="saved field, reference to current (.npy)")
    p.add_argument("--backward", type=Path, help="saved field, current to reference (.npy)")
    p.add_argument(
        "--extra-forward",
        type=Path,
        action="append",
        default=[],
        help="forward field of another model, for the spread; repeat per model",
    )
    p.add_argument(
        "--tau-px",
        type=float,
        default=AIUQConfig.tau_px,
        help="round-trip error that gives confidence 0.5 (default: %(default)s)",
    )
    p.add_argument("--out", type=Path, help="new folder (default: .cache/ai_uq/<time>-<run>)")
    args = p.parse_args(argv)
    saved = args.forward is not None and args.backward is not None
    if (args.forward is None) != (args.backward is None) or saved == bool(args.members):
        p.error("give either --members, or --forward together with --backward.")
    if args.extra_forward and not saved:
        p.error("--extra-forward needs --forward and --backward.")
    name = f"{time.strftime('%Y%m%d-%H%M%S')}-{args.run.resolve().name}"
    out = args.out or REPO_ROOT / ".cache" / "ai_uq" / name
    fields = None
    try:
        cfg = AIUQConfig(tau_px=args.tau_px)
        run = load_processed_run(args.run)
        check_output_dir(out, run.images, keep_out=[args.run])
        if saved:
            uq = quantify(
                args.forward,
                run.without_border(args.backward),
                run.roi,
                cfg,
                extra_forward=args.extra_forward,
                offset_xy_px=run.offset_xy_px,
            )
    except (OSError, ValueError) as err:
        p.error(str(err))
    if not saved:
        from rficlib.ensemble import Ensemble

        ensemble = Ensemble(
            None if args.members == "default" else args.members.split(","),
            device=None if args.device == "auto" else args.device,
        )
        ref, cur = run.model_images()
        forward = ensemble(ref, cur, shift_px=(0, 0))  # the images are registered already
        backward = ensemble.reverse(ref, cur, forward)
        fields = {"forward": forward, "backward": backward}
        for i in range(len(backward.members)):
            backward.u_px[i], backward.v_px[i] = run.without_border(
                [backward.u_px[i], backward.v_px[i]]
            )
        uq = quantify_ensemble(forward, backward, run.roi, cfg, run.offset_xy_px)
    save_ai_uq(uq, out)
    for key, value in (fields or {}).items():
        value.save(out / f"{key}.npz")
    print((out / "report.md").read_text(encoding="utf-8"))
    print(f"results in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
