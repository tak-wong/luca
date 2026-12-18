"""Is the displacement and strain uncertainty an error bar? Test with known displacements.

Real speckle of the example pairs is deformed with a known smooth field plus noise (``make_pair`` of
``select_members.py``). The joint propagation (image noise and models) runs on it, without filters
or with the filters of a saved run (``--filters-from``), and
the predicted standard deviation is compared with the true error. From the repository root::

    uv run --project codes python codes/scripts/check_field_uq.py --draws 5

Per quantity, over the pixels away from the border:

- ``error_mean``: RMS error of the mean of all fields; ``error_single``: RMS error of one field;
- ``std``: RMS of the predicted standard deviation; for a good error bar of a single field,
  ``error_single / std`` is close to 1;
- ``inside_mean``, ``inside_single``: share of the pixels whose error is within 2 standard
  deviations (about 95 % for a calibrated normal error bar);
- ``rank``: Spearman correlation of the standard deviation with the absolute error of the mean.

A second table gives the true error of every single model over all draws (length of the error
vector, and exx). Compare it with the model chosen in ``final/``: the most consistent model need not
be the most accurate one.

Strain is compared with the strain of the true field in the same window. The test field is smooth:
the result says nothing about cracks.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from select_members import BORDER_PX, PAIRS, make_pair

from rficlib.ensemble import Ensemble
from rficlib.field_uq import FieldUQConfig, propagate
from rficlib.field_uq_report import save_field_uq
from rficlib.field_uq_run import SavedWorkflow, load_workflow, sample_workflow
from rficlib.fields import strain_small
from rficlib.paths import REPO_ROOT
from rficlib.prep.data import pair_from_arrays
from rficlib.prep.pipeline import Pipeline


def compare(samples: np.ndarray, std: np.ndarray, truth: np.ndarray, ok: np.ndarray) -> dict:
    """Numbers of the module docstring for one quantity; ``samples`` is (N, rows, columns)."""
    error = samples[:, ok] - truth[ok]
    mean, s = error.mean(axis=0), std[ok]
    out = {
        "error_mean": np.sqrt(np.mean(mean**2)),
        "error_single": np.sqrt(np.mean(error**2)),
        "std": np.sqrt(np.mean(s**2)),
        "inside_mean": 100 * np.mean(np.abs(mean) <= 2 * s),
        "inside_single": 100 * np.mean(np.abs(error) <= 2 * s),
        "rank": spearmanr(s[::7], np.abs(mean[::7])).statistic,
    }
    return {k: float(v) for k, v in out.items()}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--pairs", default=",".join(PAIRS), help="speckle types (default: %(default)s)")
    p.add_argument("--draws", type=int, default=5)
    p.add_argument("--crop-px", type=int, default=560)
    p.add_argument("--members", help="comma-separated models (default: all six)")
    p.add_argument("--filters-from", type=Path, help="saved run whose filters are applied")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="auto (least used GPU), cpu, cuda[:n]")
    p.add_argument("--out", type=Path, help="folder (default: .cache/field_uq/check-<time>)")
    args = p.parse_args(argv)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = args.out or REPO_ROOT / ".cache" / "field_uq" / f"check-{stamp}"
    ensemble = Ensemble(
        args.members.split(",") if args.members else None,
        device=None if args.device == "auto" else args.device,
    )
    cfg = FieldUQConfig()
    run = args.filters_from
    pipeline = Pipeline.identity() if run is None else load_workflow(run).pipeline
    results, single = {}, {}
    for label in args.pairs.split(","):
        known = make_pair(label, args.crop_px, np.random.default_rng(args.seed))
        pair = pair_from_arrays(*(known[k].round().astype(np.uint8) for k in ("ref", "tar")))
        path, _, info = sample_workflow(
            SavedWorkflow(pair, None, pipeline),
            ensemble,
            args.draws,
            out / label / "joint_samples.npy",
            seed=args.seed,
        )
        a = np.load(path, mmap_mode="r")
        uq = propagate(a, None, cfg, members=ensemble.names, info=info | {"known": known["info"]})
        save_field_uq(uq, out / label)
        inner = np.zeros(pair.shape, bool)
        inner[BORDER_PX:-BORDER_PX, BORDER_PX:-BORDER_PX] = True
        flat = np.asarray(a).reshape(-1, *pair.shape, 2)
        window = cfg.strain_window_px
        strain = np.stack([np.stack(strain_small(f[..., 0], f[..., 1], window)) for f in flat])
        true_strain = strain_small(known["u_true"], known["v_true"], window)
        rows = {}
        for i, (name, truth) in enumerate((("u", known["u_true"]), ("v", known["v_true"]))):
            ok = inner & uq.maps["displacement_valid"]
            rows[name] = compare(flat[..., i], uq.maps["displacement_std"][i], truth, ok)
        for i, (name, truth) in enumerate(zip(("exx", "eyy", "exy"), true_strain, strict=True)):
            ok = inner & uq.maps["strain_valid"]
            rows[name] = compare(strain[:, i], uq.maps["strain_std"][i], truth, ok)
        results[label] = rows
        print(f"\n{label} speckle, {args.draws} draws x {len(ensemble.names)} models")
        keys = list(rows["u"])
        print(f"{'':5}" + "".join(f"{k:>15}" for k in keys) + f"{'single/std':>15}")
        for name, row in rows.items():
            ratio = row["error_single"] / row["std"]
            print(f"{name:5}" + "".join(f"{row[k]:15.5f}" for k in keys) + f"{ratio:15.2f}")
        ok = inner & np.isfinite(flat).all(axis=(0, 3))
        ok_exx = inner & np.isfinite(strain[:, 0]).all(axis=0)
        single[label] = {}
        print(f"\n{'true error':20}{'median (px)':>13}{'RMS (px)':>11}{'exx RMS (%)':>13}")
        for m, name in enumerate(ensemble.names):  # the models are the last of the three levels
            mine = slice(m, None, len(ensemble.names))
            du, dv = (
                flat[mine, ..., i][:, ok] - known[k][ok] for i, k in enumerate(("u_true", "v_true"))
            )
            error = np.hypot(du, dv)
            exx = strain[mine, 0][:, ok_exx] - true_strain[0][ok_exx]
            row = {
                "error_median_px": float(np.median(error)),
                "error_rms_px": float(np.sqrt(np.mean(error**2))),
                "exx_error_rms": float(np.sqrt(np.mean(exx**2))),
            }
            single[label][name] = row
            a, b, c = row.values()
            print(f"{name:20}{a:13.3f}{b:11.3f}{100 * c:13.3f}")
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    text = json.dumps(
        {
            "settings": settings,
            "filters": pipeline.label(),
            "members": ensemble.names,
            "results": results,
            "models": single,
        },
        indent=1,
    )
    (out / "check.json").write_text(text, encoding="utf-8")
    print(f"\nresults in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
