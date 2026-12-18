"""Module I: reports of the preprocessing agent (Markdown, JSON export, figures).

Every number in a report carries its origin:

- *measured*: computed directly from the images (statistics, spectra);
- *estimated*: model-based estimates from the images (noise, speckle size, global motion);
- *synthetic ground truth*: errors against exact ground truth on synthetic cases;
- *experimental proxy*: ground-truth-free indicators on real pairs (never an accuracy);
- *assumed*: configuration values and thresholds.

Figures use fixed, shared colour scales within a figure (e.g. one symmetric range for both
displacement components of both pipelines) so that panels can be compared directly.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from rficlib.prep.data import jsonable

if TYPE_CHECKING:  # pragma: no cover
    from rficlib.prep.agent import AgentResult


def _f(x: Any, nd: int = 3) -> str:
    """Format a number for tables (``-`` for missing, ``inf``/``nan`` spelled out)."""
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(v):
        return str(v)
    if v != 0 and (abs(v) < 10 ** (-nd) or abs(v) >= 1e5):
        return f"{v:.{nd}g}"
    return f"{v:.{nd}f}"


def _table(header: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += [
        "| " + " | ".join(_f(c) if not isinstance(c, str) else c for c in r) + " |" for r in rows
    ]
    return "\n".join(out)


def explain_markdown(result: AgentResult, top_n: int = 10) -> str:
    """Human-readable report of an :class:`~rficlib.prep.agent.AgentResult`."""
    r = result
    q = r.quality
    lines: list[str] = ["# RFIC preprocessing agent report", ""]
    est = r.provenance["estimator"]
    lines += [
        f"- Reference: `{r.pair['ref']['identifier']}`; current: `{r.pair['cur']['identifier']}`; "
        f"shape {r.pair['shape'][1]} x {r.pair['shape'][0]} px (width x height).",
        f"- Intensity mapping (shared by both images): {r.pair['intensity']}.",
        f"- Displacement estimator the preprocessing was optimised for: `{est['name']}` "
        f"{est['params']}.",
        f"- Created {r.provenance['created']} with {r.provenance['generator']}.",
        "",
        "## Outcome",
        "",
    ]
    if r.artefacts_removed:
        lines += [
            "**Artefacts (periodic seams) were removed from both images first.** Displacements and "
            "positions refer to the corrected images, not to the raw ones "
            f"(`rficlib.prep.to_raw_points` converts positions). {r.artefacts.explain()}",
            "",
        ]
    if r.is_identity:
        lines.append(
            "**No image preprocessing selected** (identity). This is a valid result: no candidate "
            "improved "
            "the displacement error consistently on held-out synthetic cases."
        )
    else:
        lines.append(f"**Selected pipeline:** `{r.final.label()}`.")
    rule_steps = [s.label() for s in [*r.diagnosis.prefix, *r.diagnosis.roi_steps]]
    if rule_steps:
        lines.append(
            "Rule-based steps (from the diagnosis, not from the search): "
            f"{', '.join(f'`{s}`' for s in rule_steps)}."
        )
    lines += [
        "",
        "Decision on held-out synthetic cases: "
        + ("accepted" if r.decision["accept"] else "not accepted")
        + " ("
        + "; ".join(r.decision["reasons"])
        + ").",
        "",
    ]
    # caveats that limit what the decision says about this pair (proxies; details in section 3)
    for c in r.caveats():
        lines += [f"**Caveat:** {c}", ""]

    # 1 quality
    lines += ["## 1. Image properties", ""]
    rows = []

    def add(name: str, kind: str, key: tuple[str, ...], unit: str = "") -> None:
        vals = []
        for sec in (q.ref, q.cur):
            v: Any = sec
            for k in key:
                v = v.get(k, None) if isinstance(v, dict) else None
            vals.append(v)
        rows.append([name, kind, _f(vals[0]), _f(vals[1]), unit])

    add("noise sigma (Immerkaer)", "estimated", ("noise", "sigma"), "GL")
    add("texture SNR (global, sqrt(var - noise^2) / noise)", "estimated", ("contrast", "snr"))
    add("local std (median, 31 px)", "measured", ("contrast", "local_std_median"), "GL")
    add("RMS contrast", "measured", ("contrast", "rms_contrast"))
    add("mean intensity gradient", "measured", ("sharpness", "mig"), "GL/px")
    add("speckle size (autocorrelation)", "estimated", ("speckle", "size_px"), "px")
    add(
        "predicted random error (31 px subset)",
        "estimated",
        ("texture", "predicted_error_median_px"),
        "px",
    )
    add("pixels at nominal minimum", "measured", ("intensity", "frac_at_nominal_min"))
    add("pixels at nominal maximum", "measured", ("intensity", "frac_at_nominal_max"))
    add("background variation (std/mean)", "estimated", ("illumination", "rel_std"))
    lines += [_table(["property", "origin", "reference", "current", "unit"], rows), ""]
    pr = q.pair
    aff = pr.get("affine", {})
    lines += [
        f"- Global shift (estimated, image motion; drift and specimen motion not separated): "
        f"({_f(pr['translation']['dx_px'], 2)}, {_f(pr['translation']['dy_px'], 2)}) px.",
        f"- Robust affine fit to {int(aff.get('n_blocks', 0))} blocks (estimated): exx "
        f"{_f(aff.get('exx'), 5)}, "
        f"eyy {_f(aff.get('eyy'), 5)}, exy {_f(aff.get('exy'), 5)}, rotation "
        f"{_f(aff.get('rotation_mrad'), 3)} mrad, "
        f"{int(aff.get('n_rejected', 0))} blocks rejected.",
        "- Relative blur (estimated, > 0: current blurrier): "
        f"{_f(pr['blur']['relative_blur_sigma_px'], 2)} px.",
        "- Intensity ratio current/reference (measured): mean "
        f"{_f(pr['intensity_change']['mean_ratio'])}, "
        f"std {_f(pr['intensity_change']['std_ratio'])}.",
        "",
    ]

    # 2 diagnosis
    lines += ["## 2. Diagnosis (rule-based; thresholds in `RULES`)", ""]
    for f in r.diagnosis.findings:
        lines.append(f"- **{f.severity.upper()}** `{f.code}`: {f.message}")
    lines += [
        "",
        f"Candidates screened: {', '.join(r.diagnosis.candidates) or 'none'} (identity is always "
        "the "
        f"baseline). Excluded: {', '.join(r.diagnosis.excluded) or 'none'}.",
        "",
    ]

    # 3 suite
    info = r.suite.info
    pattern_text = "analytic dots"
    if info["pattern"] == "real":
        pattern_text = "crops of the real reference image"
    lines += [
        "## 3. Calibration suite (synthetic, exact ground truth)",
        "",
        f"- Pattern: {info['pattern']} ({pattern_text}), "
        f"{info['crop_px']} px cases; {len(r.suite.calibration)} calibration, "
        f"{len(r.suite.validation)} validation, "
        f"{len(r.suite.test)} test cases.",
        f"- Field model: {info['field_model']['kind']}; sinusoid amplitude "
        f"{info['field_model']['sine_amplitude_px']} px, "
        f"wavelength {info['field_model']['sine_wavelength_px']} px.",
        "- Degradation: noise matched to the measured texture SNR (real noise sigma "
        f"{_f(info['degradation']['noise_sigma_real_gl'], 2)} GL), "
        f"blur ref/cur {info['degradation']['blur_ref_px']}/{info['degradation']['blur_cur_px']} "
        f"px, gain {_f(info['degradation']['gain_cur'])}, "
        f"jitter {_f(info['degradation']['jitter_sigma_px'], 2)} px.",
    ]
    nm = info["degradation"].get("noise_model") or {}
    if nm.get("kind", "white") != "white":
        lines.append(
            f"- Noise model: {nm['kind']}, correlation {_f(max(nm['corr_xy_px']), 3)} px, chosen "
            f"so that the second-difference anisotropy matches the measurement "
            f"({_f(nm['anisotropy_achieved'], 2)} synthetic vs "
            f"{_f(nm['anisotropy_target'], 2)} real); noise sigma of the cases "
            f"{_f(r.suite.calibration[0].meta.get('noise_sigma_case_gl'), 2)} GL (the Immerkaer "
            f"estimator sees {_f(nm['immerkaer_bias'], 2)} of correlated noise)."
        )
    lines += [f"- Note: {n}" for n in info.get("notes", [])]
    rl = info.get("realism")
    if rl:
        lines += [
            "",
            "Realism check (ground-truth-free proxies with the baseline pipeline; not an "
            "accuracy):",
            "",
            _table(
                ["", "valid fraction", "FB error median (px)", "FB error p95 (px)", "ZNCC median"],
                [
                    [
                        "real pair",
                        _f(rl["real"].get("valid_fraction"), 3),
                        _f(rl["real"]["fb_error_median_px"], 4),
                        _f(rl["real"]["fb_error_p95_px"], 4),
                        _f(rl["real"]["zncc_median"], 4),
                    ],
                    [
                        f"calibration cases (mean of {rl['suite']['n_cases']})",
                        _f(rl["suite"].get("valid_fraction"), 3),
                        _f(rl["suite"]["fb_error_median_px"], 4),
                        _f(rl["suite"]["fb_error_p95_px"], 4),
                        _f(rl["suite"]["zncc_median"], 4),
                    ],
                ],
            ),
            "",
            f"Ratios: FB error {_f(rl['fb_median_ratio'], 2)} and 1 - ZNCC "
            f"{_f(rl['zncc_gap_ratio'], 2)} (synthetic / real; nan = no valid real point), valid "
            f"fraction {_f(rl.get('valid_fraction_ratio'), 2)} (real / synthetic) -> "
            + (
                "not assessable: no proxy could be computed on the real pair; whether the "
                "synthetic cases resemble the real images is unknown."
                if not rl.get("available", True)
                else f"consistent (within a factor {_f(rl['tolerance'], 1)})."
                if rl["consistent"]
                else f"NOT consistent (outside a factor {_f(rl['tolerance'], 1)} or not "
                "computable); the optimisation result may not transfer to the real pair."
            ),
        ]
    lines.append("")

    # 4 optimisation
    lines += ["## 4. Optimisation (calibration split; synthetic ground truth)", ""]
    opt = r.optimization
    if opt is None:
        lines += ["Manual override: no search was run.", ""]
    else:
        b = opt.baseline.score
        lines += [
            f"Baseline `{opt.baseline.pipeline.label()}`: displacement RMSE "
            f"{_f(b['rmse_mean_px'], 4)} px, strain RMSE "
            f"{_f(b['strain_rmse_mean'], 6)}, valid fraction {_f(b['valid_fraction_mean'])}.",
            "Objective J = geometric mean of (RMSE "
            f"ratio^{r.provenance['config']['objective']['w_disp']} x strain-RMSE ratio^"
            f"{r.provenance['config']['objective']['w_strain']}) against the baseline; J < 1 is "
            "better.",
            "",
        ]
        best = sorted(opt.trials, key=lambda t: (not t.feasible, t.objective))[:top_n]
        rows = [
            [
                str(t.trial_id),
                t.stage,
                f"`{t.pipeline.label()}`",
                t.objective,
                t.score.get("disp_ratio"),
                t.score.get("strain_ratio"),
                t.feasible,
                t.score.get("total_s_per_mpx"),
                "; ".join(t.score.get("violations", [])),
            ]
            for t in best
        ]
        lines += [
            _table(
                [
                    "trial",
                    "stage",
                    "pipeline",
                    "J",
                    "disp. ratio",
                    "strain ratio",
                    "feasible",
                    "s/Mpx",
                    "constraint violations",
                ],
                rows,
            ),
            "",
        ]
        if opt.rejected:
            lines.append("Rejected in screening:")
            lines += [f"- `{k}`: {v}" for k, v in opt.rejected.items()]
            lines.append("")
        lines += [
            f"Best: `{opt.best.pipeline.label()}` (J = {_f(opt.best.objective)}); selected "
            "(runtime- and "
            f"complexity-aware): `{opt.selected.pipeline.label()}` (J = "
            f"{_f(opt.selected.objective)}). "
            f"{len(opt.trials)} pipelines evaluated in {_f(opt.seconds, 1)} s. {opt.budget_note}",
            "",
        ]

    # 5 validation
    v = r.validation
    s = v["score"]
    lines += [
        "## 5. Held-out validation (validation split; synthetic ground truth)",
        "",
        f"Candidate `{v['candidate']['label']}` vs baseline `{v['baseline']['label']}` on "
        f"{v['n_cases']} cases never "
        "used in the search:",
        "",
        _table(
            [
                "J",
                "disp. ratio",
                "95 % CI (bootstrap)",
                "strain ratio",
                "cases improved",
                "sign test p",
            ],
            [
                [
                    s["objective"],
                    s.get("disp_ratio"),
                    f"[{_f(v['disp_ratio_ci95'][0])}, {_f(v['disp_ratio_ci95'][1])}]",
                    s.get("strain_ratio"),
                    v["fraction_improved"],
                    v["sign_test_p"],
                ]
            ],
        ),
        "",
    ]
    if r.test is not None:
        t = r.test
        lines += [
            f"Test split ({t['n_cases']} cases, untouched by search and decision): J = "
            f"{_f(t['score']['objective'])}, "
            f"displacement ratio {_f(t['score'].get('disp_ratio'))}, CI "
            f"[{_f(t['disp_ratio_ci95'][0])}, "
            f"{_f(t['disp_ratio_ci95'][1])}].",
            "",
        ]

    # 6 real proxies
    lines += ["## 6. Real pair: ground-truth-free proxies (not an accuracy)", ""]
    if r.real is None:
        lines += ["Not computed.", ""]
    else:
        rows = []
        for k, pm in r.real.proxies.items():
            rows.append(
                [
                    k,
                    f"`{r.real.pipelines[k].label()}`",
                    pm["valid_fraction"],
                    pm["zncc_original_median"],
                    pm.get("fb_error_median_px"),
                    pm.get("fb_error_p95_px"),
                    pm["roughness_u_px"],
                    pm["roughness_v_px"],
                    pm["estimate_s"],
                ]
            )
        lines += [
            f"Central crop {r.real.crop['shape'][1]} x {r.real.crop['shape'][0]} px, grid step "
            f"{r.real.crop['grid_step_px']} px. "
            "No ground truth exists for this pair: ZNCC is computed on the original images (same "
            "fixed smoothing for "
            "all pipelines), the forward-backward error is insensitive to errors common to both "
            "directions (such as "
            "flattened deformation), and roughness includes real deformation.",
            "",
            _table(
                [
                    "",
                    "pipeline",
                    "valid fraction",
                    "ZNCC median",
                    "FB error median (px)",
                    "FB error p95 (px)",
                    "roughness u (px)",
                    "roughness v (px)",
                    "estimate (s)",
                ],
                rows,
            ),
            "",
        ]
        rd = r.real.to_dict()
        if "field_difference_rms_px" in rd:
            lines += [
                "RMS difference between the two measured fields: "
                f"{_f(rd['field_difference_rms_px'], 4)} px "
                "(a difference, not an error).",
                "",
            ]

    # 7 uncertainty
    lines += ["## 7. Uncertainty of the preprocessing", ""]
    if r.uq is None:
        lines += ["Not computed.", ""]
    else:
        from rficlib.prep.uq_report import uq_markdown

        lines.append(uq_markdown(r.uq))

    # 8 provenance
    lines += ["## 8. Provenance", ""]
    sw = r.provenance["software"]
    lines += [
        f"- Software: {json.dumps(sw.get('packages', sw))}",
        f"- Git commit: {sw.get('git_commit')}",
        f"- Seeds: {r.provenance['seeds']}",
        "- Timings (s): "
        f"{json.dumps({k: round(x, 2) for k, x in r.provenance['timings_s'].items()})}",
        "",
    ]
    if r.warnings:
        lines += ["Warnings:", ""] + [f"- {w}" for w in r.warnings] + [""]
    lines += [
        "## Limitations",
        "",
        "- Accuracy statements come from synthetic cases built to resemble this pair; they are "
        "calibration evidence, "
        "not an experimental validation.",
        "- The synthetic noise model is additive Gaussian (white) with the measured strength; real "
        "SEM noise may be "
        "signal dependent or correlated.",
        "- The selection is specific to the estimator above; another estimator may need different "
        "preprocessing.",
        "",
    ]
    return "\n".join(lines)


def check_output_dir(
    directory: str | Path, images: Sequence[str | None], keep_out: Sequence[str | Path] = ()
) -> None:
    """Refuse directories that hold files or lie beside the original images.

    Parameters
    ----------
    directory : str or Path
        Planned output directory.
    images : sequence of str
        Paths of the original images; ``None`` for images without a file.
    keep_out : sequence of path
        Further directories that must not be written to.
    """
    directory = Path(directory)
    d = directory.resolve()
    for s in images:
        src_dir = Path(s).resolve().parent if s else None
        if src_dir is not None and d.is_relative_to(src_dir):
            raise ValueError(
                f"refusing to write results into the directory of the original images ({src_dir})."
            )
    for folder in keep_out:
        if d.is_relative_to(Path(folder).resolve()):
            raise ValueError(f"refusing to write results into {folder}.")
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"{directory} exists and is not empty; choose a new directory.")


def _check_output_dir(directory: Path, result: AgentResult) -> None:
    check_output_dir(directory, [result.pair[k].get("path") for k in ("ref", "cur")])


def save_result(
    result: AgentResult, directory: str | Path, images: bool = True, figures: bool = True
) -> Path:
    """Write a result to a new (or empty) directory; never next to the original images.

    Files: ``result.json`` (machine-readable), ``report.md`` (human-readable),
    ``pipeline.yaml`` (final pipeline), ``calibrated.json`` (for re-use on later frames),
    ``config.yaml`` and, with ``images=True``, ``processed_ref.tif``/``processed_cur.tif``
    (float32, processed coordinates), ``roi_mask.tif`` and ``transform.json`` (mapping from
    processed to original coordinates; if artefacts were removed, "original" is the corrected
    image and the entry ``artefacts`` describes the correction); with ``figures=True`` the PNG
    figures of :func:`save_figures`. The folder ``uq/`` holds the uncertainty analysis, if it was
    made (:func:`rficlib.prep.uq_report.save_uq`).
    """
    directory = Path(directory)
    _check_output_dir(directory, result)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "result.json").write_text(json.dumps(result.to_dict(), indent=1))
    (directory / "report.md").write_text(result.explain())
    result.final.save(directory / "pipeline.yaml")
    result.calibrated.save(directory / "calibrated.json")
    import yaml

    (directory / "config.yaml").write_text(
        yaml.safe_dump(result.provenance["config"], sort_keys=False)
    )
    if images:
        import tifffile

        p = result.processed
        tifffile.imwrite(directory / "processed_ref.tif", p.ref.astype(np.float32))
        tifffile.imwrite(directory / "processed_cur.tif", p.cur.astype(np.float32))
        if p.mask is not None:
            tifffile.imwrite(directory / "roi_mask.tif", p.mask.astype(np.uint8))
        mapping = p.transform.to_dict()
        if result.artefacts_removed:
            mapping["artefacts"] = p.source.metadata["artefacts"]
        (directory / "transform.json").write_text(json.dumps(jsonable(mapping), indent=1))
    if figures:
        save_figures(result, directory)
    if result.uq is not None:
        from rficlib.prep.uq_report import save_uq

        save_uq(result.uq, directory / "uq", figures=figures)
    return directory


# --------------------------------------------------------------------------------------------
# Figures (static, light surface; colour roles from the dataviz reference palette)
# --------------------------------------------------------------------------------------------

INK = "#191919"  # primary text
INK2 = "#666666"  # secondary text: ticks, axis titles, legends
GRID = "#e7e7e7"  # hairline grid
AXIS = "#c2c2c2"  # baseline / axis
SURFACE = "#ffffff"
#: Categorical slots 1-3 (the only ones that stay distinguishable in scatter plots).
SERIES = ("#257de0", "#f47230", "#00b894")
#: Sequential (magnitude): one hue, light to dark.
SEQUENTIAL = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
#: Diverging (signed values): blue and red arms with equal steps around a neutral gray.
DIVERGING = ("#0e3d7e", "#257de0", "#efefef", "#ec4647", "#a8282a")


def colormaps():
    """Sequential (magnitude) and diverging (signed) colormaps of the RFIC figures."""
    from matplotlib.colors import LinearSegmentedColormap

    seq = LinearSegmentedColormap.from_list("rfic_seq", SEQUENTIAL).with_extremes(bad=SURFACE)
    div = LinearSegmentedColormap.from_list("rfic_div", DIVERGING).with_extremes(bad=SURFACE)
    return seq, div


LOG_TICK_CANDIDATES = (
    0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0,
    20.0,
)  # fmt: skip


def log_ticks(lo: float, hi: float, n: int = 9) -> list[float]:
    """Readable ticks for a log axis of ratios between ``lo`` and ``hi``.

    1 first (if inside), then candidates in order of closeness to 1, at least ``span / n``
    apart in log; if the range extends below 1 but no tick does, the candidate closest to ``lo``
    is added so that improvements stay readable.
    """
    span = math.log(hi) - math.log(lo)
    ticks = [1.0] if lo <= 1.0 <= hi else []
    inside = [c for c in LOG_TICK_CANDIDATES if lo <= c <= hi]
    for c in sorted(inside, key=lambda c: abs(math.log(c))):
        if all(abs(math.log(c / t)) >= span / n for t in ticks):
            ticks.append(c)
    if lo < 1.0 and min(ticks, default=1.0) >= 1.0:
        below = [c for c in inside if c < 1.0 and abs(math.log(c)) >= span / 20]
        if below:
            ticks.append(min(below, key=lambda c: abs(c - lo)))
    return sorted(ticks)


def set_log_ticks(axis, lo: float, hi: float, n: int = 9) -> None:
    """Apply :func:`log_ticks` to a matplotlib axis (plain number labels, no minor ticks)."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    axis.set_major_locator(FixedLocator(log_ticks(lo, hi, n)))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_locator(NullLocator())


def style_axes(ax, grid: bool = True) -> None:
    """Recessive axes: no top/right spines, grey ticks and labels, hairline grid."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=8, width=0.6, length=3)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    ax.title.set_color(INK)
    if grid:
        ax.grid(True, color=GRID, linewidth=0.6, linestyle="-")
        ax.set_axisbelow(True)


def _map_axes(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(AXIS)
        s.set_linewidth(0.6)
    ax.title.set_color(INK)


def _colorbar(fig, im, ax, label: str) -> None:
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_edgecolor(AXIS)
    cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(colors=INK2, labelsize=7, width=0.6, length=2)
    cb.set_label(label, color=INK2, fontsize=8)


def plot_quality_maps(report, which: str = "ref"):
    """Tile maps of local noise, local texture SNR and predicted random error (one image).

    Each panel shows a different quantity with its own labelled colour bar (sequential ramp);
    values are estimates per 128 px tile.
    """
    from matplotlib.figure import Figure

    maps = report.maps[which]["local"]
    seq, _ = colormaps()
    fig = Figure(figsize=(11, 3.4), layout="constrained", facecolor=SURFACE)
    axes = fig.subplots(1, 3)
    panels = (
        ("noise", "Local noise sigma (estimated)", "GL"),
        ("snr", "Local texture SNR (estimated)", "ratio (unitless)"),
        ("predicted_error_px", "Predicted random error, 31 px subset", "px"),
    )
    tile = report.settings.get("tile_px", 128)
    ny, nx = maps["noise"].shape
    extent = (-0.5, nx * tile - 0.5, ny * tile - 0.5, -0.5)  # image px, origin top left
    for ax, (key, title, unit) in zip(axes, panels, strict=True):
        data = np.where(np.isfinite(maps[key]), maps[key], np.nan)
        im = ax.imshow(data, cmap=seq, extent=extent, interpolation="nearest")
        ax.set_title(title, fontsize=9, loc="left")
        _map_axes(ax)
        _colorbar(fig, im, ax, unit)
    fig.suptitle(
        f"Quality maps of the {'reference' if which == 'ref' else 'current'} image (per 128 px "
        "tile)",
        color=INK,
        fontsize=10,
        x=0.01,
        ha="left",
    )
    return fig


def plot_optimization(opt, validation: dict[str, Any] | None = None):
    """Objective of every evaluated pipeline (left) and held-out per-case ratios (right).

    Left: J (log scale) per trial in evaluation order, colour = search stage, filled =
    feasible, hollow = violates a constraint, ring = best on the calibration cases (it is used
    only if it also passes the held-out decision); the line J = 1 is the baseline.
    Right: per-case displacement-error ratio of the candidate on held-out cases (synthetic
    ground truth) with the bootstrap 95 % interval of the mean ratio.
    """
    import textwrap

    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(11, 4.0), layout="constrained", facecolor=SURFACE)
    ax, ax2 = fig.subplots(1, 2, width_ratios=[2.0, 1.0])
    n_prefix = opt.baseline.pipeline.n_steps
    stages = ("screening", "combination", "refinement")
    finite = [t for t in opt.trials if np.isfinite(t.objective)]
    for color, stage in zip(SERIES, stages, strict=True):
        for feas in (True, False):
            sel = [t for t in finite if t.stage == stage and t.feasible == feas]
            if sel:
                ax.scatter(
                    [t.trial_id for t in sel],
                    [t.objective for t in sel],
                    s=40,
                    linewidths=1.5,
                    facecolors=color if feas else SURFACE,
                    edgecolors=color if not feas else SURFACE,
                    zorder=3,
                )
    ax.axhline(1.0, color=INK2, linewidth=1.0, zorder=2)
    chosen = opt.selected
    if chosen.trial_id != opt.baseline.trial_id and np.isfinite(chosen.objective):
        ax.scatter(
            [chosen.trial_id],
            [chosen.objective],
            s=150,
            facecolors="none",
            edgecolors=INK,
            linewidths=1.2,
            zorder=4,
        )
    ys = [t.objective for t in finite] + [1.0]
    lo, hi = min(ys), max(ys)
    ax.set_yscale("log")
    ax.set_ylim(lo / 1.03, hi * 1.25)
    set_log_ticks(ax.yaxis, lo / 1.03, hi * 1.25)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("trial (evaluation order)")
    ax.set_ylabel("objective J vs. baseline (log scale; < 1 is better)")
    title = ["Search on calibration cases (synthetic ground truth)"]
    if n_prefix:
        title.append(f"every pipeline starts with {opt.baseline.pipeline.label()}")
    if chosen.trial_id != opt.baseline.trial_id and np.isfinite(chosen.objective):
        title += textwrap.wrap(
            f"ring = best on calibration: {_pipeline_label(chosen.pipeline, n_prefix)} "
            f"(J = {chosen.objective:.3f}; used only if accepted on held-out cases)",
            95,
        )
    ax.set_title("\n".join(title), fontsize=9, loc="left")
    style_axes(ax)
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=6,
            markerfacecolor=c,
            markeredgecolor=c,
            label=s,
        )
        for c, s in zip(SERIES, stages, strict=True)
    ]
    handles += [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=6,
            markerfacecolor=SURFACE,
            markeredgecolor=INK2,
            label="hollow: constraint violated",
        ),
        Line2D([], [], color=INK2, linewidth=1.0, label="no preprocessing, J = 1"),
    ]
    leg = ax.legend(handles=handles, fontsize=7, frameon=False, loc="best")
    for text in leg.get_texts():
        text.set_color(INK2)
    if validation is not None:
        ratios = np.asarray(validation["case_ratios"], dtype=float)
        ids = [c["case_id"].split("-")[-1] for c in validation["candidate_cases"]]
        y = np.arange(len(ratios))
        lo_ci, hi_ci = validation["disp_ratio_ci95"]
        if np.isfinite(lo_ci) and np.isfinite(hi_ci):
            ax2.axvspan(lo_ci, hi_ci, color=SEQUENTIAL[0], zorder=1, linewidth=0)
        ax2.scatter(ratios, y, s=40, color=SERIES[0], zorder=3)
        ax2.axvline(1.0, color=INK2, linewidth=1.0)
        ax2.set_yticks(y, [f"case {i}" for i in ids])
        ax2.set_ylim(-0.6, len(ratios) - 0.4)
        ax2.set_xlabel("RMSE ratio (candidate / baseline)")
        ax2.set_title("Held-out cases; band: 95 % CI of the mean", fontsize=9, loc="left")
        style_axes(ax2)
        ax2.grid(False, axis="y")
    else:
        ax2.set_axis_off()
    return fig


def _pipeline_label(pipeline, skip: int = 0) -> str:
    """Label of a pipeline without its first ``skip`` steps (e.g. a common prefix)."""
    steps = pipeline.steps[skip:]
    return " -> ".join(s.label() for s in steps) if steps else "identity"


def plot_fields(real, keys: tuple[str, ...] | None = None, difference: bool = True):
    """Measured displacement on the real pair for several pipelines (no ground truth).

    Panels show the deviation from the median displacement (global translation removed for
    display only) so that the deformation is visible; all deviation panels share one symmetric
    colour range. An optional last row shows the difference of the last pipeline from the
    first one with its own symmetric range.
    """
    from matplotlib.figure import Figure

    _, div = colormaps()
    keys = keys or tuple(real.fields)
    fields = [real.fields[k] for k in keys]
    devs = []
    for m in fields:
        u, v = m.masked()
        devs.append((u - np.nanmedian(u), v - np.nanmedian(v)))
    vals = np.concatenate([np.abs(d[np.isfinite(d)]) for pair in devs for d in pair])
    lim = float(np.percentile(vals, 99)) if vals.size else 1.0
    rows = len(keys) + (1 if difference and len(keys) > 1 else 0)
    fig = Figure(figsize=(9, 3.2 * rows), layout="constrained", facecolor=SURFACE)
    axes = np.atleast_2d(fig.subplots(rows, 2))
    g = fields[0].grid
    sp = g.spacing_px
    extent = (g.xs[0] - sp / 2, g.xs[-1] + sp / 2, g.ys[-1] + sp / 2, g.ys[0] - sp / 2)
    for r, (k, (du, dv)) in enumerate(zip(keys, devs, strict=True)):
        for c, (d, comp) in enumerate(((du, "u"), (dv, "v"))):
            ax = axes[r, c]
            im = ax.imshow(d, cmap=div, vmin=-lim, vmax=lim, extent=extent, interpolation="nearest")
            ax.set_title(f"{k}: {comp} - median({comp})", fontsize=9, loc="left")
            _map_axes(ax)
        _colorbar(fig, im, axes[r, :].tolist(), "px (shared range)")
    if rows > len(keys):
        (u0, v0), (u1, v1) = fields[0].masked(), fields[-1].masked()
        diffs = (u1 - u0, v1 - v0)
        dv = np.concatenate([np.abs(d[np.isfinite(d)]) for d in diffs])
        dlim = float(np.percentile(dv, 99)) if dv.size else 1.0
        for c, (d, comp) in enumerate(zip(diffs, ("u", "v"), strict=True)):
            ax = axes[-1, c]
            im = ax.imshow(
                d, cmap=div, vmin=-dlim, vmax=dlim, extent=extent, interpolation="nearest"
            )
            ax.set_title(
                f"{keys[-1]} - {keys[0]}: {comp} (difference, not error)", fontsize=9, loc="left"
            )
            _map_axes(ax)
        _colorbar(fig, im, axes[-1, :].tolist(), "px (own range)")
    fig.suptitle(
        "Real pair, measured displacement (experimental; no ground truth). White: no valid point.",
        color=INK,
        fontsize=10,
        x=0.01,
        ha="left",
    )
    return fig


def save_figures(result: AgentResult, directory: str | Path, dpi: int = 150) -> list[Path]:
    """Write ``quality_ref.png``, ``optimization.png`` and ``fields.png`` (if available)."""
    directory = Path(directory)
    out = []
    figs = [("quality_ref.png", plot_quality_maps(result.quality, "ref"))]
    if result.optimization is not None:
        figs.append(("optimization.png", plot_optimization(result.optimization, result.validation)))
    if result.real is not None:
        figs.append(("fields.png", plot_fields(result.real)))
    for name, fig in figs:
        path = directory / name
        fig.savefig(path, dpi=dpi, facecolor=SURFACE)
        out.append(path)
    return out
