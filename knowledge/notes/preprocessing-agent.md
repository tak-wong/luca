---
title: DIC-aware preprocessing agent (rficlib.prep)
date: 2026-12-16
authors: [Sven Schimek, "Claude Opus 5.5"]
status: active
tags: [preprocessing, dic, agent, synthetic-data, validation, optimisation]
---

# DIC-aware preprocessing agent (`rficlib.prep`)

## Purpose

Choose image preprocessing for a given displacement estimator only where it measurably improves displacement and strain accuracy, and keep "no preprocessing" otherwise.
Accuracy is judged only on synthetic ground truth that resembles the pair under study (a *calibration suite* built from the real reference pattern); real pairs get proxies, which are never reported as accuracies.
No learning is involved (rules plus a budgeted search; no neural network, no LLM), and every run is seeded and reproducible.

## Guarantees (enforced in code and tests)

- Original files are only read. `prep.export` refuses the source directory and its subdirectories and any non-empty directory.
- One intensity mapping per pair or series, inferred from the stored data type; no per-image autoscaling. The only per-image intensity change is the explicit operator `normalize(mode="per_image")`.
- Displacement convention: `ref(x) ≈ cur(x + d)`, Lagrangian on the reference grid, in original px; x = column, y = row, (0, 0) = centre of the top-left pixel. This matches interface 2 of the team proposal.
- Coordinate changes (integer translation registration, robust affine registration, rescaling) are recorded as transforms and composed back, so global translation and deformation stay in the result. There is no generic non-rigid registration; affine registration is excluded when non-affine motion is found.
- "No preprocessing" is always the baseline. A candidate is used only after it passes a held-out validation (see below).
- Provenance in `result.json`: configuration, seeds, software versions, input SHA-256, timings, all trials.
- Every value in reports carries its origin: *measured*, *estimated*, *synthetic ground truth*, *experimental proxy* or *assumed*.

## Architecture

| Module (task spec) | File in `codes/src/rficlib/prep/` | Content |
|---|---|---|
| A data | `data.py` | `ImagePair`, `ImageSequence`, `IntensityMapping`; TIFF (multi-page), BMP/PNG, RGB, `.npy`; data-bar removal; masks; SHA-256 |
| B quality | `quality.py` | noise (Immerkær), noise anisotropy, contrast, SSSIG and predicted error, speckle size, sharpness, blur mismatch, illumination, global and affine motion, scan jitter, fingerprints |
| C operators | `ops.py`, `pipeline.py`, `transforms.py`, `motion.py` | 19 operators (denoise, frequency, intensity, sharpen, mask, spatial), ordering rules, frozen re-use, exact transform composition |
| D agent | `agent.py` | diagnosis rules (`RULES`), calibration suite, decision, application, real-pair proxies, realism check, sequences |
| E optimisation | `optimize.py` | `PipelineEvaluator`, objective `score`, `StagedOptimizer` (Optuna TPE or coordinate search), `validate_on_holdout`, `decide` |
| F evaluation | `evaluation.py`, `estimators.py` | truth metrics (RMSE, bias, p95, strain RMSE, valid fraction, sinusoid recovery, crack jump), proxies; backends `subset_dic` (IC-GN, ZNSSD, affine shape function), `tvl1`, `ilk`, `global`, `dictr` |
| G synthetic | `synthetic.py` | analytic dot pattern, `RealPattern` (spline-sampled real crops), field families, degradations incl. directional noise, seeds per (split, index, stream) |
| H experimental | `agent.py` (`evaluate_real`, `suite_realism`) | forward-backward error, ZNCC, roughness; realism of the calibration suite in proxy terms |
| I reporting | `report.py` | Markdown report, JSON, figures (quality maps, search trace, fields) |
| J runtime | `provenance.py` and per-trial timings | runtime per Mpx enters the selection and an optional constraint |
| Artefacts | `artefacts.py` | check for periodic seams, conditional removal before the pipeline |
| Raw images | `raw_uq.py`, `raw_uq_report.py` | quality and observability before any change ([note](raw-image-uq.md)); separate from the quality analysis of module B, which drives the agent |
| Uncertainty | `uq.py`, `uq_report.py` | bootstrap intervals for the held-out ratios and the image changes ([note](preprocessing-uq.md)); overview of all stages: [uncertainty](uncertainty-overview.md) |
| | `config.py`, `benchmark.py`, `__init__.py` | YAML/JSON configuration, synthetic benchmark, high-level API |

## How the agent decides

0. **Artefacts** (added 2026-12-17): check the pair for periodic seams and remove them only if needed, before everything else ([note](tiff-artefacts.md), [ADR 0006](../decisions/0006-artefact-removal-only-when-needed.md)). For a corrected pair, "original" coordinates below are those of the corrected images. The results further down were made without this step.
1. **Inspect** both images and the pair (`characterize_pair`).
2. **Diagnose** with 13 rules whose thresholds are all in `agent.RULES`. Each finding has a severity (`action`, `warning`, `info`), its evidence and its consequences:
   - candidate operators (noise → smoothing filters; intensity change → `normalize`, `hist_match`, `background`, but only for estimators that are not intensity invariant; blur mismatch → `match_blur`; large speckle → `rescale`; low contrast → `clahe`; impulse noise → `median`);
   - exclusions (small speckle excludes `unsharp` and `rescale`; non-affine motion excludes `register_affine`);
   - rule-based steps: `mask_artifacts` for saturated regions, and for textureless regions only if the mask leaves at least 75 % of the reference grid (otherwise the low contrast-to-noise ratio is global, masking would empty the ROI, and the denoising candidates address it); `register_translation` only for estimators that start from zero when the shift exceeds 70 % of their capture range (`subset_dic` and `dictr` remove the global integer shift themselves);
   - hints for the calibration suite (blur, gain, illumination, correlated noise, cracks).
3. **Calibration suite**: disjoint crops of the real reference (pre-smoothed with σ = 0.7 px) rendered with the measured affine motion plus a 0.3 px sinusoid (detail-preservation check), cracks in every second case if non-affine motion was found. The noise is matched to the measured Immerkær level, the clean render's own contribution is subtracted in quadrature, and the noise is white or directionally correlated with the measured anisotropy. Blur and intensity differences are emulated. Calibration, validation and test splits use disjoint crops and seeds.
4. **Staged search** on the calibration split:
   - Screening, pass 1: the mildest setting of every candidate.
   - Screening, pass 2: the remaining grid values, operators ordered by their pass-1 result; a grid stops when a stronger setting is worse than both the baseline and the operator's best so far.
   - Combinations: the best survivor of each role (smoothing, spatial, intensity, sharpening), filled up to `top_k`, combined in the allowed orders.
   - Refinement: Optuna TPE (seeded) or a deterministic coordinate search.
   - Selection: the simplest pipeline within 2 % of the best; a faster one only if it is at least 30 % faster and not worse than the baseline.
5. **Objective**: J = geometric mean over cases of (RMSE ratio^0.7 × strain-RMSE ratio^0.3) against the baseline; J < 1 is better.
   Constraints: valid fraction drop ≤ 0.02, sinusoid-recovery loss ≤ 0.05, crack-jump error increase ≤ 0.1 px, optional preprocessing time per Mpx.
6. **Decision** on the held-out validation split. All of the following must hold, otherwise the baseline is kept and the reasons are reported:
   - J ≤ 0.97;
   - upper bound of the bootstrap 95 % interval of the error ratio < 1;
   - at least 75 % of the cases improved;
   - no case worse by more than 10 %;
   - constraints satisfied.
7. **Apply** to the real pair (registration first, then masking, then the rest). Proxies are computed for the baseline and the selected pipeline (and for the best rejected candidate, if any); the forward-backward error uses only points that are valid in both directions, like the other proxies. A **realism check** compares the forward-backward error, 1 − ZNCC and the valid fraction of the calibration cases with those of the real pair. It warns if the first two differ by more than a factor of 2 or the real valid fraction is below half the synthetic one. A separate warning flags real pairs on which the estimator is valid at fewer than 50 % of the grid points. Export writes `report.md`, `result.json`, `pipeline.yaml`, `calibrated.json`, `config.yaml`, figures and optional processed images.
8. **Sequences**: calibrate once, apply the frozen pipeline to later frames, and recalibrate only when the image fingerprint (noise, contrast, sharpness, intensity) leaves its tolerance. Fields are measured against the reference, or incrementally with composed (not added) increments.

## Usage

```python
from rficlib import prep
from rficlib.paths import dataset_dir

d = dataset_dir("example")
pair = prep.load_pair(d / "Referenz oben.tif", d / "Test 1634N oben.tif", exclude_rows_from="auto")
result = prep.optimize(pair, "codes/configs/prep_default.yaml")   # full agent run
print(result.explain())                                            # Markdown report
out = prep.export(result, ".cache/prep_runs/my-run")               # never next to the data
field = prep.evaluate(prep.apply(pair, out / "calibrated.json"), estimator="subset_dic")
```

- CLI: `uv run --project codes python codes/scripts/prep_agent.py --dataset example --ref "Referenz oben.tif" --cur "Test 1634N oben.tif"` (about 1 min on a login node with the default configuration; the burned-in data bar is detected and cropped by default, `--data-bar none` keeps it); `--sequence f0.tif f1.tif …` for series.
- Configurations: `codes/configs/prep_default.yaml` (equals the code defaults), `prep_quick.yaml`, `prep_tvl1.yaml`, `prep_dictr.yaml` (GPU).
- Benchmark: `codes/scripts/prep_benchmark.py --quick` (about 5 min) or `sbatch codes/scripts/slurm/prep_benchmark.sbatch` (full, including DICTr; to be submitted by a human).
- Notebooks: `101_prep_quality_operators`, `102_prep_synthetic_validation`, `103_prep_agent_real_pair`, `104_prep_strategies_sequences` (set `RFIC_QUICK=1` on a login node).

## Results (2026-12-16; commands and outputs reproducible with the seeds in the configurations)

### Synthetic benchmark: beneficial versus harmful preprocessing (synthetic ground truth)

`codes/scripts/prep_benchmark.py --quick`: 192 px cases of an analytic 3.5 px dot pattern, 3 calibration / 3 validation / 4 test cases per scenario, budget 20 evaluations, seed 0; subset DIC (21 px subset, 6 px search) and TV-L1 (scikit-image defaults).
J is measured on the test cases, which neither the search nor the decision saw; J < 1 is better.

| scenario | subset DIC: agent choice | J | TV-L1: agent choice | J |
|---|---|---|---|---|
| low noise (σ 2 GL) | none | 1.000 | `gaussian(1.64)` | 0.487 |
| high noise (σ 14 GL) | `gaussian(0.5)` | 0.948 | `tv(2) → gaussian(1.2)` | 0.629 |
| intensity change (gain 1.25, offset 15 GL) | none (ZNSSD is invariant) | 1.000 | `background(24)` | 0.317 |
| blur mismatch (σ 1.2 px on the current image) | `match_blur` | 0.783 | `gaussian(0.8)` | 0.841 |
| crack (σ 8 GL) | none | 1.000 | `tv(2) → gaussian(1.2)` | 0.567 |
| row-correlated noise (σ 10 GL, 0.8 px along x) | none | 1.000 | `gaussian(1.2)` | 0.796 |

- The agent was never worse than no preprocessing on the test cases.
- Against the best of ten fixed manual strategies, chosen in hindsight on the same test cases, it was within +6.8 % in every combination and better in 5 of 12. The worst gap is TV-L1 / blur mismatch, where the budget ran out; there, `gaussian(2.0)` (J 0.594) violates the detail constraint.
- 49 of the 108 fixed-strategy applications were harmful (J > 1.05 or a constraint violated). Examples: `rescale ×2` with subset DIC J = 2.4–2.7 at low noise; `gaussian(2.0)` with subset DIC J = 1.3–1.9; CLAHE and unsharp masking with TV-L1 J = 1.1–1.7.
- Estimator dependence: for subset DIC, smoothing helps only at high noise and only mildly (σ 0.5 px, −5 %), while TV-L1 gains 16–51 % from smoothing in every scenario.
- Results: `.cache/prep_runs/20261216-benchmark_quick/benchmark.{md,json}` (not tracked). The full benchmark (256 px cases, 4/4/6 cases, budget 40, plus DICTr on GPU) is prepared in `codes/scripts/slurm/prep_benchmark.sbatch` and has not been run yet.

### Experimental example pair (`Referenz oben.tif` / `Test 1634N oben.tif`)

The CLI run with `prep_default.yaml` (subset DIC, 31 px subset, 6 px search) took 48 s on a login node; the output is in `.cache/prep_runs/20261216-example_pair/` (not tracked).

**Diagnosis**

| finding | severity | evidence and consequence |
|---|---|---|
| noise | action | local CNR 6.8, predicted random error 0.017 px |
| noise_correlated | warning | anisotropy 1.46 at 1 px, 1.09 at 2 px; emulated as noise correlated along x, 0.63 px |
| intensity_change | info | mean ratio 0.924; irrelevant for ZNSSD |
| saturation | action | 0.46 % of pixels at 0 GL; masked, dilated by 2 px |
| large_speckle | info | 5.35 px, so `rescale` is screened |
| local_motion_range | warning | shift (+14.4, −11.9) px is handled by subset DIC's global initialisation, but about 5.2 px of affine motion relative to it at the image corners comes close to the 6 px search range |
| nonaffine_motion | warning | 45 % of blocks deviate from a global affine fit; cracks in half of the calibration cases |
| scan_jitter | warning | 0.34 px, inconclusive |

**Calibration suite (synthetic ground truth):**
- Baseline RMSE 0.055 px, strain RMSE 8.2e-4.
- Selected `mask_artifacts → lowpass(cutoff 0.483 cycles/px, order 4) → rescale(1.31)`, calibration J 0.905.
- Held-out validation: J 0.942 (displacement ratio 0.931, strain ratio 0.970), bootstrap 95 % interval [0.897, 0.969], 4 of 4 cases improved, so the pipeline was accepted.

**Realism check (proxies, baseline pipeline):**
- Forward-backward error median: real 0.0076 px, calibration cases 0.0108 px (ratio 1.43).
- 1 − ZNCC ratio 1.12; valid fraction real 0.988, synthetic 1.000.
- All are consistent within the factor-2 tolerance. With white noise of the same Immerkær level the ratios were 0.49 and about 0.25: the synthetic cases were far too clean.
- A repeat run with the final code (`.cache/prep_runs/20261216-example_pair-v2/`, 48 s) reproduced the selection, J, interval and proxies exactly.
- The data bar must be cropped (CLI default `--data-bar auto`): a run that included it (2304 instead of 2075 rows) measured σ 3.95 instead of 4.45 GL, got different calibration crops and rejected (J 0.975).

**Real-pair proxies (central 1024 px crop; not accuracies), baseline → selected:**
- Forward-backward error median 0.0076 → 0.0056 px, p95 0.026 → 0.019 px.
- Valid fraction 0.988 → 0.980.
- RMS field difference between the two 0.029 px.

**Re-use:** `prep.apply(pair, "calibrated.json")` reproduces the images.
An earlier run in which subset DIC still received an (unnecessary) integer registration gave field medians of (+14.07, −12.05) px against the global-shift estimate (+14.25, −12.10) px, so the composition back to original coordinates works.

**Sensitivity:** across code revisions of this session with slightly different search paths, the decision for this pair was accepted twice (J 0.938, 0.942) and rejected once (J 0.975 for `lowpass` alone, when the combination stage did not try `rescale`). The gain is real on the synthetic suite but small (about 6 %).

### Experimental BMP pair (`Referenz 2500 oben.bmp` / `Test 78k oben2500.bmp`): a case the suite does not represent

CLI run with `prep_default.yaml` (48 s; `.cache/prep_runs/20261216-example_bmp/`, not tracked).
The notebook 004 evaluation found this pair valid but noisy and blurred, with a crack.

**Diagnosis:**
- Noise: σ 18.5 GL, local CNR 1.7 (TIFF pair: 6.8).
- The current image is blurrier (relative σ 0.40 px).
- Row-band jitter 2.26 px (not emulated, `emulate_scan_jitter` is off by default).
- 10 % of the blocks are non-affine (residual 1.24 px); about 17 px of motion relative to the global shift at the image corners, beyond the 6 px search range.
- `textureless`: masking would have excluded 75 % of the reference grid. Before the fix below, it did, and the estimator returned no valid point at all.

**Calibration and decision (synthetic ground truth):**
- Baseline RMSE 0.113 px, strain RMSE 1.6e-3.
- Selected `gaussian(0.504)`: held-out J 0.908 (displacement 0.909, strain 0.905), bootstrap interval [0.870, 0.946], 4 of 4 cases improved, so it was accepted.
- With `prep_quick.yaml` (notebook 103) the same pair was rejected (J 1.004): the decision for this pair depends on the configuration.

**Realism check: not consistent.**
- Valid fraction 0.039 on the real pair vs 0.833 on the calibration cases.
- FB-error ratio 0.44 and 1 − ZNCC ratio 0.67 (synthetic / real).
- The synthetic cases are much easier than the real images, so the held-out J says little about this pair. The report now states this as a caveat next to the decision.

**Real-pair proxies (central 1024 px crop; not accuracies), baseline → selected:**
- Valid fraction 0.039 → 0.127.
- FB-error median 0.089 → 0.100 px, p95 0.166 → 0.263 px.
- Roughness 0.20/0.18 → 0.32/0.34 px.
- The proxies are mixed: more valid points, but worse consistency on them.

**Why subset DIC fails here** (central 768 px crop, 31 px subsets, proxies):
- Valid at 4 % of the points; the median ZNCC is 0.62, but IC-GN converges at only 6 % of the points (median 40 iterations, the cap).
- Widening the search from 6 to 20 px does not help (valid 0.04 → 0.05).
- Gaussian smoothing does: σ 1 px → 0.62, σ 2 px → 0.91.
- So the noise level (probably together with the row jitter) limits subset DIC on this crop. On the full image, the corner motion also exceeds the search range.

### Measured properties of the example data

- The noise is correlated along the scan lines (x), as shown by the step dependence of the second-difference anisotropy:
  - real reference: 1.46 at 1 px, 1.09 at 2 px, 1.03 at 3 px, 1.00 at 5 px;
  - after Gaussian smoothing (σ 1.5 px): 1.05 at 1 px;
  - lag-1 autocorrelation of the 3 × 3-median residual: +0.39 along rows, −0.18 along columns.

  The texture itself is nearly isotropic. The binning-based correlation index (2.5) was right in this case, but it is also high for clean fine texture, so the agent no longer uses it.
- The global shift between the TIFF images is (+14.4, −11.9) px; affine motion relative to it reaches about 5 px at the image corners.

## Limitations and open questions

- [ ] The calibration suite is the basis of every accuracy claim; its noise model (white or 1-D Gaussian correlation, matched to Immerkær σ and anisotropy) still leaves the synthetic forward-backward error 1.4× above the real one. A proxy-matched noise level is a possible refinement.
- [ ] Four held-out cases make borderline decisions unstable (see above); use `n_validation` of 6–8 for decisions that matter, at about 1.5× runtime.
- [ ] DICTr was not run through the agent in this session (GPU job needed): `codes/configs/prep_dictr.yaml`, SLURM template. Notebook 004 suggests smoothing helps DICTr; the agent should confirm this with its held-out criteria.
- [ ] Subset DIC with `rescale ×2` is strongly biased in the benchmark (J 2.4–2.7 at low noise, where the error is small in absolute terms); the cause (window scaling, interpolation after downsampling) is not investigated.
- [ ] Diagnosis thresholds (`agent.RULES`) are heuristics set on the example pair and synthetic scenarios; the impulse and anisotropy tests were checked on synthetic dots (white, row-correlated, hot pixels) and on the real pair only.
- [ ] TV-L1/ILK capture range (20 px) was measured on 384 px synthetic dot images only.
- [ ] Proxies cannot detect bias or flattened deformation; only the synthetic suite can.
- [ ] Physical units: the pixel size is unknown, so everything is in px.
- [ ] **Open question for the team: should a failed realism check veto acceptance?** At present it only warns (and the report states a caveat next to the decision). On the BMP pair the default configuration accepted `gaussian(0.504)` on synthetic evidence while the realism check failed and the real proxies were mixed. A veto would need the real-pair baseline proxies before the decision (a reordering of `PreprocessingAgent.run`) and changes draft ADR 0005.
- [ ] The BMP pair needs a calibration suite that resembles it: different noise in the two images (18.9 vs 11.6 GL in the notebook 004 log), the measured blur, and row jitter at the measured level. Only then can the agent's decision for it mean something.
- [ ] The textureless and real-validity limits (`textureless_max_excluded` 0.25, `real_valid_fraction` 0.5) are new heuristics, checked on synthetic dots and the BMP pair only.

## Dependencies

Added with `uv add` (approved by the user on 2026-12-16): scipy, scikit-image, tifffile, PyWavelets, optuna.
PyYAML (configuration files) is installed as a dependency of optuna and is not declared directly; declare it with `uv add --project codes pyyaml` if optuna is ever removed.
