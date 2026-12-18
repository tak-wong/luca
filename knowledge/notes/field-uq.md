---
title: Displacement and strain uncertainty (rficlib.field_uq)
date: 2026-12-17
authors: ["Claude Opus 5.5 (Claude Code)"]
status: active
tags: [uncertainty, strain, displacement, ensemble, noise, how-to]
---

# Displacement and strain uncertainty (`rficlib.field_uq`)

Stage 4 of the [uncertainty stages](uncertainty-overview.md).
Scientific question: **how does uncertainty propagate into the scientific measurements?**
Principal output: a standard deviation for u, v, exx, eyy and exy at every pixel.
Why it is built this way: [ADR 0008](../decisions/0008-field-uncertainty-by-repeating-the-workflow.md).

**Status: the code is tested, the final numbers are missing.** Joint results below are preliminary CPU runs on small crops. The overall test needs a GPU: `bash codes/scripts/run_overall_uq.sh`.

## Method

1. Produce many complete displacement fields of the same pair ("realizations").
2. Compute the strain of **every** field with the same plane fit (31 px window).
3. Take mean, standard deviation and 2.5/97.5 % quantiles over the fields.

Because each field is differentiated as a whole, a constant offset between two models gives no strain uncertainty, while pixel-wise noise gives a large one.

| Level | What is varied | Count |
|---|---|---|
| raw images | detector noise with the measured strength and direction, independent in both images | `--draws` |
| preprocessing | nothing; recorded seam correction and filters are applied again | 1 |
| AI | the models of the ensemble | 6 |

- **Models only** (folder `field_uq/`): uses the fields that exist already. On by default in `run_rfic.py`.
- **Joint** (folder `field_uq_joint/`): with `--draws N`; runs every model N + 1 times.
- The pass without added noise fixes the global shift and the speckle size for all draws. Otherwise the added noise makes the speckle look smaller and changes the automatic scale of DICTr (1.24 → 1.15 on the TIFF speckle crop), which a repeated recording would not do.
- A pixel counts only if every field has a value there. A strain value needs a complete window.

## Usage

```bash
# everything, both example pairs, GPU
bash codes/scripts/run_overall_uq.sh

# one pair, complete workflow
uv run --project codes python codes/scripts/run_rfic.py <reference> <deformed> --draws 10

# saved run of run_rfic.py or prep_agent.py: no new search for filters
uv run --project codes python codes/scripts/field_uq.py --run <run> --draws 10

# existing fields: no inference
uv run --project codes python codes/scripts/field_uq.py --fields <run>/fields.npz
```

Own callbacks: `rficlib.field_uq.collect_nested(raw_draw, preprocess_draw, predict_draw, counts=(10, 1, 6), …)`, then `propagate(np.load(path, mmap_mode="r"))`.

| File | Content |
|---|---|
| `report.md`, `field_uq.json` | numbers, sources, noise, limits |
| `displacement.png`, `strain.png` | mean, standard deviation, part from image noise alone |
| `maps.npz` | all maps in full resolution |
| `joint_samples.npy` | all fields, (draws, 1, models, rows, columns, 2); 3 GB for 10 draws on the full TIFF |

For 10 draws on the full TIFF the statistics alone take about 7 min on the CPU (6.3 GB memory, measured with random fields), in addition to the inference.

## Results

### Full images, models only (no noise drawn)

Existing fields of 2026-12-16 and 2026-12-17; members dictr-v2s, dictr-v1, raft-large, raft-large-ct, searaft-spring-s, searaft-spring-m. Median (95 % of the area below):

| | TIFF pair | BMP pair |
|---|---|---|
| u (px) | 0.079 (0.247) | 0.332 (1.021) |
| v (px) | 0.075 (0.200) | 0.376 (1.185) |
| exx (% strain) | 0.31 (1.10) | 1.40 (3.97) |
| eyy (% strain) | 0.24 (0.78) | 1.52 (4.64) |
| exy (% strain) | 0.15 (0.45) | 1.07 (3.14) |

- Sources: `.cache/fields/ensemble-20261217-104427/processed.npz` (older filters, **before** the seam removal) and `.cache/fields/ensemble-20261216-165826/bmp.npz` (raw images).
- The TIFF strain maps show the 128 px seams as stripes of about ±1 %. All models follow them, so the standard deviation covers this error only partly.

### Joint runs, preliminary

TIFF, 512 px crops, 10 draws x 6 default models, filters of `.cache/prep_runs/raw-uq-check`, CPU, seed 0. Median:

| | speckle (600, 800) | crack (1040, 2340) |
|---|---|---|
| u, v (px) | 0.26, 0.26 | 0.36, 0.55 |
| exx, eyy (% strain) | 0.84, 0.83 | 1.40, 2.09 |
| u, v from image noise alone (px) | 0.24, 0.24 | 0.30, 0.39 |

**Preliminary** because the speckle size was still measured again in every draw. On one model this changed the reaction to noise by about 8 % (0.37 instead of 0.35 px).

### What this shows already

- **Image noise matters as much as the choice of the model**, and nearly all of it comes from DICTr. Change of one prediction by one noise draw, median per component, TIFF speckle (600, 800, 576 px, 2 draws, speckle size kept):

| | dictr-v2s | dictr-v1 | raft-large | searaft-spring-m |
|---|---|---|---|---|
| with the filters of the agent | 0.20 px | 0.19 px | 0.02 px | 0.01 px |
| without filters | 0.10 px | 0.11 px | 0.02 px | 0.01 px |

- **The filters double the sensitivity of DICTr to noise** in this crop. They were selected for the estimator TV-L1, not for the ensemble. Near the crack, the models also disagree more with filters than without (above the crack, median spread without added noise: u 0.28 against 0.13 px, v 0.49 against 0.24 px).
- A low sensitivity to noise is not a proof of accuracy: a model that smooths strongly also reacts little.
- With half the noise the change is half as large (with filters, 0.098 against 0.195 px for dictr-v2s). Adding noise to images that are noisy already is therefore acceptable here.

## Is it an error bar?

Test with known displacements: `codes/scripts/check_field_uq.py` (560 px, smooth field, no crack, seed 0). So far only the TIFF speckle without filters, 5 draws x 6 models, preliminary as above:

| | u | v | exx | eyy | exy |
|---|---|---|---|---|---|
| RMS error of one field / standard deviation | 1.10 | 1.07 | 1.08 | 1.07 | 1.09 |
| error of one field within 2 standard deviations (%) | 91 | 93 | 91 | 92 | 92 |
| RMS error of the mean of all fields | 0.059 px | 0.063 px | 0.21 % | 0.20 % | 0.17 % |
| RMS standard deviation | 0.122 px | 0.148 px | 0.46 % | 0.48 % | 0.36 % |
| rank correlation with the error of the mean | 0.28 | 0.17 | 0.29 | 0.19 | 0.09 |

- **On average the size is right for a single field**, slightly too small (ideal: ratio 1 and about 95 %).
- For the mean of all fields it is about twice too large.
- **It does not locate errors well**: the rank correlation is low. Use it as a typical uncertainty of a region, not as a map of wrong pixels.
- With few models it becomes too small: in a trial with two models, 2 draws and filters (400 px), the error of one field was up to twice the standard deviation.
- Open: BMP speckle, with filters, cracks, large errors.

## Limits

- Only what is varied is contained. Preprocessing is "not varied", which is not the same as zero.
- Not contained: errors shared by all models, drift, charging, scan distortion, focus, out-of-plane motion.
- Differences between models are mostly systematic. The quantiles are scenario quantiles, not confidence intervals.
- The split into image noise and models depends on the order; different reactions of the models to the same noise count as models.
- Strain depends on the window. Windows that cross a crack have no physical meaning, and the crack is not masked automatically (`--mask` excludes it).

## Origin and checks

- From the supplied package `uq_propagation` ("UQ-3"). On random nested fields with gaps, mean, standard deviation, quantiles, covariance and variance parts of the displacement are bit-identical, and so are the fields of `collect_nested` for the same seed.
- Changed: strain from `rficlib.fields.strain_small` instead of a central difference; noise from the measured noise of the raw images; fixed shift and speckle size; part from image noise per model; RFIC figures and reports. Dropped: physical units, finite strain.
- Predictions, images and mask do not change with the stage on or off (test with mock models).
- Tests: `codes/tests/test_field_uq.py`.

## Final field

Since 2026-12-17 the workflow ends with one result (`final/` in every run of `run_rfic.py`, decision in [ADR 0009](../decisions/0009-final-field-from-the-most-consistent-model.md)).

- **Value:** the unchanged field of one model, the one with the highest mean consistency of its round trip (stage 3). The outputs are not combined.
- **Uncertainty:** RMS distance of all realizations of this stage from that field, `sqrt(std² + N/(N-1)·(mean - chosen)²)`. With `--draws` from `field_uq_joint/`, otherwise from `field_uq/`.
- **Strain:** plane fit of the chosen field, same window as above.
- **Another model:** `--select <model>` in `run_rfic.py` or `SELECT=<model>` in `run_overall_uq.sh`; for a saved run `select_field.py --run <run> [--select <model>] [--out <folder>]`, no inference.
- `check_field_uq.py` prints the true error of every single model, to compare with the choice.

Trial run `overall-20261217-224539` (RTX 4090, 2 draws, preliminary), made final afterwards with `select_field.py`:

| Pair | Chosen | Mean consistency (next) | Uncertainty u / v, median | exx / eyy, median |
|---|---|---|---|---|
| TIFF | raft-large-ct | 0.986 (raft-large 0.981) | 0.18 / 0.20 px | 0.57 / 0.55 % |
| BMP | searaft-spring-s | 0.952 (raft-large 0.926) | 0.38 / 0.41 px | 1.56 / 1.57 % |

True error of the single models in the same run, check with known displacements (median length of the error vector over 2 draws, px):

| Model | TIFF speckle, no filters | TIFF speckle, TIFF filters | BMP speckle, no filters |
|---|---|---|---|
| dictr-v2s | 0.123 | 0.228 | 0.363 |
| dictr-v1 | 0.096 | 0.193 | 0.344 |
| raft-large | 0.140 | 0.190 | 0.293 |
| raft-large-ct | 0.206 | 0.247 | 0.344 |
| searaft-spring-s | 0.048 | 0.047 | 0.090 |
| searaft-spring-m | 0.081 | 0.095 | 0.159 |

- **The rule and the check disagree on TIFF.** The most consistent model there has the largest error in the check with the TIFF filters; searaft-spring-s is the most accurate in all three checks. On BMP both agree.
- The check uses a smooth field without crack, with noise added to images that already contain noise, so it is not the real pair either.
- In the same check, the distance of a model from the others followed its true error well (rank correlation 0.83 to 0.94 over the six models), better than its round trip. On the real TIFF pair that distance also favours raft-large-ct (0.077 px, raft-large 0.080 px).
- Numbers computed from the saved samples in a local session (`check/*/joint_samples.npy` with `make_pair`); not reproduced by a tracked script yet, apart from the new table of `check_field_uq.py`.

