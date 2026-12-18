---
title: Uncertainty of the preprocessing (rficlib.prep.uq)
date: 2026-12-17
authors: ["OpenAI Codex", "Claude Opus 5.5 (Claude Code)"]
status: active
tags: [preprocessing, uncertainty, bootstrap, how-to]
---

# Uncertainty of the preprocessing (`rficlib.prep.uq`)

Stage 2 of the [three uncertainty stages](uncertainty-overview.md).
Every run of the [preprocessing agent](preprocessing-agent.md) also reports how much the filters changed the images and how stable its numbers are.
The analysis does not influence images, mask, filter selection or decision.

**It is not a displacement uncertainty and not a confidence map for DIC.** Do not use the maps as uncertainty of the final field (`final/`).

## Three questions

| Question | Resampled unit | Output |
|---|---|---|
| How reliable are the held-out error ratios behind the decision? | whole synthetic cases; displacement, strain and J together | `validation` in `uq.json`, `validation_cases.csv` |
| How much did image statistics change on average? | blocks of 2 × 2 tiles (256 px) | `metrics.csv`, `block_sensitivity.csv` (128, 256, 512 px) |
| Is the change consistent within a tile? | up to 4 × 4 sub-blocks (32 px) of each 128 px tile | `tiles.csv`, `tile_maps.npz`, `local_uq.png` |

All intervals are 95 % percentile bootstrap intervals with 2000 draws and seed 0.
Field intervals need at least four blocks, tile intervals at least eight sub-blocks with usable pixels.

## What is compared

- Change = processed minus original, on identical pixels. *Original* is the input of the filters: the raw pair without data bar or, if artefacts were removed, the corrected pair ([ADR 0006](../decisions/0006-artefact-removal-only-when-needed.md)). The seam correction is therefore not counted as a filter effect.
- The current image is read at the recorded integer offset, without interpolation. Only pixels inside the mask and inside both images count.
- There is **no image analysis**, and the reason is recorded, if no filter was applied (for example after a rejected candidate) or if the pipeline resamples the images (`rescale`, affine or sub-pixel registration). The held-out ratios are reported in every case.
- Neighbour RMS (difference between adjacent pixels) mixes fine pattern and noise. Pair ZNCC uses one global offset, so deformation and cracks lower it; it can fall although the displacement error on synthetic cases improves.
- For sequences, only the calibration pairs are analysed, not the frames that re-use the frozen filters.
- In `run_rfic.py` the analysis describes the agent's registered pair. The models get the same filters without the registration step, clipped to 0–255 ([inference note](inference-ensemble.md)).

## Usage

- Automatic in `prep_agent.py`, `run_rfic.py` and `prep.optimize`: folder `uq/` (inside `preprocessing/` for `run_rfic.py`), section 7 of the report, key `uq` in `result.json`, short form in `run.json`.
- Switch off with `--no-uq` or `uq: {enabled: false}` in the configuration; other settings: `tile_px`, `group`, `draws`, `seed`.
- In Python: `result.uq`, or `prep.quantify(processed, validation, objective)`.
- Older runs or other settings, without repeating the search:

```bash
uv run --project codes python codes/scripts/prep_uq.py --run output/runs/<run>
```

The command applies the recorded filters again and stops if SHA-256, size, mask, transform or intensity statistics differ from the record. `--ref`, `--cur` and `--mask` give new file locations. Runs made from arrays or cropped pairs cannot be rebuilt.
Notebook: `codes/notebooks/105_prep_uq.ipynb`.

## Example: TIFF pair, filters selected for TV-L1 (2026-12-17)

`prep_agent.py "Referenz oben.tif" "Test 1634N oben.tif" --estimator tvl1`, default configuration, seed 0.
Pipeline: `register_translation → mask_artifacts → background(divide, σ 4.71 px)`, accepted; artefacts were removed first.

| Held-out ratio (4 synthetic cases) | Estimate | 95 % interval |
|---|---|---|
| displacement RMSE | 0.455 | [0.437, 0.468] |
| strain RMSE | 0.507 | [0.428, 0.651] |
| J | 0.470 | [0.440, 0.510] |

| Tile metric (98.8 % of the pixels) | Original | Processed | Change | 95 % interval |
|---|---|---|---|---|
| brightness gap (GL) | 8.66 | 0.35 | −8.31 | [−8.70, −7.93] |
| contrast, reference (GL) | 31.9 | 22.7 | −9.18 | [−9.54, −8.83] |
| neighbour RMS, reference (GL) | 13.26 | 12.55 | −0.71 | [−0.83, −0.60] |
| neighbour RMS, current (GL) | 12.76 | 13.02 | +0.26 | [+0.12, +0.41] |
| pair ZNCC | 0.633 | 0.479 | −0.154 | [−0.171, −0.136] |

- The brightness gap became smaller in 404 of 408 tiles; the interval lies below zero in 376 of 384 tiles. The 8 exceptions lie together at rows 1152–1408 and columns above 2048.
- The choice of original matters: against the *raw* current image, the neighbour RMS would change by −0.41 instead of +0.26 GL, because the interpolation of the seam correction also smooths.
- With and without the analysis, pipeline, decision and processed images were identical. It took 1.0 s of a 144 s run.

## Origin

The numerical core comes from a stand-alone audit script by OpenAI Codex (log).
On the pair above, the integrated version returns exactly the same tile values and intervals.
Changed: any pipeline and decision instead of one fixed pipeline, the corrected images as original, and rebuilding instead of requiring saved images. Dropped: PDF figures and `trials.csv` (the trials are in `result.json`).
The numbers in that log belong to run `20261216T174718Z-Referenz_oben`, made before the artefact step. That run is not available in this working copy, so they were **not reproduced here**.

## Limits

- One image pair: nothing here covers repeated acquisitions.
- Neighbouring blocks are correlated, so the field intervals are too narrow. For the pair above, the interval of the brightness gap change widens from 0.48 to 0.78 to 1.23 GL for blocks of 128, 256 and 512 px, and that of the ZNCC change from 0.019 to 0.035 to 0.070. There is no sign of convergence, so treat the default (256 px) as a lower bound of the width.
- Three or four synthetic cases give only rough intervals, and these cases also decided about acceptance.
- The intervals of single tiles have no joint coverage over all tiles.
