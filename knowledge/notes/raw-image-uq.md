---
title: Raw images, quality and observability (rficlib.prep.raw_uq)
date: 2026-12-17
authors: ["Claude Opus 5.5 (Claude Code)"]
status: active
tags: [preprocessing, uncertainty, image-quality, how-to]
---

# Raw images: quality and observability (`rficlib.prep.raw_uq`)

Stage 1 of the [three uncertainty stages](uncertainty-overview.md). It is the first stage of every run, before the artefact check and the [preprocessing agent](preprocessing-agent.md).
Scientific question: **how reliable are the raw microscopic images?**
The stage only reads the images. It does not influence the artefact check, the filters, the decision or the fields.

**None of its numbers is the uncertainty of a displacement**, and the thresholds are exploratory, not acceptance criteria.

## What is measured

Blocks of 32 × 32 px on the images as recorded, without data bar. Masks are ignored.

**Image quality**
- Mean, contrast (standard deviation in a block), pixels at the lowest and highest gray value.
- Area near the gray limits: blocks with at least 1 % of the pixels at ≤ 20 or ≥ 250. The limits are on the 8-bit scale and are converted to the range of the images.
- Three noise proxies. Haar and the plane residual use the 20 % of the blocks with the lowest coarse contrast.
  - Haar: diagonal differences of 2 × 2 px; includes very fine texture.
  - PCA: smallest variances of 5 × 5 px patches; too low if neighbouring pixels have correlated noise.
  - Plane residual: contains the pattern itself, so on speckle it is far above the noise.

**Observability**
- `lambda_min`: smaller eigenvalue of the structure tensor, i.e. the mean squared gradient along the direction with the least texture (GL²/px²). If it is low, a displacement in that direction cannot be seen.
- Direction ratio `lambda_min / lambda_max`: 1 = same texture in all directions, 0 = stripes.
- Low-texture area: blocks with `lambda_min` below the 10 % quantile of the reference.

## How to read it

- The low-texture area of the reference is about 10 % **by definition**. Only the current image can be judged against it.
- Noise also has gradients: white noise of standard deviation σ adds about σ²/2 to `lambda_min`. The row "of this from noise" gives this part, estimated from the Haar proxy. If it is large or differs between the images, a change of `lambda_min` or of the low-texture area does not mean a change of the pattern.
- For integer images the Haar value moves in coarse steps (here 5.19 and 5.93 GL), so a small difference can be a single step.
- Blocks at the same place do not show the same material in both images, because nothing is registered here.
- Cracks, periodic seams and repeating patterns are not detected. For seams see [the artefact note](tiff-artefacts.md).

## Usage

- Automatic in `run_rfic.py` (every `--prep` mode) and `prep_agent.py` (pairs, not sequences): folder `raw_uq/`; for `run_rfic.py` also a short form under `raw_images` in `run.json`.
- Switch off with `--no-raw-uq` or `raw_uq: {enabled: false}`. All settings are in `codes/configs/prep_default.yaml`.
- Raw images only, 1 to 2 s plus figures:

```bash
uv run --project codes python codes/scripts/raw_uq.py <reference> <deformed>
```

- In Python: `raw = prep.assess_raw(prep.load_pair(ref, cur))`, then `raw.images`, `raw.maps`. `prep.optimize` does not run it.

| File | Content |
|---|---|
| `report.md` | tables and explanations |
| `raw_uq.json` | settings, SHA-256, SEM settings (Zeiss TIFF), all summary numbers |
| `quality.png`, `observability.png` | block maps of both images with common colour ranges |
| `ref_maps.npz`, `cur_maps.npz`, `*_blocks.csv` | all values per block; `x_edges`, `y_edges` in px of the raw image |

After an artefact correction the fields refer to the corrected images, so the block coordinates differ from theirs by the correction.

## Results for the two example pairs (2026-12-17, default settings)

| | TIFF reference | TIFF current | BMP reference | BMP current |
|---|---|---|---|---|
| mean (GL) | 112.9 | 104.3 | 113.5 | 122.1 |
| block contrast (GL) | 30.4 | 29.5 | 31.0 | 24.4 |
| noise, Haar (GL) | 5.9 | 5.2 | 17.0 | 10.7 |
| noise, PCA (GL) | 3.8 | 3.7 | 19.0 | 10.6 |
| area near the gray limits (%) | 2.2 | 2.4 | 2.6 | 1.3 |
| median `lambda_min` (GL²/px²) | 98.8 | 90.6 | 239.6 | 96.7 |
| of this from noise, estimate | 17.6 | 13.5 | 145.4 | 57.8 |
| direction ratio | 0.66 | 0.66 | 0.88 | 0.80 |
| low-texture area (%) | 10.0 | 15.3 | 10.0 | 99.5 |

- **TIFF pair:** both images have similar quality. The current image has slightly weaker gradients; the weak blocks include the crack and the X mark.
- **BMP pair:** the reference is much noisier than the current image, and contrast falls by 21 %. About 60 % of `lambda_min` comes from noise in both images. The low-texture area of 99.5 % is therefore mostly a result of the different noise and **not** evidence that the pattern was lost. Without the estimated noise part, `lambda_min` still falls from about 94 to 39 GL²/px²; this is a rough estimate.

## Open points

- **Three black rows at the bottom of both TIFFs.** The automatic data-bar cut ends at row 2075, but rows 2072–2074 are the black frame of the bar. They raise the area near the gray limits of the reference from 0.9 to 2.2 %. This affects every stage, not only this one. Not changed, because it would change the input of the preprocessing and earlier results.
- **Order of the TIFFs.** The files state 3 Feb 2014, 16:23:15 for `Referenz oben.tif` and 15:27:28 for `Test 1634N oben.tif`, so the reference was saved later than the loaded state. To be clarified with the organisers.
- **Pixel size.** The TIFFs state 37.22 nm (nominal). Nothing is known for the BMPs.
- **No repeated images** of one state, so the noise proxies cannot be checked against real repeatability.

## Origin and checks

The method comes from the stand-alone add-on `uq_input` ("UQ-0: Raw microscopic input data", schema 1.0.0).
- On both example pairs all block maps are identical to those of the add-on, and the compared summary numbers agree with the ones shipped with it to rounding. For this comparison the TIFFs were cut at row 2072, as in the add-on.
- Changed: images come from `prep.load_pair` (data bar found automatically), gray limits follow the bit depth, the noise part of `lambda_min` was added, two map names were shortened (`haar_noise`, `plane_residual`).
- An agent run on the TIFF pair with this stage gave the same images, mask, filters and decision as the run before the stage existed (`.cache/prep_runs/raw-uq-check` and `uq-check-on`, local only).
- Tests: `codes/tests/test_prep_raw_uq.py`, `codes/tests/test_workflow.py`.
