---
title: "Artefacts: 128 px seams in the raw TIFF images, and how to remove them"
date: 2026-12-17
authors: [Tak Ming Wong, "Claude Opus 5.5 (Claude Code)"]
status: active
tags: [artefacts, preprocessing, image-quality, dic, ensemble, example-dataset]
---

# Artefacts: 128 px seams in the raw TIFF images

**"Artefacts"** in this project means the seams described here.

## Summary
- Both raw TIFFs of the `example` dataset have a seam every 128 px, between columns and between rows, at the same sensor positions in both images. The BMP pair shows no clear periodic seam.
- At each seam the image content jumps by a fraction of a pixel: about **0.5 px** at column seams and **0.3 px** at row seams. It is a position error, not a brightness error.
- The sample moves and the seams do not, so DIC measures a wrong displacement in a strip next to every seam. This causes the 128 px stripes in the DICTr fields.
- **Smoothing or repairing the seam pixels does not help. Re-spacing the pixels does.**
- `rficlib.prep` checks every image pair for artefacts and removes them **only if needed**. The DIC ensemble script does not use this step yet.

## Where the seams are
Positions are 0-based in the raw, uncropped image. The *phase* is the index modulo 128 of the first pixel after the seam.

| Image | Column seams: phase, excess, z | Row seams: phase, excess, z |
|---|---|---|
| `Referenz oben.tif` | **123**, 12.4 %, 23.3 | **0**, 11.2 %, 17.1 |
| `Test 1634N oben.tif` | **123**, 12.7 %, 24.0 | **0**, 10.5 %, 16.7 |
| `Referenz 2500 oben.bmp` | none clear (z 3.3) | none clear (z 2.6) |
| `Test 78k oben2500.bmp` | none clear (z 3.0) | none clear (z 3.4) |

- Example: a column seam lies between columns 634 and 635, a row seam between rows 639 and 640.
- *Excess*: how much larger the mean absolute difference of neighbouring pixels is at the seam.
- *z*: strength of the strongest of the 128 phases. Without a seam it reaches about 3.
- The seams are too faint to see in the images. Notebook 007 (image minus its copy shifted by 1 px) makes them measurable.

## What they do to the displacement
The sample moves by about (+14, −12) px between the images, the seams by 0 px.
A point between the seam position in the reference and the seam position in the deformed image has passed the seam in one image only, so its displacement is wrong by the jump:

| | Strip (reference coordinates, modulo 128) | Error |
|---|---|---|
| u, next to column seams | columns 109–122, 14 px wide = u | about −0.5 px |
| v, next to row seams | rows 0–11, 12 px wide = −v | about +0.3 px |

- The strip is as wide as the displacement, so **its width and position change with load**. The seam itself stays where it is.
- The signs fit scene content that is *missing* at each seam.
- This explains the stripes left open in the preprocessing log. The u dips found there at columns 628, 756, 884 and 1012 are the strip centres.

Mean error in the strips per ensemble member (full TIFF pair, rows 100–1149, columns 60–1849):

| Member | u (px) | v (px) |
|---|---|---|
| dictr-v2s | −0.345 | +0.137 |
| dictr-v2u | −0.373 | +0.172 |
| dictr-v2u-smooth | −0.353 | +0.154 |
| dictr-v1 | −0.257 | +0.078 |
| raft-large, raft-large-ct, searaft-spring-s, searaft-spring-m | ≤ 0.01 | ≤ 0.01 |

- DICTr follows the jump; RAFT and SEA-RAFT do not. In the strips the families therefore disagree because of the artefact, which inflates the ensemble spread there.
- Speculation: RAFT and SEA-RAFT smooth over the strips because they match at 1/8 resolution. They would then also miss real features this narrow, so the missing stripes do not prove better accuracy.
- The already preprocessed pair (`prep_results/processed_*.tif`) **still contains the artefacts**: dictr-v2s gives u −0.355 px, v +0.124 px.
  - In `processed_cur.tif` the seams sit at phases 110 (columns) and 12 (rows), because that image was shifted before saving.

## What removes them
Both TIFFs treated the same way, error in the strips measured without a network (gradient least squares against the smoothed RAFT field):

| Treatment | u strip (px) | v strip (px) |
|---|---|---|
| none (raw) | −0.518 | +0.260 |
| two pixels at each seam interpolated | −0.532 | +0.267 |
| median 3 × 3 | −0.512 | +0.253 |
| Gaussian σ 1 px / 2 px | −0.507 / −0.484 | +0.253 / +0.239 |
| **re-spaced by 0.50 px (columns) and 0.25 px (rows) per seam** | **−0.030** | **+0.032** |
| re-spaced by half of that / 1.5 times that | −0.261 / +0.206 | +0.147 / −0.069 |

Re-spacing: treat pixel `x` as if it sat at `x + jump × (number of seams passed)`, then interpolate the image onto an even grid.

**How far to trust this:**
- The jump sizes were chosen on the same data, so this shows the mechanism, not an accuracy.
- Only the left part of the pair was used, away from the crack.
- Single seams differ: u from −0.25 to −0.69 px (14 seams), v from +0.13 to +0.43 px (8 seams). How much of this is measurement noise is not known. One jump size for all seams may not be enough.
- The removal step below measures the jump on the whole pair instead, and checks it on separate image bands.

## The removal step in `rficlib.prep`
Built on 2026-12-17: `codes/src/rficlib/prep/artefacts.py`, decision in [ADR 0006](../decisions/0006-artefact-removal-only-when-needed.md).
Do not confuse it with the operator `mask_artifacts`, which masks saturated regions.

**It checks every pair and corrects only where needed**, separately for columns and rows:

| Step | Passes if | Otherwise (image unchanged) |
|---|---|---|
| 1. Seams? | z ≥ 8 in both images, same period and place, ≥ 75 % of the seams visible, ≥ 4 seams | `not_needed`; `unclear` (weak seams at the same place) or `inconsistent` (different places), both with a warning |
| 2. Measurable? | median displacement along the axis ≥ 8 px | `not_measurable`, warning |
| 3. Does the content jump? | ≥ 0.1 px and > 4 standard errors, in every second image band | `no_jump`, for example seams in brightness only |
| 4. Does correcting help? | ≤ 35 % of the jump remains in the other bands | `not_confirmed`, warning |

```python
from rficlib import prep
pair = prep.load_pair(ref, cur, exclude_rows_from="auto")
print(prep.screen_artefacts(pair).explain())  # decision and reason, changes nothing
pair = prep.remove_artefacts(pair)            # same object if nothing is needed
```

The agent (`prep.optimize`, `codes/scripts/prep_agent.py`) does this by itself; `--artefacts off` or `artefacts: {enabled: false}` switches it off.

**Coordinates.** Results for a corrected pair refer to the corrected image.
They must not be mapped back to raw pixel positions, because that would put the jump back into the field.
This is why the step runs before the pipeline and is not an operator in it, unlike first planned here.

**Results** (2026-12-17, laptop CPU):

| Pair | Columns | Rows |
|---|---|---|
| TIFF, full | corrected: jump 0.56 ± 0.02 px, −0.02 px remain | corrected: jump 0.30 ± 0.02 px, −0.01 px remain |
| TIFF, 768 px crop | `unclear` (z 6.7 / 5.7) | `unclear` (z 4.9 / 7.0) |
| BMP, full and 24 crops of 768 px | `not_needed` | `not_needed` |
| `processed_*.tif` (one image shifted before) | `inconsistent` | `inconsistent` |

Strip error of DICTr on rows 600–1367, columns 800–1567 of the TIFF pair:

| Member | u raw → corrected (px) | v raw → corrected (px) |
|---|---|---|
| dictr-v2s | −0.269 → +0.019 | +0.101 → −0.012 |
| dictr-v2u | −0.305 → +0.023 | +0.140 → −0.003 |

- The scatter outside the strips does not increase.
- One jump size for all seams is enough here: single seams vary only slightly more than the measurement noise.
- The jump cannot be measured from a single image; the estimate then depends on the method (0.13 to 0.36 px for the same seams).
- The interpolation also smooths: the estimated noise of the reference falls from 4.5 to 3.3 gray values.

**Checks done:**
- [x] Stripes of dictr-v2s and dictr-v2u gone on the crop.
- [ ] Same for all members on the full image (needs a GPU).
- [x] BMP pair unchanged: output files identical with and without the check.
- [x] Synthetic pairs: known field recovered better, unchanged without seams, crack jump preserved (`codes/tests/test_prep_artefacts.py`).

**Limits:**
- Use full images. Small crops contain too few seams to be sure.
- Seams that are not evenly spaced, or that repeat content, are not detected.
- Thresholds were set on one affected and one unaffected pair.

## Repair of the pair that was filtered earlier
`processed_ref.tif` and `processed_cur.tif` were filtered and registered before the seams were known, so the step above refuses them (`inconsistent`).
`codes/scripts/repair_seams.py` repairs such a pair and changes nothing else:

1. It undoes the stored registration, here (dx, dy) = (14, −12) px.
2. It decides on the **raw** pair, because the filters weaken the seams below the detection limit.
3. It removes the jump from the filtered pair and measures it before and after. It stops with an error if the shift is wrong or a clear jump remains.

| Seams | Jump before (px) | Jump after (px) |
|---|---|---|
| columns | +0.52 ± 0.01 | −0.06 ± 0.01 |
| rows | +0.27 ± 0.01 | −0.02 ± 0.01 |

- Result: `output/prep/processed-repaired/` (not tracked) with `ref.tif`, `cur.tif`, the check of the raw images and `repair.json` (sources with checksums, shift, jumps).
- The settings of the earlier filters are not recorded in the files.
- The common area of the pair is smaller by the shift: at the border, the second image contains fill values of the earlier registration.
- **Known issue:** on a 512 × 512 px crop of this pair, the pre-alignment of `run_rfic.py` chose (0, 128) px, one seam period, instead of about (15, −12) px. On the whole image it is correct. Check the reported shift when you analyse small crops.

## Open questions
- [ ] **Cause unknown.** Ask the data provider about stitching, block-wise readout or resampling in the TIFF export, and whether an unprocessed original exists. That would be better than any correction.
- [ ] Are phase and jump the same in other images from this instrument?
- [ ] Right part of the images and the area around the crack: not measured.
- [ ] If content is really missing, the corrected image is about 0.4 % larger in x and 0.2 % in y. This matters once a pixel size is used.

## Reproduce
```bash
uv run --project codes python codes/scripts/measure_artefacts.py \
  --fields .cache/fields/ensemble-20261216-165826/tif.npz --member raft-large
```

- Takes about 20 s on a laptop CPU and writes nothing.
- The fields file is a local, untracked GPU run. To create one: `PAIRS=tif MEMBERS=dictr-v2s,raft-large bash codes/scripts/run_ensemble_interactive.sh` (needs a GPU for the full image).
- The values for dictr-v2u and dictr-v2u-smooth come from run `ensemble-20261216-160935`, those for the preprocessed pair from `ensemble-20261217-102216`, with the same functions.
- Code: `codes/src/rficlib/artefacts.py` (measuring), `codes/src/rficlib/prep/artefacts.py` (decision and removal), tests in `codes/tests/test_artefacts.py` and `test_prep_artefacts.py`, images in `codes/notebooks/007_seam_check.ipynb`.
