---
title: AI predictions, uncertainty and consistency (rficlib.ai_uq)
date: 2026-12-17
authors: ["Claude Opus 5.5 (Claude Code)"]
status: active
tags: [uncertainty, ensemble, inference, forward-backward, how-to]
---

# AI predictions: uncertainty and consistency (`rficlib.ai_uq`)

Stage 3 of the [three uncertainty stages](uncertainty-overview.md).
Scientific question: **how reliable are the AI predictions?**
The analysis does not change the predicted fields.

**The confidence is a consistency score, not a probability and not an accuracy.** See "Does it find wrong displacements?" below.

## Method

1. Every model of the [ensemble](inference-ensemble.md) runs on the preprocessed images: reference → current (`F`).
2. The same model runs again with the images swapped: current → reference (`B`).
3. Round-trip error: `| F(x) + B(x + F(x)) |`, with `B` interpolated linearly at the arrival point.
4. Confidence: `2^-(error / τ)²`, i.e. 1 for no error and 0.5 at τ = 0.5 px. Errors above τ are flagged for review.
5. Spread: RMS distance of the forward fields of all models from their equal-weight mean.

- **Coordinates:** px of the preprocessed images. The registration offset is not contained in the fields; it is only recorded.
- **Main maps:** the equal-weight mean of all models. Every model also gets its own round trip. This mean is a choice for the analysis, not the final displacement. The final field is the field of the model with the highest mean consistency (`rank_members`, [ADR 0009](../decisions/0009-final-field-from-the-most-consistent-model.md)).
- **Backward run (`Ensemble.reverse`):** same image crops, opposite offset and **same scale** as the forward run. Without this, the models with automatic scale would measure the speckle size on the other image, and a scale difference would count as inconsistency.
- **No value** (gray in the figures): outside the ROI, outside the overlap, or where the forward field leaves the image.

## Usage

- Automatic in `run_rfic.py`: folder `ai_uq/`, short form `ai_uq` in `run.json`. Options `--no-ai-uq` and `--tau-px`. It doubles the inference time.
- For a saved run of `prep_agent.py` (with images), either with our models or with fields predicted elsewhere:

```bash
uv run --project codes python codes/scripts/ai_uq.py --run .cache/prep_runs/<run> --members default
uv run --project codes python codes/scripts/ai_uq.py --run .cache/prep_runs/<run> \
    --forward forward.npy --backward backward.npy
```

- Saved fields: (rows, columns, 2) or (2, rows, columns), right and down positive, in px of `processed_ref.tif`, without the registration offset. `backward.npy` must be a second prediction with swapped images, never the negated forward field. `--extra-forward` adds other models for the spread.

| File | Content |
|---|---|
| `report.md`, `ai_uq.json` | numbers and limits |
| `maps.png`, `members.png` | error, confidence, flag and spread; error of every model |
| `maps.npz` | all maps in full resolution |
| `backward.npz` | predictions with swapped images (`FieldSet`) |

## Results on the TIFF pair (2026-12-17, CPU, crops)

| Crop (row, column, size) | Content | Models | Median error | Flagged | Median spread |
|---|---|---|---|---|---|
| 600, 800, 768 px | speckle, part of the X mark (masked) | all 6, agent filters | 0.03 px | 0 % | 0.14 px |
| 1040, 2340, 512 px | across the crack | dictr-v2s, raft-large, searaft-spring-m; `--prep artefacts` | 0.06 px | 3.1 % | 0.19 px |

- **The flag follows the crack line**, where v jumps by more than 10 px, and almost nothing else is flagged.
- **The spread shows what the flag misses.** To the upper left of the crack the models differ by about 0.5 px over a large area, although each one is consistent with itself. In the first crop 0.7 % of the area has a spread above 0.5 px, and none of it is flagged. In the crack crop it is 10.7 %, of which 27 % is flagged.
- Not run: full images and the BMP pair (needs a GPU).

## Does it find wrong displacements?

Test with known displacement: real speckle of both pairs, deformed with a smooth field plus noise (`make_pair` of `select_members.py`, 560 px, seed 0, 48 px border excluded, no filters, all 6 models).

| Mean of 6 models | TIFF speckle | BMP speckle |
|---|---|---|
| true error, median | 0.045 px | 0.030 px |
| round-trip error, median | 0.027 px | 0.019 px |
| spread, median | 0.062 px | 0.047 px |
| rank correlation with the true error: round trip | 0.18 | 0.13 |
| rank correlation with the true error: spread | 0.39 | 0.22 |

- **The round-trip error is too small and only weakly related to the true error.** Do not use it as an error bar.
- The spread is the somewhat better indicator, but also weak.
- True errors above 0.5 px were rare (about 0.1 % of the pixels, in two single models on the TIFF speckle), and 96 to 100 % of them were **not** flagged.
- The test contains no crack and hardly any gross error, so it says nothing about how many failures are found in real images.

In short: a flag is a good reason to distrust a place. A missing flag, or a confidence near 1, does not prove that the displacement is right.

## Open points

- τ = 0.5 px is a chosen value. It is far above the typical errors here (below 0.1 px), so it finds only gross failures.
- Calibrating confidence against true error needs a test set with cracks and large errors.
- Decide whether the spread should also trigger the review flag.
- The ranking that chooses the final model rests on the round trip, which does not follow the true error well (above). Compare with the check with known displacements.

## Origin and checks

The method comes from a supplied stand-alone script (`ai_uq.py`, "RFIC AI-only uncertainty maps").
- On random test fields with missing values, error, confidence, valid area and flag are identical to those of the script; the spread agrees to 2·10⁻⁷ px.
- Changed: our ensemble instead of one callable model, result per model and for the mean, fixed scale in the backward run, RFIC figures and reports. In `run_rfic.py` the filled border of the registered image never reaches the models, because the ensemble works on the overlap only.
- Dropped: `--predict module:function`. In Python, `rficlib.ai_uq.quantify(forward, backward, …)` takes the fields of any model.
- The predicted fields do not change: with the real models they are identical to those of a run made before this stage existed (first crop of the table above, all 6 models), and a test checks it with mock models.
- Tests: `codes/tests/test_ai_uq.py`, `codes/tests/test_workflow.py`.
