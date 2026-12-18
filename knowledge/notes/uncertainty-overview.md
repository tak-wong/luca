---
title: Uncertainty in RFIC, overview of the four stages
date: 2026-12-17
authors: ["Claude Opus 5.5 (Claude Code)"]
status: active
tags: [uncertainty, overview, how-to, limits]
---

# Uncertainty in RFIC: overview of the four stages

Start here for anything about uncertainty. Details and numbers are in the note of each stage.
Why it is built this way: [ADR 0007](../decisions/0007-uncertainty-in-three-separate-stages.md) (stages 1 to 3), [ADR 0008](../decisions/0008-field-uncertainty-by-repeating-the-workflow.md) (stage 4). How it came about: stages 1 to 3, stage 4.

## The stages

```text
raw image pair
 ├─ 1  raw images ........ raw_uq/            before anything is changed
 ▼
artefact check, preprocessing agent
 ├─ 2  preprocessing ..... preprocessing/uq/  what the filters changed
 ▼
ensemble, both directions
 ├─ 3  AI predictions .... ai_uq/             consistency and disagreement
 ▼
fields.npz (one field per model)
 ├─ 4  displacement, strain  field_uq/        spread of the models; with --draws also image noise
 ▼
final/ ................... field of the model with the best round trip, its strain,
                             and the distance of all models from it as uncertainty
```

| | 1 Raw images | 2 Preprocessing | 3 AI predictions |
|---|---|---|---|
| Question | How reliable are the raw microscopic images? | What did the filters change, and how stable is the decision? | How reliable are the AI predictions? |
| Output | image quality and observability | intervals for held-out error ratios and image changes | round-trip error, confidence, review flag, spread between models |
| Method | contrast, noise proxies, structure tensor per 32 px block | bootstrap over synthetic cases and image blocks | forward and backward prediction, spread of the models |
| Grid | raw image | input of the filters | preprocessed images, without the registration offset |
| Code | `rficlib.prep.raw_uq` | `rficlib.prep.uq` | `rficlib.ai_uq` |
| Switch off | `--no-raw-uq` | `--no-uq` | `--no-ai-uq` |
| Alone | `raw_uq.py <ref> <cur>` | `prep_uq.py --run <run>` | `ai_uq.py --run <run> …` |
| Extra time | about 2 s | about 1 s | doubles the inference |
| Note | [raw images](raw-image-uq.md) | [preprocessing](preprocessing-uq.md) | [AI predictions](ai-prediction-uq.md) |

**Stage 4** has a different role: it answers how uncertainty propagates into the measurements, with a standard deviation for displacement and strain.
It repeats the workflow (image noise → same filters → every model) and looks at the spread of the results. Code `rficlib.field_uq`, switch `--no-field-uq`, image noise with `--draws N`, alone `field_uq.py`; details in [the note](field-uq.md).

All four run by default in `run_rfic.py`; stage 2 only with `--prep agent`, stage 4 only with at least two models. `prep_agent.py` runs stages 1 (pairs only) and 2.

## Rules that hold for all stages

- **They only report.** No stage changes images, filters, decisions or fields. Checked with the real models: two runs with the same settings on the TIFF crop, one before stages 1 and 3 existed and one after, gave identical images, mask and fields (`output/runs/20261217-174552-Referenz_oben` and `ai-uq-check`, local only).
- **Do not add the stages up, and do not add stages 1 to 3 to stage 4.** They measure different things in different units and on different grids. There is no total uncertainty.
- **Stages 1 to 3 are no error bars of the displacement.** Stage 4 gives a standard deviation; its size was about right for a single field in the first test with known displacements, but it does not show well where the errors are.

## Reading a run

1. `raw_uq/report.md`: is one image much noisier, blurred or close to the gray limits? Then be careful with everything that follows.
2. `preprocessing/report.md` (section 7 and the caveats): was a filter accepted, and do the intervals of the error ratios stay below 1?
3. `ai_uq/maps.png`: look at the review flag **and** the disagreement map.
4. `field_uq/report.md`: how large is the standard deviation of displacement and strain compared with the effect you want to measure?
5. Trust a displacement only where nothing speaks against it. A clean map is no proof.

## What we know so far

- **TIFF pair:** raw images of similar quality. The filters were accepted (held-out J 0.47, 95 % interval 0.44 to 0.51, for the estimator TV-L1). In normal speckle the predictions are consistent (median round trip 0.03 px).
- **TIFF crack:** the review flag follows the crack line. In that crop 10.7 % of the area has a spread above 0.5 px, but only about a quarter of this area is flagged.
- **BMP pair:** the reference is much noisier than the current image. Stage 3 was not run on the real pair.
- **Known displacements:** the round-trip error is only weakly related to the true error (rank correlation 0.13 to 0.18); the spread somewhat better (0.22 to 0.39).

## What is missing

| Gap | Consequence |
|---|---|
| Final field | built ([ADR 0009](../decisions/0009-final-field-from-the-most-consistent-model.md)): field of the most consistent model; on TIFF this model had the largest error in the check with known displacements, see [field-uq](field-uq.md#final-field) |
| Calibration of the confidence | a value of 0.9 has no meaning in px or as a probability; needs a test set with cracks and large errors |
| Spread does not trigger the review flag | disagreement has to be read from the map |
| Repeated images of one state | noise and repeatability cannot be separated |
| Final numbers of stage 4 | only preliminary CPU runs on crops; run `codes/scripts/run_overall_uq.sh` on a GPU |
| Preprocessing in stage 4 | not varied, so its contribution is unknown |
| Full images and the BMP pair in stage 3 | needs a GPU run |
| Sequences | stages 1 and 3 work on pairs only |

## Names that are easy to confuse

- `rficlib.uncertainty` is **not** one of the stages. It chooses the final field (`select_field`).
- "Confidence" in `ai_uq/` is the consistency score. `confidence` in `fields.npz` is an output of single models (SEA-RAFT), see [the inference note](inference-ensemble.md).
- "Original" in stage 2 is the artefact-corrected pair if a correction was made. "Raw" in stage 1 is always the recorded image.
