---
title: Artefacts are removed before the preprocessing pipeline, and only when a check confirms the need
date: 2026-12-17
authors: [Tak Ming Wong, "Claude Opus 5.5 (Claude Code)"]
status: draft
tags: [artefacts, preprocessing, coordinates, method]
---

# 0006 — Artefacts are removed before the preprocessing pipeline, and only when a check confirms the need

## Context

The raw TIFF pair has [artefacts](../notes/tiff-artefacts.md): seams every 128 px at which the image content jumps by a fraction of a pixel, which causes stripes in the DICTr fields.
The BMP pair has none, and other datasets may not either.
Re-spacing the pixels removes the stripes, but it interpolates both images and changes their coordinates, so it must not run on images that do not need it.

## Options considered

1. **Always correct** with fixed phase and jump: wrong for every dataset without these seams.
2. **An operator in the pipeline**, chosen by the agent: the pipeline maps displacements back to the pixel positions of its input, which puts the jump back into the field. The synthetic calibration cases would also contain seams that move with the pattern, so the agent could not see the benefit.
3. **A step before the pipeline that screens every pair** and returns either a corrected pair or the unchanged one.

## Decision

Option 3, in `rficlib.prep.artefacts`.

- Columns and rows are decided separately. An axis is corrected only if both images show the same periodic seams, the displacement is large enough to measure the jump, the content really jumps, and the correction removes most of the jump in image bands that were not used to measure it.
- In all other cases the images stay untouched. If seams are present or suspected but not corrected, a warning says why.
- The check can be switched off. There is no setting that forces a correction.
- All frames of a sequence use one decision, so that they share one coordinate system.

## Consequences

- For a corrected pair, displacements and positions refer to the **corrected** images. `prep.to_raw_points` gives raw positions, for locating features only. Fields from raw and corrected images must not be compared pixel by pixel: the positions differ by up to about 14 px in the TIFFs.
- The thresholds rest on one affected pair, one unaffected pair and synthetic images. They need checking on further datasets.
- `run_ensemble.py` does not use the step yet; that belongs to the integration of preprocessing and ensemble.
