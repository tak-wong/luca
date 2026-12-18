---
title: Displacement and strain uncertainty comes from repeating the workflow, not from adding the stages
date: 2026-12-17
authors: [Tak Ming Wong, "Claude Opus 5.5 (Claude Code)"]
status: draft
tags: [uncertainty, architecture, strain, ensemble, method]
---

# 0008 — Displacement and strain uncertainty comes from repeating the workflow

Status `draft` until the team confirms it, in particular the points marked "chosen during implementation".
Extends [ADR 0007](0007-uncertainty-in-three-separate-stages.md), which stays valid: stages 1 to 3 are still separate and are not added up.

## Context

Stages 1 to 3 describe images, filters and predictions, each in its own units.
None says how uncertain a displacement or a strain is, and strain was not covered at all.
A stand-alone package for this question was supplied (`uq_propagation`, "UQ-3").

## Options considered

1. **Combine the numbers of stages 1 to 3.** No extra computation, but gray levels, error ratios and round-trip errors are not errors of the displacement. The sum would have no meaning.
2. **Error propagation from a standard deviation per pixel.** Needs the correlation between neighbouring pixels, which is unknown. Assuming independent pixels gives a wrong strain uncertainty.
3. **Repeat the workflow with varied inputs** and compute the strain of every resulting field. Keeps the correlation, costs inference time.

## Decision

Option 3, as fourth stage `rficlib.field_uq`.

Given by Tak Ming Wong:
- Question: how does uncertainty propagate into the scientific measurements? Principal output: displacement and strain uncertainty.
- Nested draws raw images → preprocessing → AI with the interface `collect_nested`, and one preprocessing (P = 1).
- Existing runs are reused; the preprocessing agent does not search again.

Chosen during implementation:
- Raw level: additive noise with the measured strength and direction, independent in both images. AI level: the models of the ensemble.
- The spread of the models is computed in every run, because it needs no inference. The image noise is added only on request (`--draws N`), because it costs N times the inference.
- Strain operator: `rficlib.fields.strain_small` with a window of 31 px, as in the notebooks, instead of the central difference of the supplied package.
- A strain value needs a complete window of valid pixels. Cracks are not masked automatically.

## Consequences

- Displacement and strain now have a standard deviation and a split into image noise and models.
- It contains only what was varied. Preprocessing is reported as "not varied", not as zero.
- How far it can be used as an error bar is measured in [the note](../notes/field-uq.md).
- Still to be decided:
  - whether preprocessing variants should be drawn as well (P > 1);
  - whether the standard deviation should enter the confidence of the final field (`rficlib.uncertainty.fuse_fields`);
  - how cracks are excluded from the strain.
