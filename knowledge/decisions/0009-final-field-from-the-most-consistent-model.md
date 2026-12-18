---
title: The final field is the field of the most consistent model, not a combination
date: 2026-12-17
authors: [Tak Ming Wong, "Claude Opus 5.5 (Claude Code)"]
status: draft
tags: [uncertainty, ensemble, final-field, method]
---

# 0009 — The final field is the field of the most consistent model

Status `draft` until the team confirms it.
Replaces the placeholder `fuse_fields` of [ADR 0007](0007-uncertainty-in-three-separate-stages.md) and answers its open question "how the models are combined into the final field".

## Context

The ensemble gives one displacement field per model ([ADR 0004](0004-zero-shot-model-ensemble.md)); the task asks for one field.
Stage 3 (`rficlib.ai_uq`) measures for every model how well its forward and backward predictions agree.
Stage 4 (`rficlib.field_uq`) gives the spread of all models and noise draws ([ADR 0008](0008-field-uncertainty-by-repeating-the-workflow.md)).

## Decision

Given by Tak Ming Wong:
- **Do not combine the outputs.** The final displacement is the unchanged field of one model per image pair.
- **The choice comes from the check of the predictions (`ai_uq`).**
- The round-trip rule decides, and the user can force a model (`--select`).
- The uncertainty of the final field is the distance of all models (and noise draws) from it.

Chosen during implementation:
- Criterion: highest mean consistency score `2^-(error/0.5 px)²` over the pixels where all models have a round trip. The score is bounded, so a few gross failures count, but cannot dominate as in a mean error.
- Uncertainty: RMS distance of the N realizations from the chosen field, `sqrt(std² + N/(N-1)·(mean - chosen)²)`; it equals the standard deviation when the chosen field is the mean and grows where the chosen model stands alone.
- Confidence map: consistency score of the chosen model.
- Without the check and without `--select`: no final field.

## Consequences

- One model is used everywhere, also where another one is locally better.
- **Consistency is not accuracy.** In the trial run `overall-20261217-224539` the rule chose raft-large-ct for the TIFF pair; in the check with known displacements and the TIFF filters that model had the largest median error of the six (0.25 px), searaft-spring-s the smallest (0.05 px). For the BMP pair the rule chose searaft-spring-s, which was also best in that check. Details: [field-uq note](../notes/field-uq.md#final-field).
- The choice can change with small differences: on TIFF the lead of raft-large-ct over raft-large is 0.005.

## Open

- Whether the rule should be replaced or supported by the check with known displacements.
- Whether the choice should be made per region instead of per image pair.
