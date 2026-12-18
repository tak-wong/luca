---
title: Uncertainty is reported in three separate stages that never change the result
date: 2026-12-17
authors: [Tak Ming Wong, "Claude Opus 5.5 (Claude Code)"]
status: draft
tags: [uncertainty, architecture, ensemble, preprocessing, method]
---

# 0007 — Uncertainty is reported in three separate stages that never change the result

Status `draft` until the team confirms it, in particular the points marked "chosen during implementation".

## Context

The task requires traceability: the method must show when it is uncertain ([task note](../notes/task-challenge-1-23.md)).
Three stand-alone scripts existed, one each for the raw images, the preprocessing and the AI predictions.
They were written against other versions of the code, and the one for the preprocessing accepted only a single fixed pipeline.

## Options considered

1. **Keep the scripts beside the code.** No work, but they are easily forgotten and break when the pipeline changes.
2. **One combined uncertainty value.** Easy to read, but the stages measure different things (gray levels, error ratios, px) on different grids. A sum would have no meaning.
3. **Three modules inside the pipeline**, each with its own question, output folder and switch.

## Decision

Option 3.

Given by Tak Ming Wong:
- Questions and principal outputs: raw images → image quality and observability; AI predictions → prediction uncertainty and consistency.
- The raw images are assessed before the preprocessing agent is used.
- The preprocessing stage is on by default, and the command for saved runs is kept.
- The models are called twice, with the images in both orders. Displacements stay in the coordinates of the processed images, before the registration offset is restored.

Chosen during implementation:
- Stages 1 and 3 are also on by default, with a switch each.
- No stage may change images, filters, decisions or fields. Tests check this.
- The main maps of stage 3 describe the equal-weight mean of the models, and every model also gets its own result.
- The backward run uses the same crops and the same scale as the forward run.
- The review flag uses only the round-trip error (tolerance 0.5 px), as in the supplied script.

## Consequences

- Every run documents its own reliability, and the reports state what they do not prove.
- Inference takes twice as long unless `--no-ai-uq` is used.
- The numbers are not calibrated. On known displacements the round-trip error is only weakly related to the true error ([note](../notes/ai-prediction-uq.md)).
- Still to be decided:
  - how the models are combined into the final field (`rficlib.uncertainty.fuse_fields`);
  - whether the spread between models should also trigger the review flag (proposed: yes, because the flag misses most of the disagreement near the crack);
  - whether the data-bar crop should remove the three black rows in the TIFFs ([note](../notes/raw-image-uq.md)).
