---
title: Zero-shot ensemble of pretrained models as the inference module
date: 2026-12-16
authors: [Tak Ming Wong, "Claude Opus 5.5"]
status: draft
tags: [inference, ensemble, uncertainty, dictr, raft, sea-raft, interfaces]
---

# 0004 — Zero-shot ensemble of pretrained models as the inference module

Status `draft` until U (uncertainty quantification) agrees to the output format in [the inference-ensemble note](../notes/inference-ensemble.md).

## Context
- The organisers confirmed on 2026-12-16 that no further microscope images will be provided. The two pairs of the `example` dataset are the only real test cases.
- Fine-tuning on two real pairs is not meaningful, so the network work package (N) changes from "fine-tune DICTr" (team split) to "run several pretrained models without training".
- U combines several estimates with uncertainty quantification and needs them in one agreed format. P (preprocessing) delivers denoised, masked and windowed images later.

## Options considered
- **One model (DICTr v2 supervised) only.** Simplest, best tested here (2026-12-16 benchmark). It gives U nothing to ensemble except test-time variants.
- **Several pretrained checkpoints and architectures, run zero-shot.** Gives U different error modes without training. RAFT and SEA-RAFT are not trained on speckle and are expected to be less accurate.
- **Fine-tuning on synthetic data.** Possible in principle, but without real data to validate it, and with no time budget left. Dropped.

## Decision
- `rficlib.ensemble` is the inference module: `run_ensemble(ref, tar)` / `Ensemble(...)(ref, tar)` returns a `FieldSet` with one field per member.
- **Members** (registered in `rficlib.ensemble.MEMBERS`, default set in `DEFAULT_MEMBERS`):
  - DICTr v2 supervised, v2 Base, v2 Smooth and v1. WithoutMrDGC is registered but not a default.
  - torchvision RAFT large (C+T+SKHT V2).
  - SEA-RAFT M (Spring checkpoint).
  - No test-time augmentation and no classical DIC for now.
- **The module does what a model needs to work, and nothing else:**
  - validation (2-D, same shape, finite, gray values 0–255);
  - global integer pre-shift by phase correlation;
  - downsampling scale per member (DICTr: speckle dots to 3 px; RAFT family: 1.0);
  - tiling and stitching;
  - output on the full reference grid, NaN outside the overlap.
- **Preprocessing stays with P:** denoising, ROI/crack masks and the intensity window.
- **Missing weights raise by default** and list every missing member. Skipping is opt-in (`missing="skip"`, `--skip-missing`) and recorded in the metadata.
- **Third-party code and weights follow [ADR 0003](0003-model-weights-under-data-root.md):** `models/raft/`, `models/sea-raft/`.

## Consequences
- The fields are reproducible from the metadata: checkpoint, SHA-256, code commit, scale, tiling, environment.
- U can start on DICTr members now. RAFT and SEA-RAFT members need a human to stage their weights first.
- Member spread mixes model bias (different training data, resolution at 1/8 for the RAFT family) with noise. U should group or weight members by family rather than take a plain mean.
- SEA-RAFT's sigma is not a sub-pixel error bar; see the note.
- Follow-up:
  - choose RAFT-family scales with the known-field benchmark of notebook 004 once staged;
  - decide whether DICTr's target dot size moves from 3 px to about 2.1 px, as that benchmark suggests.
