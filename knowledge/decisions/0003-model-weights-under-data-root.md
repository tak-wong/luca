---
title: Pretrained model code and weights under the data root
date: 2026-12-15
authors: [Tak Ming Wong, "Claude Opus 5.5"]
status: accepted
tags: [infrastructure, models, dictr]
---

# 0003 — Pretrained model code and weights under the data root

## Context
Notebook `codes/notebooks/002_DICTr.ipynb` runs the released DICTr checkpoints (https://github.com/vincentjzy/dictr, Apache-2.0).
The network code and the checkpoints are third-party, large and not on PyPI, and github.com is not reachable from the Claude Code sandbox, so an agent cannot fetch them.
The team shares one Maxwell data folder already (ADR 0002).

## Options considered
- Vendor the network code into `rficlib`: self-contained, but copies third-party code (licence notice, drift from upstream) and still leaves the weights to be fetched.
- Clone into the repository (`codes/third_party/`, gitignored): one copy per clone, and the weights fill each user's DUST quota.
- Clone into the shared data root: one copy for the team, read-only for agents, outside git.

## Decision
- Third-party model code and weights live in `$RFIC_DATA_ROOT/models/<model-id>/`, staged by a human (for DICTr: `git clone https://github.com/vincentjzy/dictr models/dictr`).
- Code locates them with `rficlib.paths.model_dir("<model-id>")`; `DICTR_ROOT` overrides the location for DICTr (`rficlib.dictr.dictr_repo`).
- Nothing from `models/` is committed. Notebooks and scripts print the git commit of the clone and the SHA-256 of the checkpoint they used.
- Checkpoints are loaded with `torch.load(..., weights_only=True)`.

## Consequences
- Agents can run the models but cannot update them; a human pulls a newer upstream version deliberately.
- Users without access to the shared folder clone the model into their own data root (or set `DICTR_ROOT`).
- Tests that need real weights are skipped when the model is not staged.
