---
title: Preprocessing is selected per estimator on synthetic ground truth, no preprocessing by default
date: 2026-12-16
authors: [Sven Schimek, "Claude Opus 5.5"]
status: draft
tags: [preprocessing, validation, method]
---

# 0005 — Preprocessing is selected per estimator on synthetic ground truth, no preprocessing by default

## Context

Preprocessing (smoothing, contrast enhancement, sharpening, rescaling, registration) can improve or degrade the accuracy of DIC and optical-flow estimators.
Which steps help depends on the estimator and on the images: in notebook 004, smoothing plus stronger downsampling cut the zero-shot DICTr error by 30–45 % (conversation), while in the synthetic benchmark of `rficlib.prep` most filters degrade ZNSSD subset DIC ([note](../notes/preprocessing-agent.md)).
The experimental pairs have no ground truth, so visual quality or ground-truth-free proxies cannot establish accuracy; proxies such as forward-backward consistency even reward smoothing that flattens real deformation.

## Options considered

1. **One fixed preprocessing per dataset** (for example Gaussian σ = 1 px): simple, but wrong as soon as the estimator or the imaging conditions change; in the benchmark, fixed strategies were harmful in a large share of scenario/estimator combinations.
2. **Image-quality heuristics alone** (choose by noise level or contrast): no evidence that the displacement improves.
3. **Optimising proxies on the real pair**: biased towards smoothing; cannot detect bias or flattened deformation.
4. **A learned preprocessing network**: excluded by the task brief for this component (no self-supervised learning, no network trained only for preprocessing); also needs training data.
5. **Selection on a synthetic calibration suite built from the real pattern**, with rule-based narrowing of the candidates, a budgeted search, held-out validation and no preprocessing as the default.

## Decision

Option 5, as implemented in `rficlib.prep` (agent, optimiser, benchmark).
A pipeline is used only if it passes the held-out acceptance criteria (J ≤ 0.97, bootstrap interval below 1, ≥ 75 % of cases improved, no case > 10 % worse, constraints satisfied); otherwise no preprocessing is applied.
Rule-based steps that do not change accuracy claims (masking of saturated regions, exact integer registration for estimators that start from zero) are applied by the diagnosis and always composed back.
Real-pair proxies and the realism check are reported as supporting evidence only.

## Consequences

- Decisions transfer only as far as the calibration suite resembles the real images; the agent therefore matches the noise level and its directional correlation and reports a realism check (forward-backward error, 1 − ZNCC and valid fraction, synthetic versus real).
  When the suite is much easier than the real pair, its held-out result is no evidence for that pair. Example: on the BMP pair subset DIC is valid at 4 % of the real points and 83 % of the synthetic ones; with the default configuration the agent still accepted `gaussian(0.504)` and only stated a caveat next to the decision. Such pairs need a degradation model that resembles them. Whether a failed realism check should also veto acceptance is open.
- Preprocessing has to be re-selected for every estimator (subset DIC, TV-L1, DICTr, later the fine-tuned network); the estimator is an input of the agent.
- With the default four held-out cases, borderline decisions (gains of a few per cent) can flip between runs with slightly different search paths; final decisions for a paper should use more validation cases.
- A full run takes about 1 min per pair on a login node with subset DIC; DICTr needs a GPU batch job.
