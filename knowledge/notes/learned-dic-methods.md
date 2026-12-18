---
title: Learned DIC for microscopy: methods, pitfalls, evaluation
date: 2026-12-14
authors: [Tak Ming Wong, "Claude (claude.ai)", "Claude Opus 5.5"]
status: draft
tags: [dic, optical-flow, literature, evaluation]
---

# Learned DIC for microscopy: methods, pitfalls, evaluation

Distilled from a claude.ai conversation on 2026-12-14, packaged as the skill an internal development log (not published) (files `SKILL.md`, `reference.md`, `scripts/`).
The discussion is recorded in an internal development log (not published); the task itself is in [`task-challenge-1-23.md`](task-challenge-1-23.md).

**Trust:** literature numbers are as reported by the cited authors, and neither they nor the links have been checked from this repository (the sandbox has no web access).
Verify each source before quoting it in the manuscript.
Arithmetic estimates (memory, strain noise, throughput) were re-checked on 2026-12-14 and are consistent.

## Core conclusions
1. **DIC is not ordinary optical flow.** Required accuracy ~0.01–0.05 px; motions sub-pixel to a few px; random speckle without semantics; strain is a derivative (noise amplified); cracks are real discontinuities. Judge methods by bias, random error and spatial resolution, not endpoint error alone.
2. **RAFT-family architectures fit DIC conceptually, stock RAFT does not** (see below). Published fixes: RAFT-DIC (no encoder downsampling, fewer pyramid levels), local correlation, SEA-RAFT mixture-of-Laplace uncertainty, WAFT (warping instead of a cost volume).
3. **Do not use SAM/DINO encoders as the matching backbone**: stride 14–16, trained to be invariant to exactly the small shifts DIC measures, and the RAFT update block must be retrained anyway. Use SAM for ROI/specimen masks and DINO features for frame-level anomaly flags (focus loss, pattern damage).
4. **The baseline to beat is GPU classical DIC** (FFT-CC or previous-frame initial guess + IC-GN), not the current offline software. GPU IC-GN reached ~1.1–1.7 × 10⁵ points/s in 2015, i.e. ~60–90 ms for 10,000 points. Learned DIC wins on dense output, no subset tuning, discontinuities and robustness, not automatically on speed.
5. **Best no-training candidate found: DICTr `checkpoints/v2/Supervised.pth`** (Apache-2.0), after rescaling images so speckle dots are ~2–4 px, on 256 × 256 tiles, inside a hybrid pipeline with an IC-GN/ZNCC check.
6. **Speckle size in pixels is the dominant variable** for learned models; a test at one magnification says little about another.

## RAFT mapped onto DIC
| RAFT component | DIC equivalent | Consequence |
|---|---|---|
| Feature encoder + correlation volume | ZNCC similarity between subsets | Learned, noise-robust similarity |
| GRU update with correlation lookups | IC-GN iterations | Iterative sub-pixel refinement |
| `flow_init` warm start | Initial guess from previous image | Matches the task's "previous result" input |
| Dense output + convex upsampling | No subset/step size | Keeps discontinuities that subsets smear |

Why stock RAFT is the wrong configuration:
- **Resolution:** correlation at 1/8 resolution; 3–5 px speckle is below one feature cell. RAFT-DIC removes encoder downsampling; DICTr matches globally at 1/4 and refines at 1/2.
- **Memory of the all-pairs volume** (2048 × 2048 image, fp32): 1/8 res ~4.3 × 10⁹ entries ≈ 17 GB; 1/4 ≈ 275 GB; full res ≈ 70 TB. Local correlation with radius 4 at full res ≈ 1.4 GB (or computed on the fly).
- **Large-motion pyramid** costs small-motion accuracy; reported working ranges: StrainNet < ~1 px, DICNet ~16 px, R3-DICnet ~30 px. Training on larger displacements raises small-displacement random error (Chi, Liu, Pan 2024). Handle large motion by pre-alignment or warm start instead.
- **Pretrained Sintel/Things weights** encode object edges: fine as initialisation, not as final model.
- **Loss:** L1 endpoint error ignores gradients; add a strain/gradient term and measure bias.
- **Uncertainty:** none in RAFT. SEA-RAFT predicts mixture-of-Laplace parameters (reported ~3× faster than RAFT at 1080p); Bayes-DIC Net uses a Bayesian network. Learned uncertainty is itself trained on synthetic data, so pair it with a warped-image ZNCC check.

## Approaches compared
| Approach | Examples | Strengths | Weaknesses | Assessment in the discussion |
|---|---|---|---|---|
| GPU subset DIC | paDIC-style FFT-CC + IC-GN | Traceable, known error theory | Subset tuning, smears discontinuities | Baseline to beat |
| Modified RAFT family | RAFT-DIC, RAFTcorr, SEA-RAFT, WAFT | Iterative, warm start, best DL accuracy | Needs surgery; heavy at full res | Strongest if training is possible |
| Global-matching transformers | DICTr (GMFlow-based), GMDIC | Large jumps without pre-alignment; DICTr ships weights | Cost grows with tile area² → tiling | Best zero-training option |
| Direct regression U-Nets | StrainNet, Deep DIC, DIC-Net | Simple, fast; Deep DIC predicts strain directly | Small range, single pass | Quick baseline |
| Edge-efficient flow | NeuFlow v2 | Embedded speed | Far from 0.01 px without retraining | Embedded only |
| PINN / neural fields | PINN-DIC | No training data, physics in loss | Per-pair optimisation, slow | Offline reference |
| Hybrid network + IC-GN | IMN-DIC (2025), GMA-initialised DIC (2023) | Traceable, ZNCC confidence for free | Two components | Favoured design |

Reported accuracy and speed: DIC-Net MAE ~0.013 px vs ~0.025–0.03 px for StrainNet-f; RAFTcorr claims 0.01–0.1 px and < 1 s/frame on GPU with 200+ px range; paDIC 1.66 × 10⁵ POI/s simulated, 1.13 × 10⁵ POI/s real; domain decomposition + modified RAFT 228 ms on a 150 × 1500 ROI vs > 3 s for parallel local DIC; DIC-Net spatial resolution 17.25 px.

## Robustness requirements → design
| Requirement (task p. 4) | Risk | Mitigation |
|---|---|---|
| Different microscopes / speckle sizes | Accuracy collapses for coarse speckle | Estimate dot size (autocorrelation), rescale to ~2–4 px dots; train across sizes |
| Noise, brightness, contrast | Low with augmentation | Augment; one fixed intensity window per series |
| Blur / focus drift | Silent degradation | Augment PSF; confidence map |
| SEM drift and scan distortion | Measured as real displacement by any matcher | Explicit correction (scan-line shift, spatial and drift distortion) |
| Large deformation / localisation | Outside training range | Warm start, pre-alignment, reference updating, shear-band training fields |
| Cracks | Strain undefined at the jump | Step fields in training; dense output; mask strain; CrackPropNet locates discontinuities |
| Pattern loss | Plausible but wrong fields | Warped-image ZNCC confidence + IC-GN fallback |

## Pitfalls
- Incremental evaluation accumulates error (random ~√n, bias ~n). Prefer reference-based correlation with warm start; compose increments, never add them: u₀ₙ(X) = u₀,ₙ₋₁(X) + uₙ₋₁,ₙ(X + u₀,ₙ₋₁(X)).
- SEM scan-line shifts, spatial and drift distortion look like real displacement; correct them explicitly.
- Per-image 16 → 8 bit autoscaling creates artificial brightness changes; use one fixed window for the whole series.
- Strain noise ≈ 0.7 σᵤ / h for a central difference over ±h px: σᵤ = 0.02 px, h = 10 px → ~0.14 % strain noise, large compared with elastic strains (< 0.5 %).
- Learned models give smooth, plausible fields even where wrong; always pair them with a physics-based check (warped-image ZNCC).

## Evaluation protocol (proposed)
- Sub-pixel translation sweep 0 → 1 px: bias curve and random error.
- DIC Challenge Star images or sinusoid periods: spatial resolution (period at 10 % amplitude attenuation, as in the StrainNet paper).
- Uniform strain 0.5 % and 2 %: error of fitted strain.
- Real rigid stage translation and static noise pairs (real-data ground truth).
- A real loading test against a GPU IC-GN reference, with end-to-end runtime.
- Confidence calibration: does low confidence coincide with high error?
- Exact synthetic ground truth without interpolation bias: render speckle analytically (Gaussian dots) or warp 4–8× oversampled and area-downsample.

## Training data (options, nothing decided)
- Textures: own speckle images plus synthetic dots matched in size, density, contrast (Boolean model).
- Fields: random control-point/B-spline fields (DICTr: Gaussian control values, σ 0.5 px on 4–64 px grids and 2.5 px on 24–60 px grids; v2 scales by 1.5), FE simulations, sinusoids, shear bands, Heaviside jumps, rigid motion.
- Imaging: Poisson-Gaussian noise, gain/offset/gamma, blur, 8/16-bit quantisation, SEM line shifts and drift.
- Reference effort: DICTr trained on 3,200 pairs; supervised 8 h on 2 × RTX 3090 Ti (batch 12); unsupervised 13 h on 8 × Tesla M40 (batch 8).

## DICTr facts and gotchas (repo `vincentjzy/dictr`, checked in the conversation, Dec 2026)
- Checkpoints: `v1/step_080000.pth` (supervised, 128 px tiles, 7.5 M params); `v2/Supervised.pth` (256 px, 14.6 M); `v2/Base.pth`, `Smooth.pth`, `WithoutMrDGC.pth` (unsupervised, 256 px). Load with `torch.load(..., weights_only=True)['model']`.
- Model args: `num_scales=2, upsample_factor=2, attention_type='swin'`; v1 `feature_channels=128, num_transformer_layers=12, attn_splits_list=[2,8]`; v2 `feature_channels=256, num_transformer_layers=6, attn_splits_list=[4,16]`; both `corr_radius_list=[-1,4], prop_radius_list=[-1,1]`.
- Input: single-channel float tensor in 0–255 (`normalize_img` divides by 255); 8-bit only. Tile sides multiples of 32 (v2) or 16 (v1); trained at 256 (v2) and 128 (v1).
- No initial-flow input (warm start needs pre-warping) and no confidence output. Training displacement spread σ 0.5–3.75 px; v2 still handled a 12 px shift in tests, v1 did not.
- Bug: `--v1 False` and `--supervised False` parse as True (`type=bool`); fix with `type=lambda s: s.lower() == 'true'`. So `experiment_v2.sh` runs the v1 experiments and `train_v2.sh` trains supervised.
- Broken paths in `experiment.py` (tension, `mei_128`, crack images not shipped); inference hard-codes `.cuda()`. Write an own wrapper. Dataset generator is MATLAB (`main_v1.m`, `main_v2.m`).

## Sources (as given in the conversation; not verified here)
- RAFT: https://arxiv.org/abs/2003.12039 (torchvision `raft_large` ships pretrained weights)
- SEA-RAFT: https://arxiv.org/abs/2405.14793
- WAFT: https://arxiv.org/abs/2506.21526
- GMFlow: https://arxiv.org/abs/2111.13680
- NeuFlow v2: https://arxiv.org/abs/2408.10161
- RAFT-DIC: Pan & Liu, Exp. Mech. 64:1199–1213 (2024), https://research.buaa.edu.cn/en/publications/user-independent-accurate-and-pixel-wise-dic-measurements-with-a-/
- Domain decomposition for DL-DIC: Chi, Liu, Pan, Exp. Mech. 64:575–586 (2024), https://doi.org/10.1007/s11340-024-01040-6
- RAFTcorr: https://zachtong.github.io/raftcorr-web/ ; preprint https://www.researchsquare.com/article/rs-9452500/v1
- StrainNet: https://arxiv.org/abs/2009.03993 ; code and weights https://github.com/DreamIP/StrainNet
- Deep DIC: https://arxiv.org/abs/2110.13720
- DIC-Net: https://github.com/mfkiwl/DIC-Net
- DICTr: https://github.com/vincentjzy/dictr (Apache-2.0); doi 10.1016/j.optlaseng.2024.108568 and 10.1016/j.optlastec.2026.114939
- RealWorldSpeckle dataset (DICTr v2): https://opencorr.org/wp-content/uploads/2026/03/RealWorldSpeckle.7z
- PINN-DIC: https://arxiv.org/abs/2409.00956
- Bayes-DIC Net: https://arxiv.org/abs/2512.04323
- paDIC (GPU IC-GN): https://doi.org/10.1016/j.optlaseng.2015.01.012
- Real-time GPU DIC sensor (Fraunhofer IPM): https://doi.org/10.3390/app9102025
- IMN-DIC (network init + IC-GN): https://pure.bit.edu.cn/en/publications/a-robust-deep-learning-assisted-digital-image-correlation-for-def/
- SEM artefact correction in DIC: https://doi.org/10.1007/s11340-018-00469-w
- CrackPropNet: https://arxiv.org/abs/2303.05957
- RoMa: https://arxiv.org/abs/2305.15404
- FlowSeek: https://arxiv.org/abs/2509.05297
- SAMFlow: https://arxiv.org/abs/2307.16586
- GMDIC, GMA-initialised DIC (2023), DICNet, R3-DICnet: [citation needed]
