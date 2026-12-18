---
title: "Task: challenge 1.23, AI-based displacement and strain measurement"
date: 2026-12-14
authors: [Tak Ming Wong, "Claude Opus 5.5"]
status: active
tags: [task, dic, requirements]
---

# Task: challenge 1.23

Distilled from [`sources/challenge_1_23.pdf`](../sources/challenge_1_23.pdf) (transcription: [`sources/challenge_1_23.md`](../sources/challenge_1_23.md)).
Page references `(p. N)` point to the PDF; when this note and the source disagree, the source wins.

## Goal
Build an ML/AI model that takes a reference image I₀ and a current image Iₙ of a speckle-patterned specimen under mechanical load and returns dense displacement fields u(x, y), v(x, y) and strain fields εxx, εyy, εxy (p. 2).
It replaces classical subset-based DIC, which is accurate but too slow to run during the test (p. 1–2).
Target: "significantly shorter computation time per image with comparable accuracy" (p. 1); the result for one image must be ready before the next image is acquired ("quasi-online"), so the time budget depends on the frame rate (p. 2).
Viewed as computer vision, it is optical flow / image registration with sub-pixel motions and much higher accuracy requirements (p. 1, p. 7–8).

## Work packages (p. 2)
1. Data basis: synthetic image pairs with known deformation, plus preparation of the experimental data.
2. Model: image pair → dense displacement; strain estimated directly or derived from displacement.
3. Benchmark accuracy and speed.
4. Pipeline: process new images automatically during the test and display results live.

## Inputs (p. 3–4)
| Input | Format |
|---|---|
| Reference image I₀ (unloaded) and current image Iₙ (load step n) | greyscale, 8 or 16 bit |
| Region of interest (excludes edges, grips) | binary mask or polygon |
| Pixel size, per image series | µm/pixel |
| Force, crosshead displacement, timestamp per image | CSV, synchronised with images |
| Previous result (field of image n−1) | initial guess, same array format as output |

Both evaluation modes must be supported: against the reference (Iₙ vs I₀) and incremental (Iₙ vs Iₙ₋₁, results accumulated) for large deformations (p. 4).

## Outputs (p. 4)
| Output | Format |
|---|---|
| Displacement u, v relative to I₀ | 2 channels, per pixel or on a grid; px and µm |
| Strain εxx, εyy, εxy | 3 channels; dimensionless, % or µm/m |
| Principal strains, equivalent strain (e.g. von Mises) | 1 channel each |
| Confidence map (flags cracks, pattern loss, blur) | 1 channel, 0 to 1 |
| Runtime per image | ms |

Visualisation: field colour maps overlaid on the microscope image, and the confidence map over test time (p. 4).
Strain definitions (p. 7): small strain εxx = ∂u/∂x, εyy = ∂v/∂y, εxy = ½(∂u/∂y + ∂v/∂x); for large deformations e.g. Green-Lagrange, Exx = ∂u/∂x + ½[(∂u/∂x)² + (∂v/∂x)²].

## Success criteria and robustness (p. 4–5)
- Primary: fast enough for the running test.
- Robust against: light microscopy to SEM at different magnifications (speckle size in px varies); noise, brightness and contrast changes; slight blur and focus drift; image drift and SEM scan distortions; large deformation and localisation (shear bands, necking); cracks (displacement jumps); pattern change or partial loss.
- Traceability: the model must show when it is uncertain, via a confidence map or automatic fallback to classical DIC in critical regions.

## Data strategy (p. 5)
- Train mainly on synthetic pairs: real or simulated speckle images warped with a known field, plus noise and brightness changes. The synthetic speckle must match the real one in dot size, density and contrast.
- Validate on experimental series, which have no exact ground truth.
- The task provider will supply sample images of their pattern; the staged dataset is [`datasets/example`](../../datasets/example/README.md).

## Reference values (p. 7, literature guide values, to be replaced by own measurements)
| Quantity | Typical range |
|---|---|
| Displacement between consecutive images | fractions of a pixel to a few pixels |
| Classical DIC accuracy, good images | ≈ 0.01–0.05 px |
| Elastic strain | below ≈ 0.5 % |
| Plastic strain | several %, locally much higher |

## Implications for model development
Stated in the source:
- Derivatives amplify noise, so displacement accuracy is critical (p. 7).
- Systematic errors matter more than visually plausible fields (p. 8).
- Cracks make the field discontinuous; represent or at least detect them (p. 8).

## See also
- [Learned DIC methods](learned-dic-methods.md): approaches, pitfalls and evaluation protocol for this task.

## Open questions (not answered in the source)
- TODO: frame rate(s) of the experiments, hence the concrete time budget per image.
- TODO: quantitative accuracy target (e.g. px error) and the benchmark protocol: which DIC software and settings are the reference?
- TODO: hardware for inference during the test (GPU available at the instrument?).
- TODO: image sizes and pixel sizes of the experimental series. Known for the `example` TIFFs only: 37.22 nm nominal, from the file (see the data card).
- TODO: format of the `example` images: the source specifies greyscale 8/16 bit; the staged TIFFs are 8-bit palette and the BMPs 24-bit (see the data card), so conversion rules are needed.
- TODO: whether region-of-interest masks and force/time CSV files will be provided with the experimental data.
- Other applications named but not specified: object detection and tracking (p. 1).
