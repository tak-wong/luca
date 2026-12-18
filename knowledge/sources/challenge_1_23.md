---
title: "Transcription: task description of challenge 1.23"
date: 2026-12-14
authors: [Tak Ming Wong, "Claude Opus 5.5"]
status: accepted
tags: [task, dic, source]
---

# Transcription of `challenge_1_23.pdf`

Faithful Markdown transcription of [`challenge_1_23.pdf`](challenge_1_23.pdf) (8 pages), transcribed by Claude Opus 5.5 on 2026-12-14.
Do not edit the content; if the PDF changes, re-transcribe.
Page breaks are marked `<!-- p. N -->`. Figures are described in square brackets; equations are in LaTeX.
Spelling as in the original (including "Cloude Opus 5.5").

<!-- p. 1 -->

# Task Description: AI-Based Displacement and Strain Measurement as a Fast Alternative to Digital Image Correlation

This description was created using Cloude Opus 5.5.

## Summary

We are looking for an ML/AI method that determines displacement and strain fields from microscope images of a mechanically loaded specimen.
It should be fast enough for the evaluation to run while the test is still in progress.
Object Detection and Tracking are also possible fields of application for the searched method.

Today we use Digital Image Correlation (DIC) based on cross-correlation.
It is accurate, but too slow for evaluation during the test.
The goal is a significantly shorter computation time per image with comparable accuracy.

In computer science terms: the problem is closely related to optical flow and image registration.
The difference lies in very small motions (often below one pixel) and correspondingly high accuracy requirements.

## 1 Background: The Mechanical Test Under the Microscope

A material specimen is loaded in a testing device while a microscope continuously photographs its surface.
From these images we want to determine how the material deforms locally.

1. **Specimen preparation:** A random, high-contrast dot pattern, the so-called speckle pattern, is applied to the surface. It acts like a fingerprint: every small image region looks different and can therefore be found again in the next image.
2. **Loading:** A testing machine or in-situ testing stage pulls, compresses or bends the specimen. Force and displacement are recorded in parallel.
3. **Image acquisition:** A microscope records an image series. The method should work flexibly with images from different microscopes, from light microscopy to scanning electron microscopy (SEM), and at different magnifications. The first image shows the unloaded state and serves as the reference image; each subsequent image shows a higher load state.
4. **Evaluation:** By comparing the reference image with the current image, we compute how far each point on the surface has moved and how strongly the material has been strained there.

Why this matters: materials do not deform uniformly.
It is precisely the local differences, for example at grain boundaries, inclusions or ahead of an emerging crack, that reveal how and where a material fails.
The machine's force-displacement curve, by contrast, only provides an average over the entire specimen.

<!-- p. 2 -->

## 2 The Problem: Computation Time Prevents Online Evaluation

Classical DIC solves a separate iterative optimisation problem for every measurement point in every image.
The effort scales with number of points × number of images × iterations.
Just 10,000 points and 1,000 images already mean 10 million individual optimisations.

In practice, evaluation therefore only takes place after the test.

What evaluation during the test would make possible:

- **Targeted test control:** e.g. stopping as soon as deformation localises or a crack begins to form.
- **Identifying regions of interest:** immediately capturing higher-magnification images there.
- **Detecting problems early:** loss of focus, image drift, a detaching pattern or a slipping grip.
- **Live strain measurement:** as a virtual extensometer, e.g. for controlling the testing machine.

"Quasi-online" here means: the result for one image is available before the next image is acquired.
The specific target time therefore depends on the frame rate.

## 3 The Task

Develop an ML/AI model that determines the displacement fields u(x, y), v(x, y) and the strain fields εxx, εyy, εxy from a reference image and a current image.

1. **Build the data basis:** generate synthetic image pairs with known deformation and prepare our experimental data (Section 7).
2. **Develop and train the model:** map image pairs to dense displacement fields; estimate strains directly or derive them from the displacements.
3. **Compare:** benchmark accuracy and speed (Section 6).
4. **Build a pipeline:** process new images automatically during the test and display the results live.

<!-- p. 3 -->

### Schematic Diagram

[Figure 1, a flow chart titled "A fast AI path enables evaluation during the running test", subtitle "Data flow from the test via two evaluation paths to the fields; the sought AI path is highlighted".
Top left, "Mechanical test": a dog-bone specimen with speckle pattern pulled by forces F; "Specimen with speckle pattern is loaded. Microscope continuously captures images".
Top right, "Input: image series and metadata": reference image I₀ and current image Iₙ; "+ Pixel size (µm/px)", "+ ROI mask, optional", "+ Force, travel, time".
Middle left, "Today: classical DIC": "1. Lay a grid of subsets over I₀; 2. Find subset in Iₙ via cross-correlation; 3. Iteratively fit the warp (sub-pixel); 4. Repeat for every measurement point"; "Effort ∝ points × images × iterations"; "Result usually only after the test".
Middle right (highlighted), "Goal: AI model": "1. Feed image pair (I₀, Iₙ) into network; 2. Network estimates whole field at once; 3. Optional: short classical refinement; 4. Also output confidence per pixel"; dashed box "Trained beforehand: synthetic image pairs with known deformation + DIC reference"; "Result before the next image".
Arrows "after the test" (from DIC) and "during the test" (from AI model) lead to the bottom box "Output: fields and key values per image": "Displacement fields" u(x, y), v(x, y) "in px and µm"; via ∂/∂x to "Strain fields" εxx, εyy, εxy "in % or µm/m"; "Confidence + metrics": confidence map and a Strain(t) curve "for the live display".
An arrow from the output back to the mechanical test is labelled "Online feedback: control the test and detect problems early".]

*Figure 1: Schematic diagram (AI generated): At the top, the test produces the image series, which together with the metadata forms the input. On the left is today's DIC evaluation, on the right the AI path we are looking for; both deliver the same output. Only the fast AI path allows feedback into the running test (arrow at bottom left).*

## 4 Input

For each evaluation, the model receives an image pair consisting of the reference image and the current image, plus some metadata.

| Input | Description | Format |
|---|---|---|
| Reference image I₀ | Image of the unloaded specimen with speckle pattern | greyscale, [8/16] bit, |
| Current image Iₙ | Image at load step n; arrives continuously during the test | same as I₀; |
| Region of interest | Mask of the specimen area to be evaluated, excluding edges and grips | binary image or polygon |
| Pixel size | Conversion from pixels to physical length; varies with microscope and magnification, so it is supplied per image series | µm/pixel |
| Test data | Force, crosshead displacement and timestamp per image <!-- p. 4 --> | table (CSV), synchronised with the images |
| Previous result | Displacement field of image n−1 as initial guess | array, same as the output |

Note on large deformations: at some point the current image barely resembles the reference image.
In that case, evaluation is done incrementally (image n against image n−1) and the results are accumulated.
The model should support both variants.

## 5 Output

For each image, the model delivers displacement and strain fields, an indication of reliability and a few key values for the live display.

| Output | Description | Format |
|---|---|---|
| Displacement fields u(x, y), v(x, y) | Displacement of every point in x- and y-direction relative to the reference image | 2 channels, dense (per pixel) or on a grid; in pixels and µm |
| Strain fields εxx, εyy, εxy | Local strain in x- and y-direction and shear | 3 channels; dimensionless, in % or µm/m |
| Derived quantities | Principal strains, equivalent strain (e.g. von Mises) | 1 channel each |
| Confidence map | Reliability of each value; flags e.g. cracks, pattern loss, blur | 1 channel, range 0 to 1 |
| Runtime | Computation time per image | milliseconds |

Visualisation: colour maps of the fields overlaid on the microscope image, as known from DIC software, plus the evolution of the confidence map over test time.

## 6 Requirements and Success Criteria

The method is successful if it is fast enough for the running test.

The model should be robust against:

- different imaging conditions: images from light microscopy to SEM at different magnifications, so the speckle size in pixels varies
- image noise and fluctuations in brightness and contrast
- slight blur and focus drift
- image drift and scan distortions, especially in the SEM
- large deformations and localisation, e.g. shear bands or necking
- cracks, i.e. jumps in the displacement field
- changes to or partial loss of the pattern

<!-- p. 5 -->

Traceability: for scientific use, it must be clear when the model is uncertain.
A confidence map or an automatic fallback to classical DIC in critical regions is therefore desired.

## 7 Training and Validation Data

Real experiments do not provide an exactly known deformation (ground truth).
Training will therefore rely mainly on synthetic data, with validation on real data.

| Data source | How it is generated | Strength | Weakness |
|---|---|---|---|
| Synthetic image pairs | Real or simulated speckle images are warped with a known displacement field, plus noise and brightness changes | exact ground truth, unlimited data | gap between simulation and reality |
| Experimental image series | our test data | realistic images and disturbances | no exact ground truth |

The synthetic speckle pattern should match the real one in dot size, density and contrast.
We will provide sample images of our pattern.

<!-- p. 6 -->

## 8 Glossary

| Term | Explanation |
|---|---|
| Speckle pattern | Random, high-contrast dot pattern on the specimen surface; provides the texture that is tracked |
| Subset (facet) | Square image region around a measurement point that is searched for as a whole in the next image |
| Reference image | Image of the undeformed initial state to which all displacements refer |
| Displacement u, v | Distance a surface point moves in the x- or y-direction |
| Strain ε | Relative change in length, e.g. 0.01 = 1 %; derivative of displacement with respect to position |
| Shear strain εxy | Change in angle: a rectangle becomes a parallelogram |
| µm/m (microstrain) | 10⁻⁶ strain; 1,000 µm/m = 0.1 % |
| Shape function | Model of how a subset may deform: translation, stretching, shearing, rotation |
| ZNCC / ZNSSD | Normalised similarity measures between two grey-value regions; basis of DIC matching |
| Localisation | Deformation concentrates in a narrow region; often a precursor to failure |
| In-situ test | Loading takes place directly inside the microscope; images are acquired during loading |
| Virtual extensometer | Two image points whose change in distance is evaluated like a mechanical strain gauge |
| SEM | Scanning electron microscope |

## Appendix: Fundamentals: How Classical Digital Image Correlation Works

DIC tracks small image regions from the reference image into the deformed image and derives displacements and strains from them.

### Appendix.1 Tracking Image Regions (Subsets)

1. A grid of measurement points is laid over the reference image. Each point is surrounded by a square window, the subset (typically a few dozen pixels wide).
2. For each subset, the deformed image is searched for the location where the grey-value pattern matches best. The similarity measure is a normalised cross-correlation (e.g. ZNCC) or a <!-- p. 7 --> normalised sum of squared differences (ZNSSD). Both are robust against changes in brightness and contrast.
3. The subset does not only translate; it is also stretched, sheared and rotated. It is therefore warped using a shape function, usually affine: displacement plus its gradients.
4. An iterative optimisation (e.g. Gauss-Newton, IC-GN) yields the displacement with sub-pixel accuracy. This requires interpolating grey values between pixels (bicubic or B-spline).

The result is one displacement vector (u, v) per measurement point: u in the x-direction, v in the y-direction.
Taken over all points, this gives a displacement field.

### Appendix.2 From Displacement to Strain

Strain is the relative change in length, e.g. 0.01 = 1 %.
It is obtained from the spatial derivatives of the displacement field.
For small deformations:

$$
\varepsilon_{xx} = \frac{\partial u}{\partial x}, \qquad
\varepsilon_{yy} = \frac{\partial v}{\partial y}, \qquad
\varepsilon_{xy} = \frac{1}{2}\left(\frac{\partial u}{\partial y} + \frac{\partial v}{\partial x}\right)
$$

For large deformations, the Green-Lagrange strain is used instead, for example, which additionally contains quadratic terms:

$$
E_{xx} = \frac{\partial u}{\partial x} + \frac{1}{2}\left[\left(\frac{\partial u}{\partial x}\right)^2 + \left(\frac{\partial v}{\partial x}\right)^2\right]
$$

Important for model development: derivatives amplify noise.
Small errors in u and v become clearly visible in the strain.
This is why displacement accuracy is so critical.

### Appendix.3 Orders of Magnitude

Guide values from the literature; to be replaced with values from our experiments.

| Quantity | Typical range |
|---|---|
| Displacement between two consecutive images | fractions of a pixel to a few pixels |
| Measurement accuracy of classical DIC with good images | approx. 0.01 to 0.05 pixels |
| Strains in the elastic regime | below approx. 0.5 % |
| Strains in the plastic regime | several percent, locally much higher |

### Appendix.4 Relation to Familiar Computer Science Problems

DIC is a form of image registration, or an optical flow problem: the goal is a dense motion field between two images.
Compared with the typical optical flow scenario (videos of streets or people), there are important differences:

- **Small, smooth motions:** The required accuracy is one to two orders of magnitude higher than in video applications.
- **No semantic image content:** The image shows only random texture, created specifically to be matched.

<!-- p. 8 -->

- **Physical post-processing:** Derivatives are computed from the field. Systematic errors therefore matter more than a visually plausible result.
- **Discontinuities:** When cracks form, the displacement field jumps. This should be represented correctly or at least detected.
