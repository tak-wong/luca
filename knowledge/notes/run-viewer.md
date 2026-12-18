---
title: Interactive page of a run
date: 2026-12-17
authors: ["Claude Opus 5.5 (Claude Code)"]
status: active
tags: [visualization, how-to, results]
---

# Interactive page of a run

`codes/scripts/view_run.py <run>` writes `<run>/viewer.html` from a folder of `run_rfic.py`. Code: `rficlib.viewer` (collects the data) and `viewer_template.html` (the page).
One file, no server, no downloads, no new dependency. Kibana was considered and not used: it needs a server and is made for logs and metrics, not for maps over images.

## Steps of the page

| Step | Shows |
|---|---|
| 1 Raw images | both images with a divider; whole image with low-texture blocks |
| 2 Preprocessing | raw against processed image with a divider (window or whole image), 128 px seams on and off, jump before and after the repair, filters |
| 3 AI models | one displacement map per model on the same scale |
| 4 Reliability | review flag, round-trip error, confidence, model disagreement |
| 5 Displacement and strain | maps, profile along a column, jump across the flagged area, motion of the reference image next to the recorded image |

## Movable window

- For images larger than 1024 px, the page shows a window of 512 × 512 px of a whole-image run. Above the text of every step, a small picture of the whole image marks the flagged areas in orange; drag the frame there, or in the whole-image views of steps 1 and 2. "Next flagged place" jumps to the places with the most flagged area.
- The page stores the maps of the whole image (every 2nd px for 3072 px images) and cuts the window out when it moves. Mean, confidence, model disagreement and largest principal strain are computed in the page, with the same formulas as `rficlib.ai_uq`.
- Colour scales follow the window: 1st to 99th percentile for u and v, 98th percentile of the absolute strain.
- Numbers for the window and for the whole image are shown side by side in step 4; the model table in step 3 is for the whole image.
- Runs on a crop (`--crop`) keep the old behaviour: the window is the crop and cannot move.
- `--window-size PX` sets the window smaller, so it can also move inside a crop. `--processed <folder of repair_seams.py>` shows those images instead of the images of the run, cut to the crop; the predictions stay those of the run, and step 2 says so.
- Pages of the final run, 2026-12-18 (no model run): `.cache/viewer/overall-20261218-000339-{tif,bmp}.html` (56 MB and 27 MB, local); TIFF with `--pixel-size-nm 37.22`, BMP in px only.
  The window starts on the crack at the right (`--zone-name crack`; TIFF `--window 1030 2560`, BMP `--window 859 1536 --backdrop deformed`), found in the flags of the chosen model: TIFF row 1385 at column 1980 to row 1265 at column 3000; BMP rows 1100 to 1130 from column 1750 to the edge. In the BMP pair the crack is only visible in the image under load. The page values match `final/final.npz` (u, v within one storage step; median uncertainty equal to `final.json`).
- Page of 2026-12-17 (no new model run): `output/runs/ai-uq-crack/viewer-new.html`, made with `--processed output/prep/processed-repaired --window-size 256 --window 136 128`. Jumps at crop column 256 unchanged (15.2 / 13.3 / 13.8 px).

## Raw against processed image

- The raw images are found through the paths and checksums in `run.json`, or for a repaired pair in `repair.json` of `repair_seams.py`. If they are missing or changed, steps 1 and 2 use the processed images and say so.
- The repair of the seams moves the content by up to a few px across the image. The page shifts the raw window by this amount at its centre, so raw and processed match there; at the edge of the window they can differ by a fraction of a pixel.

## How to read it

- **With `final/` (runs since `1380968`), the page shows the final field** of the workflow: the field of one chosen model, the most consistent one or the one forced with `--select` ([ADR 0009](../decisions/0009-final-field-from-the-most-consistent-model.md)). Nothing is mixed.
  - Steps 3 and 5 mark the chosen model ("· final"), and the profile draws it thick.
  - Step 4 shows the flag, round trip and confidence of the chosen model (`member_fb_px` of `ai_uq/maps.npz`), plus the ranking of `final.json`. The model disagreement stays the spread of all models around their mean.
  - Step 5: the strain is computed from the chosen field with the window of `final/` (31 px) and left out near its flagged pixels. Where it is shown, it equals `final.strain`.
  - "Uncertainty" switches every quantity to the uncertainty of `final/`: the RMS distance of all realizations from the chosen field. It is stored with a step of 1/400 of its range (up to 0.014 px off on the BMP page of the final run).
- **Without `final/` (older runs), the maps are the plain mean of the models**, with strain in a 21 px window.
- **Times next to the steps** are those of the implementation, not of the setup:
  - step 2 is the time to apply the chosen filters to the pair (`processed.runtime_s` of `preprocessing/result.json`), without the search for them;
  - step 3 is the inference of the chosen model, one direction (all models without `final/`);
  - step 4 has no time with `final/`: the round trip serves to choose the model and is not run for every frame.
- `--backdrop deformed` draws the maps over the image under load, moved back by the common shift of the window, for a crack that only opens under load (BMP pair). The maps keep the positions of the reference image, so at an opening they are off by the opening.
- Page title: "LUCA: Learning-based Uncertainty-guided Image Correlation Agents". The seams are called image artefacts on the page and are hidden by default, also in the tour.
- The jump is the mean of 20 px below minus the mean of 20 px above the longest flagged stretch of a column, 5 px away from it.
- Strain is the only quantity computed for the page (`strain_small`, 21 px window). It is left out where the window touches a flagged or unchecked pixel.
- The motion view moves the reference pixels by the predicted displacement, without the common shift of the image. Flagged pixels are not moved. Orange is a gap that opens or a flagged area.
- The page cannot know what a flagged area is. `--zone-name crack` is a statement of the user.
- µm appear only with `--pixel-size-nm`; 37.22 nm is the nominal value of the TIFFs.
- The maps of images larger than `--max-side-px` (1600 px) keep every n-th pixel and the images are averaged over n/2 px; all values stay in px of the full image.

## Seen on the crack crop

Run `output/runs/ai-uq-crack` (TIFF pair, crop 1040 2340 512 512, 3 models, CPU):

- **The crack is already there in the reference**, as a thin dark line. It opens further by 11 to 16 px in v, depending on model and column (columns 100, 256, 400), about 0.4 to 0.6 µm with the nominal pixel size. So the jump is the additional opening, not the crack width.
- The reference moved by the prediction resembles the recorded image, including the gap. This was judged by eye, not measured.
- The strain of the mean field is dominated by noise (largest principal strain, 1 % scale). It is not a result to present as a measurement.

## Limits
- On the laptop CPU, a whole-image run needs about 23 min per direction for three models; run it on a GPU. The page itself needs no model run.

- Not for runs whose preprocessing changes the pixel grid (filter `rescale`): the command stops with an error.
- The page script was run with Node and a stand-in for the browser that draws real pixels (`.cache/webtest/harness2.js`, not tracked): all steps, buttons, the tour, dragging the window to the corners, and values at points of four window positions against the saved fields (differences below 0.003 px). The rendered steps were looked at. Layout and dragging were not checked in a real browser by the author.
- The file contains the microscope images. The example images are licensed CC BY 4.0 (see the [data card](../../datasets/example/README.md)); check the permissions of other data before you pass a page on.
