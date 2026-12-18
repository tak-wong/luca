---
title: Inference ensemble (rficlib.ensemble) — usage, FieldSet format, model staging
date: 2026-12-16
authors: [Tak Ming Wong, "Claude Opus 5.5"]
status: active
tags: [inference, ensemble, uncertainty, dictr, raft, sea-raft, interfaces, how-to]
---

# Inference ensemble: usage, FieldSet format, model staging

Decision and scope: [ADR 0004](../decisions/0004-zero-shot-model-ensemble.md). Code: `codes/src/rficlib/ensemble.py` and the adapters `dictr.py`, `raft.py`, `searaft.py`; tiling in `tiling.py`.

## Usage

```python
from rficlib.ensemble import FieldSet, run_ensemble

fs = run_ensemble(ref, tar)                    # default members, least occupied GPU
fs = run_ensemble(ref, tar, ["dictr-v2s"], device="cpu", missing="skip")
fs.save("fields.npz"); fs = FieldSet.load("fields.npz")
fs.u_px[i], fs.v_px[i], fs.names[i], fs.members[i].runtime_ms
```

- **Input:** two 2-D arrays of the same shape with gray values 0–255, either integers or floats.
  - NaN or values outside 0–255 raise an error. Up to 1 GL beyond the range is clipped with a warning.
  - Masked pixels must be filled before inference; the mask is applied to the fields afterwards.
- **For many pairs,** use `Ensemble(members)(ref, tar)`. The models are loaded once, and loading time is not counted in `runtime_ms`.
- **CLI:** `codes/scripts/run_ensemble.py --list-members` shows which members are staged.
- **Both example pairs on full images:**
  - On an interactive GPU node: `bash codes/scripts/run_ensemble_interactive.sh`, configured with the environment variables `MEMBERS`, `DEVICE`, `OUT_DIR` and `CROP`.
  - As a batch job: `codes/scripts/run_ensemble.slurm`.
- **Visualising a run:** `codes/notebooks/005_ensemble_results.ipynb` loads the newest `.cache/fields/ensemble-*` folder, or `$RFIC_FIELDS_DIR`. It shows median fields, member spread, deviations, pairwise RMS, crack profiles, strain and uncertainty channels.
- **First full-image results:** 2026-12-16 inference-ensemble log.

## Preprocessing and ensemble in one command (2026-12-17)

`codes/scripts/run_rfic.py <reference> <deformed>` runs `rficlib.workflow.run_pair`: load, preprocess, ensemble, convert to source px, save.
Options and output files: `codes/README.md`.

- **Filter selection is independent of the ensemble** (decision of Tak Ming Wong, 2026-12-17): the agent uses `prep_default.yaml` with the deterministic estimator `tvl1`; it is not optimised for any pretrained model, to avoid bias. All members get the same images.
- The agent's global registration step is left out of the images for the ensemble, because the ensemble removes the integer shift itself and marks the border without data as NaN.
- If the agent rescales the images, fields are sampled back to the source grid (`fields_to_source`); `prealign` then still describes the processed images.
- Filtered values outside 0-255 are clipped; the clipped share is in `run.json`.
- **Reliability of the predictions** (added later on 2026-12-17): every member also runs with swapped images (`Ensemble.reverse`, same crops and scale); see [the note](ai-prediction-uq.md) and the [overview of all uncertainty stages](uncertainty-overview.md).
- **Final field:** the outputs are not combined. `rficlib.uncertainty.select_field` takes the field of the model with the best round trip ([ADR 0009](../decisions/0009-final-field-from-the-most-consistent-model.md), [field-uq note](field-uq.md#final-field)).

**Known weakness: the filters chosen with TV-L1 do not suit every member.**
RMSE in px on synthetic pairs with known displacement (two 600 px crops per example pair), without filter → with the filter the agent chose:

| Member | TIFF | BMP |
|---|---|---|
| dictr-v2s | 0.10 → 0.26 | 0.59 → 0.47 |
| dictr-v2u | 0.21 → 0.32 | 0.63 → 0.59 |
| raft-large | 0.18 → 0.19 | 0.21 → 0.23 |
| searaft-spring-m | 0.14 → 0.18 | 0.18 → 0.22 |

Chosen filters: TIFF background division with σ 4.71 px; BMP background division with σ 9.56 px, then Gaussian σ 1.02 px.
The other two members were not tested. Use `--prep artefacts` for a run without filters.
TODO: compare both modes on the real pairs with `run_rfic.py`. So far the command ran with the real models on two crops of the TIFF pair ([results](ai-prediction-uq.md)), not on full images.

## FieldSet format (`format_version` 1)

One `np.savez_compressed` file, loadable with `allow_pickle=False`:

| Key | Shape, dtype | Content |
|---|---|---|
| `u_px`, `v_px` | (M, rows, cols) float32 | Displacement along columns / rows in px of the reference grid; `ref(x, y) ≈ tar(x + u, y + v)`; NaN outside the overlap left by the integer pre-shift |
| `sigma_px` | same | Isotropic standard deviation per flow component; NaN for members without one (all except SEA-RAFT) |
| `confidence` | same | In [0, 1]; NaN for members without one |
| `metadata` | 0-d string | JSON; read with `json.loads(npz["metadata"].item())` |

**Metadata keys:**
- `format`, `format_version`, `convention`, `created_utc`.
- `members`: list in the order of axis 0. Each entry holds:
  - `name`, `family`, `key`, `label`;
  - `scale`, `scale_mode`, `target_dot_px`;
  - `tile_px`, `stride_px`, `batch_size`, `n_tiles`;
  - `checkpoint` (relative to the data root), `checkpoint_sha256`, `code_commit`;
  - `num_parameters`, `device`, `cudnn_used`, `channels`;
  - `sigma_definition`, `confidence_definition`, `options`;
  - `load_ms`, `runtime_ms`.
- `prealign`: `shift_px` (dx, dy), `peak`, `origin_px` (row, col), `overlap_shape`, `dot_size_px`, `runtime_ms`.
- `skipped`: members left out with `missing="skip"`, with the reason.
- `runtime_ms_total`.
- `inputs`: SHA-256 of the input arrays and the input dtype. The CLI adds the dataset, file names, file SHA-256, the bottom-band rows and the crop.
- `environment`: rficlib version and commit, Python, NumPy, torch, torchvision, CUDA, cuDNN, device, GPU, host.

**Changes against the team-split interface 2:**
- There is one isotropic `sigma_px` instead of `sigma_u_px` / `sigma_v_px`, because every current source is isotropic.
- Runtimes are per member, measured end to end with CUDA synchronisation: rescale, tiles, stitching, upsampling and pasting. The shared pre-alignment is recorded separately.

## Members

| Name | Model | Scale | Tile/stride (px) | Default |
|---|---|---|---|---|
| `dictr-v2s` | DICTr v2 supervised | auto, dots → 3 px | 256/192 | yes |
| `dictr-v2u` | DICTr v2 unsupervised Base | auto | 256/192 | yes |
| `dictr-v2u-smooth` | DICTr v2 unsupervised Smooth | auto | 256/192 | yes |
| `dictr-v1` | DICTr v1 supervised | auto | 128/96 | yes |
| `dictr-v2u-nomrdgc` | DICTr v2 unsupervised WithoutMrDGC (ablation) | auto | 256/192 | |
| `raft-large` | torchvision RAFT large, C+T+SKHT V2 | 1.0 | 512/384 | yes |
| `raft-large-ct`, `raft-small` | RAFT large C+T V2, RAFT small C+T V2 | 1.0 | 512/384 | |
| `searaft-spring-m` | SEA-RAFT M, Spring checkpoint | 1.0 | 512/384 | yes |
| `searaft-sintel-m`, `searaft-kitti-m` | SEA-RAFT M, Sintel / KITTI checkpoints | 1.0 | 512/384 | |

**DICTr batch size** (2026-12-17): 4 tiles for v2, 16 for v1 (before: 16 and 64).
Local matching samples one tensor of batch × channels × (tile/2)² × 81 values: 20.2 GiB for v2 and 10.1 GiB for v1 with the old batches, both above 2³¹ values.

- cuDNN rejected them (`CUDNN_STATUS_NOT_SUPPORTED`). The limit of 2³¹ values is inferred, not documented.
- On an RTX 4090 (24 GB, WSL) v2s took 0.48 s per tile with 16 tiles per batch, and 0.14 s with 4 tiles and cuDNN (run `20261217-200009-Referenz_oben`). Probable reason: the GPU memory overflowed.
- The batch size should change the fields only by rounding.
- Confirmed on full images, RTX 4090, trial run `overall-20261217-224539`: no cuDNN warning, `cudnn_used` true; TIFF v2s 8.2 s instead of 60.6 s, v1 6.0 s instead of 21.7 s.

Custom variants (for example DICTr with `target_dot_px=2.1`) are `MemberSpec(...)` objects passed in the member list.

## Caveats for uncertainty quantification

- **SEA-RAFT's sigma has a floor.**
  - With the released configs (`var_min = 0`), the small Laplace component has a scale b = 1 px.
  - So `sigma_px` ≥ √2 × scale px everywhere: it flags outliers and cannot express sub-pixel uncertainty.
  - `confidence` (the weight of the small component) is the more useful channel.
  - Derivation in the `rficlib.searaft` docstring.
- **Members differ in spatial resolution and training data.**
  - DICTr matches at 1/4 resolution and was trained on speckle. RAFT and SEA-RAFT work at 1/8 resolution, were trained on natural scenes, and see speckle dots of about 5 px at scale 1.0.
  - Disagreement between families is therefore largely model bias, not noise.
- **All members share one integer pre-shift.** A wrong shift breaks all of them. A phase-correlation peak below 0.02 warns.
- **No ROI or crack mask is applied.** The X mark and the crack (2026-12-16 log) are inside the fields.

## Staging RAFT and SEA-RAFT (human, outside the sandbox; ADR 0003)

```bash
cd $RFIC_DATA_ROOT/models
mkdir -p raft && cd raft
for f in raft_large_C_T_SKHT_V2-ff5fadd5 raft_large_C_T_V2-1bb1363a raft_small_C_T_V2-01064c6d; do
  wget https://download.pytorch.org/models/$f.pth
done
cd .. && git clone https://github.com/princeton-vl/SEA-RAFT sea-raft
```

- **SEA-RAFT checkpoints:**
  - Download `Tartan-C-T-TSKH-spring540x960-M.pth`, and optionally `Tartan-C-T-TSKH432x960-M.pth` and `Tartan-C-T-TSKH-kitti432x960-M.pth`.
  - Sources: the Google Drive or Hugging Face links in the SEA-RAFT README.
  - Destination: `sea-raft/models/`.
- **RAFT file names** end in the first 8 hex digits of their SHA-256; `load_raft` checks them.
- **Check after staging:**
  - `uv run --project codes pytest codes -q -k "raft or searaft"`: the staged tests run instead of skipping.
  - `grep -nE "^\s+(from|import) |\.cuda\(\)" core/*.py core/utils/*.py` in the clone. The adapter imports the clone in isolation, so imports inside functions or hard-coded `.cuda()` calls would need handling.
- **Licences:** DICTr Apache-2.0; torchvision and SEA-RAFT BSD-3. The torchvision README notes that pretrained weights may carry terms of their training datasets.

## Verification so far (2026-12-16, code as in commits `0b05ff7`..`1ee49dc`)

- `uv run --project codes pytest codes -q`: 91 passed, 2 skipped (RAFT and SEA-RAFT real-weight tests, not staged), 47 s on a login node. SEA-RAFT loading is tested on a fake clone with an empty `TORCH_HOME` (no download attempted).

- **CPU smoke run** (login node), DICTr v2s only, on a 768 px crop of the TIFF pair (rows 600–1367, columns 800–1567):

  ```
  uv run --project codes python codes/scripts/run_ensemble.py --dataset example \
    --ref "Referenz oben.tif" --tar "Test 1634N oben.tif" --members dictr-v2s \
    --device cpu --crop 600 800 768 768 --out .cache/fields/smoke-tif.npz
  ```

  - Integer shift (+14, −12), peak 0.263, scale 1.90, 4 tiles, 15.9 s.
  - Median u = 13.97 px, v = −12.13 px.
  - NaN exactly in the first 12 rows and the last 14 columns.
  - File 3.6 MB; it reloads with `FieldSet.load`.
- **Refactor check:** `predict_field` with v2s on a fixed TIFF crop is identical before and after moving the tiling code to `tiling.py` (max abs difference 0.0).
- **Full images on an H100, DICTr members only:** see the 2026-12-16 log.
- **RAFT and SEA-RAFT staged (2026-12-16):**
  - `models/raft/`: three torchvision files.
  - `models/sea-raft/`: clone `9137517b` with its M and S checkpoints.
  - pytest: 93 passed, 0 skipped. The staged tests confirm sign and axes, and the SEA-RAFT std floor.
- **Memory on the CPU (2026-12-17):** batches made for the GPU (16 tiles for DICTr, 4 for RAFT) needed more than 31 GB on the full TIFF pair, and the system stopped the process.
  On the CPU the ensemble now runs one tile at a time (`ensemble.CPU_BATCH_SIZE`), about 1.5 GB at the start of the same run. The GPU batches are unchanged.
- **Not yet run:**
  - the full ensemble with `raft-large` and `searaft-spring-m` on full images (done on a 768 px crop of the TIFF pair on 2026-12-17, CPU);
  - the grep of the SEA-RAFT clone for imports inside functions and `.cuda()`.
