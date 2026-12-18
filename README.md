# LUCA

**Learning-based Uncertainty-guided Image Correlation Agents**

LUCA measures displacement and strain fields between a reference and a deformed microscope image with pretrained deep-learning models instead of classical digital image correlation (DIC), and reports at every step how far the result can be trusted.
It is the submission for challenge 1.23 "AI-Based Displacement and Strain Measurement as a Fast Alternative to Digital Image Correlation" at the [Machine Learning for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/) ([task description](knowledge/sources/challenge_1_23.md)).

The Python library is called `rficlib` (from the working title "Robust and Fast Image Correlation").

## What it does

```text
reference + deformed image
 │
 ├─ raw-image UQ agent ............ quality and observability of the raw images        raw_uq/
 ▼
artefact check ...................... removes periodic sensor seams, only when needed
preprocessing agent ................. picks filters per estimator on synthetic ground truth   preprocessing/
 ├─ preprocessing UQ agent ........ what the filters changed, how stable the choice is  preprocessing/uq/
 ▼
zero-shot model ensemble ............ DICTr (v1, v2 supervised), RAFT (2), SEA-RAFT (2)    fields.npz
 ├─ AI-prediction UQ agent ........ forward/backward round trip, confidence, review flag ai_uq/
 ├─ field UQ agent ................ spread of models and image-noise draws → std of u, v, strain  field_uq/
 ▼
final field ......................... model with the best round trip, its strain and uncertainty  final/
```

- **No training.** Only two real image pairs exist, so LUCA uses released checkpoints zero-shot ([ADR 0004](knowledge/decisions/0004-zero-shot-model-ensemble.md)).
- **Preprocessing agent** (`rficlib.prep`): it analyses image quality, builds synthetic pairs with known displacements from the real images, and searches 19 operators with Optuna. A pipeline is accepted only if it beats no preprocessing on held-out cases ([note](knowledge/notes/preprocessing-agent.md), [ADR 0005](knowledge/decisions/0005-preprocessing-selected-on-synthetic-ground-truth.md)). Periodic 128 px seams in the TIFF images are detected and corrected first ([note](knowledge/notes/tiff-artefacts.md), [ADR 0006](knowledge/decisions/0006-artefact-removal-only-when-needed.md)).
- **Uncertainty agents**: four stages that only report and never change the result. They are not to be added up. Start with the [overview](knowledge/notes/uncertainty-overview.md); background in [ADR 0007](knowledge/decisions/0007-uncertainty-in-three-separate-stages.md) and [ADR 0008](knowledge/decisions/0008-field-uncertainty-by-repeating-the-workflow.md).
- **Final field**: the outputs are not averaged. The field of the model whose forward and backward predictions agree best is the result ([ADR 0009](knowledge/decisions/0009-final-field-from-the-most-consistent-model.md)). Consistency is not accuracy: on the TIFF pair this rule disagrees with the check against known displacements (`check_field_uq.py`).

## Repository layout

| Path | Content |
|---|---|
| `codes/` | uv project: library `src/rficlib/`, `scripts/`, `tests/`, `notebooks/`, `configs/`, `selection/` (pre-selection of the models) |
| `datasets/example/` | the two example image pairs (SEM TIFF, BMP) with data card and checksums, CC BY 4.0 |
| `datasets/models/` | third-party models, filled by `codes/scripts/fetch_models.py` (not tracked) |
| `knowledge/` | design notes and decisions (ADRs) of the preprocessing and uncertainty agents |
| `results/` | interactive pages of the final run on both pairs |
| `output/` | your runs (created on first use, not tracked) |

## Installation

Requirements: Linux or WSL2, [uv](https://docs.astral.sh/uv/getting-started/installation/), git, about 6 GB of disk for the environment (PyPI's default Linux PyTorch wheel includes CUDA). An NVIDIA GPU is optional; everything runs on the CPU, with crops.

```bash
git clone https://github.com/tak-wong/luca.git && cd luca
bash codes/bootstrap.sh            # Python and codes/.venv from uv.lock, data checksums, models, tests
```

What the bootstrap script does, step by step:

```bash
source codes/env.sh                                   # keeps uv, Python and caches inside the repository
uv python install                                     # Python version from codes/.python-version
uv sync --project codes                               # exact environment from codes/uv.lock
uv run --project codes python codes/scripts/fetch_models.py   # DICTr, RAFT, SEA-RAFT into datasets/models/ (~0.7 GB)
uv run --project codes pytest codes -q
```

The environment is defined by `codes/pyproject.toml` and locked in `codes/uv.lock`; never `pip install` into it.
Data and models are looked up under `$RFIC_DATA_ROOT`, which defaults to `datasets/` in this repository. Set it in `codes/env.local.sh` (copy `codes/env.local.sh.example`) to use other data.

## Running

All commands are run from the repository root.

### Full workflow on one image pair

```bash
uv run --project codes python codes/scripts/run_rfic.py \
    "datasets/example/Referenz oben.tif" "datasets/example/Test 1634N oben.tif"
# CPU: a window and fewer models keep it short
uv run --project codes python codes/scripts/run_rfic.py \
    "datasets/example/Referenz oben.tif" "datasets/example/Test 1634N oben.tif" \
    --crop 600 800 512 512 --members raft-large,searaft-spring-s --device cpu
```

The results go to `output/runs/<time>-<name>/`. Options and output files are listed in [codes/README.md](codes/README.md).
`bash codes/scripts/run_overall_uq.sh` reproduces the final run: both pairs, all stages, noise draws, and the check against known displacements. It needs a GPU.

### Preprocessing agent alone (no models needed)

```bash
uv run --project codes python codes/scripts/prep_agent.py --dataset example \
    --ref "Referenz oben.tif" --cur "Test 1634N oben.tif" --data-bar auto
# faster search: --config codes/configs/prep_quick.yaml
```

The run is written to `.cache/prep_runs/<run>/`, with a report, the selected pipeline, processed images and `uq/`.

### Uncertainty agents alone

| Agent | Command | Needs |
|---|---|---|
| raw images | `scripts/raw_uq.py <reference> <deformed>` | images only |
| preprocessing | `scripts/prep_uq.py --run <prep_agent run>` | a preprocessing run |
| AI predictions | `scripts/ai_uq.py --run <prep_agent run> --members <models>`, or `--forward f.npy --backward b.npy` for fields predicted elsewhere | models, or saved fields |
| displacement and strain | `scripts/field_uq.py --run <run_rfic run>` or `--fields <fields.npz>`; `--draws N` adds image noise | saved fields; `--draws` needs models |
| final field | `scripts/select_field.py --run <run_rfic run> [--select <model>]` | a `run_rfic.py` run |

Prefix each with `uv run --project codes python codes/`.

### Interactive page of a run

```bash
uv run --project codes python codes/scripts/view_run.py output/runs/<run> --pixel-size-nm 37.22 --zone-name crack
```

This writes one HTML file that opens offline in any browser. The pages of the final run are in [results/](results/README.md).

## Results

[results/](results/README.md) holds the interactive pages of the final run (2026-12-18, 6 models, GPU) on both example pairs.
The complete run with all fields, uncertainty maps and reports (4.7 GB) is published separately: [link to Google Drive](https://drive.google.com/file/d/1mP5h0DS56i33cbvtpSQA4zFNK3Mk3XdA/view?usp=sharing).

## Model pre-selection

`scripts/select_members.py` chose the models before the final run. For each example pair it takes a 768 px crop of the real reference image and deforms it with a known field: a shift of (14, −12) px, a 5 mrad rotation, strains of 0.3 % and −0.1 %, and a 0.5 px sine. It then adds noise up to the level measured in the real deformed image. Every one of the 17 candidate checkpoints runs through the production pipeline. The two best of each family were kept, scored by the RMS error-vector length averaged over both pairs:

| Model | dictr-v2s | dictr-v1 | searaft-spring-s | searaft-spring-m | raft-large | raft-large-ct |
|---|---|---|---|---|---|---|
| score (px) | 0.044 | 0.075 | 0.064 | 0.091 | 0.117 | 0.206 |

All scores, settings and the software environment are in `codes/selection/latest.json`. The chosen list, `codes/selection/latest.members.txt`, is what `run_overall_uq.sh` uses.

## Documentation

- [knowledge/INDEX.md](knowledge/INDEX.md): all notes and decisions.
- [Preprocessing agent](knowledge/notes/preprocessing-agent.md) and [uncertainty overview](knowledge/notes/uncertainty-overview.md): the two agent families.
- [codes/README.md](codes/README.md): every option and output file.

## How LUCA was developed

LUCA was built by the team with AI coding assistants, under human direction and review.
"Agent" means two different things here:

- **Agents in the workflow** are the preprocessing agent and the four uncertainty agents described above. They are ordinary Python code in `rficlib`, run without any language model, and their results are reproducible with the commands in this README.
- **AI coding assistants** wrote and changed much of that code, from specifications, packages and decisions supplied by team members:
  - Claude Code (Claude Opus 5.5) built the preprocessing agent from a written specification, the zero-shot model ensemble, the final-field step and the run viewer.
  - Claude Code integrated four stand-alone uncertainty packages supplied by the team as the raw-image, preprocessing, AI-prediction and field uncertainty stages, and checked them against the originals.
  - OpenAI Codex wrote the stand-alone audit behind the preprocessing uncertainty stage.
  - The first design discussion was held with Claude (claude.ai).

Team members chose the methods and accepted or rejected every change. They staged the models, ran the GPU jobs, and checked the results reported here.
Design decisions and measured results are in [knowledge/](knowledge/INDEX.md); notes written with an assistant list it in their `authors` field.
The full development logs (conversations and the configuration of the assistants) stay in the team's internal repository and are available on request.

## Licence and citation

- Code and documentation: [MIT](LICENSE).
- Example images: CC BY 4.0, see [datasets/example/LICENSE](datasets/example/LICENSE).
- Third-party models (DICTr, RAFT, SEA-RAFT) are downloaded from their authors and keep their own licences: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- Please cite this repository with [CITATION.cff](CITATION.cff) and the papers of the models you use.
