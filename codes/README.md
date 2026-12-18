# codes/: LUCA source code

Self-contained uv project (`pyproject.toml`, locked in `uv.lock`). The interpreter, the virtual environment `codes/.venv` and all caches stay inside the repository (see `env.sh`); `bootstrap.sh` sets everything up.
A PyTorch environment takes several GB; `codes/.venv` may be a symbolic link to a larger disk.

- `src/rficlib/`: the library (the name comes from the working title "Robust and Fast Image Correlation").
- `scripts/`: entry points (full workflow, single agents, model selection, viewer, `fetch_models.py`).
- `notebooks/`: exploratory Jupyter notebooks, numbered `NNN_topic.ipynb`, without outputs. They expect the example data; those that run DICTr, RAFT or SEA-RAFT also need the fetched models.
- `tests/`: pytest; fast, synthetic or tiny data only. Tests that need a model skip when it is not fetched.
- `configs/`: settings of the preprocessing agent. `selection/`: result of the model pre-selection.

Common commands (from the repository root):

```bash
source codes/env.sh                                  # human shells only
uv sync --project codes                              # create/update .venv from uv.lock
uv add --project codes scikit-image                  # add a dependency
uv run --project codes pytest codes -q               # tests
uv run --project codes ruff check codes              # lint
uv run --project codes python codes/scripts/x.py     # run a script
```

## Preprocessing agent (`rficlib.prep`)

Every run starts with the raw images: `raw_uq/` reports their quality (contrast, noise, gray limits) and observability (where the texture is strong enough to see a displacement).
It only reads the images and does not influence the result. Switch it off with `--no-raw-uq` or `raw_uq: {enabled: false}`; `scripts/raw_uq.py <reference> <deformed>` runs it alone.
Details: `knowledge/notes/raw-image-uq.md`.

Every pair is then checked for artefacts (periodic seams), which are removed only if needed; see `knowledge/notes/tiff-artefacts.md`.

DIC-aware, estimator-specific preprocessing that is selected and validated on synthetic ground truth; design, usage and results in `knowledge/notes/preprocessing-agent.md`.

- `src/rficlib/prep/`: loading, quality characterisation, operator library, pipelines, displacement estimators, synthetic ground truth, evaluation, optimisation, agent, reports, benchmark; high-level API `prep.load_pair`, `analyze`, `optimize`, `apply`, `evaluate`, `export`.
- `configs/prep_*.yaml`: agent configurations (default, quick, TV-L1, DICTr).
- `selection/latest.{json,members.txt}`: result of the last `scripts/select_members.py` run (scores, settings, chosen models); tracked in git, a new run replaces it.
- `scripts/prep_agent.py`: the agent on a pair or a sequence; results go to `.cache/prep_runs/`, never next to the data.
- `scripts/prep_benchmark.py`, `scripts/slurm/prep_benchmark.sbatch`: synthetic benchmark (beneficial versus harmful preprocessing).
- `notebooks/101`-`105`: quality and operators, synthetic validation, the agent on the example pair, estimators/overrides/sequences, uncertainty.

Every run also writes `uq/`: how much the filters changed the images and how stable the held-out error ratios are, with bootstrap intervals.
This takes about 1 s, does not influence the result, and is not an uncertainty of the displacements.
Switch it off with `--no-uq` or `uq: {enabled: false}`; `scripts/prep_uq.py --run <folder>` adds it to older runs.
Details: `knowledge/notes/preprocessing-uq.md`.

```bash
uv run --project codes python codes/scripts/prep_agent.py --dataset example \
    --ref "Referenz oben.tif" --cur "Test 1634N oben.tif" --data-bar auto
```

## Uncertainty: four stages

| Stage | Question | Module | Output in a `run_rfic.py` run | Alone |
|---|---|---|---|---|
| 1 raw images | How reliable are the raw images? | `rficlib.prep.raw_uq` | `raw_uq/` | `scripts/raw_uq.py` |
| 2 preprocessing | What did the filters change, and how stable is the decision? | `rficlib.prep.uq` | `preprocessing/uq/` | `scripts/prep_uq.py` |
| 3 AI predictions | How reliable are the predictions? | `rficlib.ai_uq` | `ai_uq/` | `scripts/ai_uq.py` |
| 4 displacement and strain | How does uncertainty propagate into the measurements? | `rficlib.field_uq` | `field_uq/`, with `--draws` also `field_uq_joint/` | `scripts/field_uq.py` |

All are on by default, only report, and never change the result.
Stages 1 to 3 are not error bars of the displacement. Stage 4 gives a standard deviation of displacement and strain from the spread of the models; `--draws N` adds the image noise by repeating preprocessing and models N times.
How to read them, and what is missing: `knowledge/notes/uncertainty-overview.md`.
`rficlib.uncertainty` is not one of them: it is the placeholder for combining the models into one field.

## One command: image pair to displacement fields

`scripts/run_rfic.py` (library: `rficlib.workflow.run_pair`) runs the preprocessing agent and the DIC ensemble on one pair:

```bash
uv run --project codes python codes/scripts/run_rfic.py "path/to/reference.tif" "path/to/deformed.tif"
```

| Option | Default | Meaning |
|---|---|---|
| `--prep` | `agent` | `agent`: artefact check, then filter selection; `artefacts`: artefact check only; `none`: raw images |
| `--config`, `--estimator` | `configs/prep_default.yaml`, `tvl1` | settings of the agent and the DIC method it selects the filters for |
| `--members` | the 6 default models | comma-separated, for example `dictr-v2s,raft-large` |
| `--crop ROW COL ROWS COLS` | full image | the ensemble runs on this window only; the preprocessing always uses the full image |
| `--no-raw-uq` | off | skip the assessment of the raw images |
| `--no-uq` | off | skip the uncertainty analysis of the preprocessing. It describes the agent's registered pair; the models get the same filters without registration, clipped to 0-255 |
| `--no-ai-uq` | off | skip the check of the predictions; halves the inference time |
| `--no-field-uq` | off | skip the uncertainty of displacement and strain from the spread of the models |
| `--draws N` | 0 | also propagate the image noise into displacement and strain; N times the inference, GPU recommended |
| `--tau-px` | 0.5 | round-trip error (px) that gives confidence 0.5; larger errors are flagged for review |
| `--device` | `auto` | least used GPU, otherwise CPU |
| `--out` | `output/runs/<time>-<name>/` (repository root) | new or empty folder, not inside the folder of the images |

| Output | Content |
|---|---|
| `fields.npz` | one field per model (`FieldSet`), in px of the preprocessing input |
| `fields.png` | overview of u and v for every model |
| `ref.tif`, `cur.tif` | images the models saw, 0-255 |
| `roi_mask.tif` | usable pixels, if the agent made a mask; not applied to the fields |
| `raw_uq/` | quality and observability of the raw images: report, figures, values per block |
| `preprocessing/` | report and settings of the agent (`--prep agent`), with its uncertainty analysis in `uq/` |
| `ai_uq/` | how reliable the predictions are: report, round-trip error, confidence, review flag, spread of the models; `backward.npz` holds the predictions with swapped images |
| `field_uq/` | displacement and strain with standard deviation and quantiles over the models: report, figures, maps (needs at least two models) |
| `field_uq_joint/` | with `--draws`: the same over image noise and models; `joint_samples.npy` holds all fields (8 bytes per pixel, draw and model) |
| `final/` | the result: displacement and strain of the model with the best round trip, its confidence, and the distance of all models (and noise draws) from it as uncertainty |
| `run.json` | inputs with checksums, options, filters, caveats, runtimes, chosen model |

Every model runs twice, with the images in both orders, and the two fields are compared (`rficlib.ai_uq`).
The confidence is a consistency score, not an accuracy; details and checks: `knowledge/notes/ai-prediction-uq.md`.
`scripts/ai_uq.py --run <prep_agent run> --members <models>` does this for a saved preprocessing run, and with `--forward f.npy --backward b.npy` for fields predicted elsewhere.

For a saved run, `scripts/field_uq.py --run <run> --draws 10` adds the joint propagation later, and `--fields <fields.npz>` uses existing fields without inference.
`bash codes/scripts/run_overall_uq.sh` runs everything on both example pairs on a GPU, including the test with known displacements (`scripts/check_field_uq.py`).
Details and limits: `knowledge/notes/field-uq.md`.

The outputs of the models are not combined: `final/` holds the field of the model whose forward and backward predictions agree best (`rficlib.uncertainty`).
Consistency is not accuracy; `--select <model>` takes another one, and `scripts/select_field.py --run <run> [--select <model>]` repeats the choice for a saved run without inference.
Details: `knowledge/notes/field-uq.md` (section "Final field").

### Interactive page of a run

`scripts/view_run.py` (library: `rficlib.viewer`) turns a finished run into one HTML file that opens in any current browser, without a server:

```bash
uv run --project codes python codes/scripts/view_run.py output/runs/<run> --pixel-size-nm 37.22 --zone-name crack
```

For a run with the final field (`final/`), the page shows that field, its strain and its uncertainty; older runs show the plain mean of the models. The final run of 2026-12-18:

```bash
uv run --project codes python codes/scripts/view_run.py output/runs/overall-20261218-000339/tif --pixel-size-nm 37.22 --zone-name crack --window 1030 2560
uv run --project codes python codes/scripts/view_run.py output/runs/overall-20261218-000339/bmp --zone-name crack --window 859 1536 --backdrop deformed
```

`--window` starts the page and the tour on the crack at the right. In the BMP pair the crack only opens under load, so `--backdrop deformed` draws the maps over the image under load, moved back by the common shift.

It shows the workflow in five steps, with the images, the maps over them, values at the pointer and an animation of the predicted motion. "Play tour" runs through everything in about 90 s, for a presentation or a video.
For images larger than 1024 px the page shows a window of 512 × 512 px, which you drag in the small picture of the whole image; `--window ROW COL` sets where it starts (default: the largest flagged area).
Step 2 compares the raw with the processed image, if the raw images are still at the place recorded in the run.
`--window-size PX` makes the window smaller (for example inside a crop); `--processed <folder of repair_seams.py>` shows those images on the page instead of the images of the run, without running the models again.

The run needs `ai_uq/`. The file contains the microscope images, so check the permissions before you pass it on. Details: `knowledge/notes/run-viewer.md`.
