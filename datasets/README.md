# datasets/: data used by LUCA

`datasets/` is the default **data root** (`$RFIC_DATA_ROOT`, set by `codes/env.sh`): one subfolder per dataset, plus `models/` for the third-party models.

| Folder | Content | Tracked in git |
|---|---|---|
| `example/` | two image pairs (SEM TIFF, BMP), data card `README.md`, `SHA256SUMS.sha256`, `LICENSE` (CC BY 4.0) | yes |
| `models/` | DICTr, RAFT, SEA-RAFT, filled by `codes/scripts/fetch_models.py` ([README](models/README.md)) | only README and checksums |

In code, use `rficlib.paths.dataset_dir("<dataset-id>")` and `rficlib.paths.model_dir("<model-id>")` instead of fixed paths.

## Your own data

- Put the files in `datasets/<dataset-id>/` and describe them in a data card (copy `_template/README.md`). Git tracks only metadata there (`*.md`, `*.yaml`, `*.json`, `*.sha256`); the images stay local.
- Or keep the data anywhere and set `RFIC_DATA_ROOT` in `codes/env.local.sh` (copy `codes/env.local.sh.example`). That folder then also needs `models/`; a symbolic link to `datasets/models` is enough.
- Image files can also be passed directly: `run_rfic.py <reference> <deformed>`.

Check the data of the example: `cd datasets/example && sha256sum -c SHA256SUMS.sha256`.
