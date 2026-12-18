"""Locations of RFIC datasets.

Datasets live in one subfolder per dataset under a data root, ``<data root>/<dataset-id>/``.
The data root comes from the ``RFIC_DATA_ROOT`` environment variable, which ``codes/env.sh`` sets
(shared RFIC folder on Maxwell, a personal folder from ``codes/env.local.sh``, ``~/RFIC_data``, or
``datasets/``).
When the variable is not set (for example in a Jupyter kernel started without ``env.sh``),
the same fallback as in ``env.sh`` applies: the shared RFIC folder if readable, else
``~/RFIC_data`` if present, else ``datasets/``.
Data cards always stay in the repository under ``datasets/<dataset-id>/README.md``.
"""

import os
from pathlib import Path

DATA_ROOT_ENV = "RFIC_DATA_ROOT"

REPO_ROOT = Path(__file__).resolve().parents[3]
"""Repository root (this file is ``codes/src/rficlib/paths.py``; editable install assumed)."""

REPO_DATASETS = REPO_ROOT / "datasets"
"""Folder with the data cards; also the last-resort data root."""

SHARED_DATA_ROOT = Path("/data/hereon/wp/group/livr/subprojects/RFIC")
"""Shared RFIC folder on Maxwell (keep in sync with ``RFIC_SHARED_DATA_ROOT`` in ``env.sh``)."""

LOCAL_DATA_ROOT = Path.home() / "RFIC_data"
"""Data root on a laptop or workstation (keep in sync with ``env.sh``)."""


def data_root() -> Path:
    """Return the folder that holds one subfolder per dataset.

    Returns
    -------
    Path
        ``$RFIC_DATA_ROOT`` if set and non-empty (``~`` expanded), otherwise
        ``SHARED_DATA_ROOT`` if it is a readable directory, otherwise ``LOCAL_DATA_ROOT`` if it
        exists, otherwise ``datasets/`` inside the repository (same order as ``codes/env.sh``).

    Raises
    ------
    NotADirectoryError
        If the resolved data root does not exist or is not a directory.
    """
    value = os.environ.get(DATA_ROOT_ENV, "").strip()
    if value:
        root = Path(value).expanduser()
    elif SHARED_DATA_ROOT.is_dir() and os.access(SHARED_DATA_ROOT, os.R_OK | os.X_OK):
        root = SHARED_DATA_ROOT
    elif LOCAL_DATA_ROOT.is_dir():
        root = LOCAL_DATA_ROOT
    else:
        root = REPO_DATASETS
    if not root.is_dir():
        raise NotADirectoryError(
            f"RFIC data root {root} is not a directory; set {DATA_ROOT_ENV} "
            "(see codes/env.local.sh.example)."
        )
    return root


def dataset_dir(dataset_id: str) -> Path:
    """Return the folder with the data files of one dataset.

    Parameters
    ----------
    dataset_id : str
        Dataset ID, the name of its subfolder (for example ``"example"``).

    Returns
    -------
    Path
        ``data_root() / dataset_id``.

    Raises
    ------
    ValueError
        If ``dataset_id`` is empty or not a single path component.
    FileNotFoundError
        If the dataset folder does not exist under the data root.
    """
    if not dataset_id or Path(dataset_id).name != dataset_id or dataset_id in {".", ".."}:
        raise ValueError(f"dataset_id must be a single folder name, got {dataset_id!r}.")
    path = data_root() / dataset_id
    if not path.is_dir():
        raise FileNotFoundError(
            f"Dataset {dataset_id!r} not found at {path}. Stage it there or point "
            f"{DATA_ROOT_ENV} to the folder that contains it."
        )
    return path


MODELS_SUBDIR = "models"
"""Subfolder of the data root that holds third-party model code and weights (ADR 0003)."""


def model_dir(model_id: str) -> Path:
    """Return the folder with the code and weights of one pretrained model.

    Parameters
    ----------
    model_id : str
        Model ID, the name of its subfolder under ``<data root>/models/`` (for example
        ``"dictr"``).

    Returns
    -------
    Path
        ``data_root() / "models" / model_id``.

    Raises
    ------
    ValueError
        If ``model_id`` is empty or not a single path component.
    FileNotFoundError
        If the model folder does not exist under the data root.
    """
    if not model_id or Path(model_id).name != model_id or model_id in {".", ".."}:
        raise ValueError(f"model_id must be a single folder name, got {model_id!r}.")
    path = data_root() / MODELS_SUBDIR / model_id
    if not path.is_dir():
        raise FileNotFoundError(
            f"Model {model_id!r} not found at {path}. A human stages it there "
            "(see knowledge/decisions/0003-model-weights-under-data-root.md)."
        )
    return path


def dataset_card(dataset_id: str) -> Path:
    """Return the path of a dataset's data card in the repository.

    Parameters
    ----------
    dataset_id : str
        Dataset ID.

    Returns
    -------
    Path
        ``datasets/<dataset_id>/README.md`` in the repository (may not exist yet).
    """
    return REPO_DATASETS / dataset_id / "README.md"
