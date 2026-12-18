"""Smoke tests: the package imports and code runs inside the project's own uv environment."""

import sys
from pathlib import Path

import numpy as np

import rficlib


def test_package_imports() -> None:
    assert rficlib.__version__


def test_running_inside_project_venv() -> None:
    # The interpreter must be codes/.venv (a directory or a per-user symlink), not a system Python.
    venv = Path(__file__).resolve().parents[1] / ".venv"
    assert Path(sys.prefix).resolve() == venv.resolve()


def test_seeded_rng_is_reproducible() -> None:
    a = np.random.default_rng(seed=0).normal(size=5)
    b = np.random.default_rng(seed=0).normal(size=5)
    np.testing.assert_array_equal(a, b)
