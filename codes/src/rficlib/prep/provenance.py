"""Provenance helpers: software versions, timing and peak memory (traceability, Module J).

Every report written by :mod:`rficlib.prep` embeds :func:`software_versions` so that a result can
be traced to the exact code and library versions that produced it.
"""

from __future__ import annotations

import datetime as _dt
import importlib
import os
import platform
import sys
import time
import tracemalloc
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_PACKAGES = (
    "numpy",
    "scipy",
    "skimage",
    "tifffile",
    "pywt",
    "optuna",
    "torch",
    "matplotlib",
    "PIL",
    "yaml",
)

GENERATOR_VERSION = "prep-0.3.0"
"""Version tag of the preprocessing framework, stored in every report and synthetic case."""


def _git_commit(repo: Path) -> str | None:
    """Commit checked out in ``repo``, read from ``.git`` without running git."""
    from rficlib.dictr import git_commit  # reuse the existing reader

    return git_commit(repo)


def software_versions() -> dict[str, Any]:
    """Return Python, platform, package versions and the repository commit.

    Returns
    -------
    dict
        Keys ``python``, ``platform``, ``packages`` (name -> version or ``None`` if not
        installed), ``rficlib``, ``git_commit`` and ``cpu_count``.
    """
    import rficlib
    from rficlib.paths import REPO_ROOT

    packages: dict[str, str | None] = {}
    for name in _PACKAGES:
        try:
            module = importlib.import_module(name)
        except Exception:  # noqa: BLE001 - any import failure means "not available"
            packages[name] = None
            continue
        packages[name] = str(getattr(module, "__version__", "unknown"))
    return {
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
        "rficlib": rficlib.__version__,
        "prep_version": GENERATOR_VERSION,
        "git_commit": _git_commit(REPO_ROOT),
        "cpu_count": os.cpu_count(),
    }


def utc_timestamp() -> str:
    """Current UTC time in ISO 8601 format with seconds precision."""
    return _dt.datetime.now(_dt.UTC).replace(microsecond=0).isoformat()


@dataclass
class Timings:
    """Accumulates named wall-clock durations in seconds.

    Examples
    --------
    >>> t = Timings()
    >>> with t.measure("load"):
    ...     pass
    >>> "load" in t.seconds
    True
    """

    seconds: dict[str, float] = field(default_factory=dict)

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        """Time the enclosed block and add the duration to ``seconds[name]``."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - t0

    def to_dict(self) -> dict[str, float]:
        """Copy of the accumulated durations."""
        return dict(self.seconds)


def measure_peak_memory(fn: Callable[[], Any]) -> tuple[Any, float]:
    """Run ``fn`` and return its result and the peak traced Python heap allocation in MB.

    Uses :mod:`tracemalloc`, which also sees NumPy array allocations. Allocations made by
    native libraries outside the Python allocator (for example some PyTorch or FFT buffers)
    are not counted, so the value is a lower bound of the true peak memory.

    Parameters
    ----------
    fn : callable
        Function without arguments.

    Returns
    -------
    tuple
        ``(result, peak_mb)``.
    """
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    try:
        result = fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    return result, peak / 1e6
