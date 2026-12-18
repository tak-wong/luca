"""Helpers for third-party model code staged under the data root (ADR 0003).

Third-party clones (DICTr, SEA-RAFT) are imported from their own folders. Their top-level module
names are generic (``utils``, ``layer``, ``networks``) and would collide if two clones sat on
``sys.path`` at the same time, so :func:`isolated_imports` makes a clone importable only while a
model is built. :func:`git_commit` and :func:`sha256_file` record which version was used.
"""

import hashlib
import importlib
import sys
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path


def git_commit(repo: Path) -> str | None:
    """Return the commit checked out in a git clone, read from ``.git`` without running git.

    Parameters
    ----------
    repo : Path
        Root of the clone.

    Returns
    -------
    str or None
        Commit hash, or ``None`` if it cannot be determined.
    """
    git = repo / ".git"
    try:
        head = (git / "HEAD").read_text().strip()
    except OSError:
        return None
    if not head.startswith("ref:"):
        return head  # detached HEAD
    ref = head.removeprefix("ref:").strip()
    try:
        return (git / ref).read_text().strip()
    except OSError:
        pass
    try:
        for line in (git / "packed-refs").read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1] == ref:
                return parts[0]
    except OSError:
        pass
    return None


@lru_cache(maxsize=64)
def _sha256_cached(path: str, size: int, mtime_ns: int, chunk_bytes: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of a file (cached while size and mtime are unchanged)."""
    stat = Path(path).stat()
    return _sha256_cached(str(Path(path).resolve()), stat.st_size, stat.st_mtime_ns, chunk_bytes)


def top_level_names(root: Path) -> frozenset[str]:
    """Return the module names a folder provides on ``sys.path``.

    These are the stems of ``*.py`` files and the names of subfolders that contain Python files
    (packages, including namespace packages without ``__init__.py``).
    """
    names = {p.stem for p in root.glob("*.py")}
    names |= {p.name for p in root.iterdir() if p.is_dir() and any(p.rglob("*.py"))}
    return frozenset(names)


@contextmanager
def isolated_imports(root: Path, names: Iterable[str]) -> Iterator[None]:
    """Make the modules ``names`` importable from ``root`` only inside the ``with`` block.

    On entry, already imported modules with these top-level names are set aside and ``root`` is
    put first on ``sys.path``. On exit, the modules imported from ``root`` are removed from
    ``sys.modules`` and the previous state of ``sys.modules`` and ``sys.path`` is restored.
    Objects created inside the block keep working, because their functions hold references to
    their module globals; imports that the third-party code runs later, at call time, would not
    find the modules any more.

    Parameters
    ----------
    root : Path
        Folder that holds the modules.
    names : iterable of str
        Top-level module names provided by ``root`` (see :func:`top_level_names`).
    """
    names = frozenset(names)

    def owned(module: str) -> bool:
        return module.partition(".")[0] in names

    saved_modules = {m: sys.modules.pop(m) for m in [m for m in sys.modules if owned(m)]}
    saved_path = list(sys.path)
    sys.path.insert(0, str(root))
    importlib.invalidate_caches()
    try:
        yield
    finally:
        for m in [m for m in sys.modules if owned(m)]:
            del sys.modules[m]
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path
        importlib.invalidate_caches()
