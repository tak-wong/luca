"""Tests for helpers around third-party model clones."""

import hashlib
import importlib
import sys
from pathlib import Path

from rficlib import thirdparty


def test_git_commit(tmp_path: Path) -> None:
    git = tmp_path / ".git"
    (git / "refs" / "heads").mkdir(parents=True)
    (git / "HEAD").write_text("ref: refs/heads/main\n")
    assert thirdparty.git_commit(tmp_path) is None
    (git / "packed-refs").write_text("# pack-refs\nabc123 refs/heads/main\n")
    assert thirdparty.git_commit(tmp_path) == "abc123"
    (git / "refs" / "heads" / "main").write_text("def456\n")
    assert thirdparty.git_commit(tmp_path) == "def456"
    assert thirdparty.git_commit(tmp_path / "nothing") is None


def test_sha256_file(tmp_path: Path) -> None:
    path = tmp_path / "w.bin"
    path.write_bytes(b"x" * 3000)
    assert thirdparty.sha256_file(path, chunk_bytes=1024) == hashlib.sha256(b"x" * 3000).hexdigest()


def _fake_clone(root: Path, value: str) -> Path:
    """A clone with flat imports and a namespace package ``utils`` (no ``__init__.py``)."""
    (root / "utils").mkdir(parents=True)
    (root / "utils" / "utils.py").write_text(f"VALUE = {value!r}\n")
    (root / "flatmod.py").write_text(
        "from utils.utils import VALUE\n\ndef get():\n    return VALUE\n"
    )
    return root


def test_top_level_names(tmp_path: Path) -> None:
    root = _fake_clone(tmp_path / "a", "a")
    (root / "data").mkdir()  # no Python files: not a module
    assert thirdparty.top_level_names(root) == {"utils", "flatmod"}


def test_isolated_imports_keep_clones_apart(tmp_path: Path) -> None:
    roots = [_fake_clone(tmp_path / name, name) for name in ("a", "b")]
    path_before = list(sys.path)
    getters = []
    for root in roots:
        with thirdparty.isolated_imports(root, thirdparty.top_level_names(root)):
            getters.append(importlib.import_module("flatmod").get)
    assert [get() for get in getters] == ["a", "b"]
    assert sys.path == path_before
    assert not any(m.partition(".")[0] in {"flatmod", "utils"} for m in sys.modules)


def test_isolated_imports_restore_existing_module(tmp_path: Path) -> None:
    root = _fake_clone(tmp_path / "a", "a")
    sentinel = type(sys)("utils")
    sys.modules["utils"] = sentinel
    try:
        with thirdparty.isolated_imports(root, {"utils", "flatmod"}):
            assert importlib.import_module("flatmod").get() == "a"
        assert sys.modules["utils"] is sentinel
    finally:
        del sys.modules["utils"]
