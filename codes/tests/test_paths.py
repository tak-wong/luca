"""Tests for dataset location lookup."""

from pathlib import Path

import pytest

from rficlib import paths


def test_data_root_from_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(paths.DATA_ROOT_ENV, str(tmp_path))
    assert paths.data_root() == tmp_path


def test_data_root_falls_back_to_shared_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(paths.DATA_ROOT_ENV, raising=False)
    monkeypatch.setattr(paths, "SHARED_DATA_ROOT", tmp_path)
    assert paths.data_root() == tmp_path


def test_data_root_falls_back_to_local_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(paths.DATA_ROOT_ENV, raising=False)
    monkeypatch.setattr(paths, "SHARED_DATA_ROOT", tmp_path / "missing")
    monkeypatch.setattr(paths, "LOCAL_DATA_ROOT", tmp_path)
    assert paths.data_root() == tmp_path


def test_data_root_falls_back_to_repo_datasets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(paths.DATA_ROOT_ENV, raising=False)
    monkeypatch.setattr(paths, "SHARED_DATA_ROOT", tmp_path / "missing")
    monkeypatch.setattr(paths, "LOCAL_DATA_ROOT", tmp_path / "missing-local")
    assert paths.data_root() == paths.REPO_DATASETS
    assert (paths.REPO_DATASETS / "_template" / "README.md").is_file()


def test_data_root_missing_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(paths.DATA_ROOT_ENV, str(tmp_path / "missing"))
    with pytest.raises(NotADirectoryError):
        paths.data_root()


def test_dataset_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "demo").mkdir()
    monkeypatch.setenv(paths.DATA_ROOT_ENV, str(tmp_path))
    assert paths.dataset_dir("demo") == tmp_path / "demo"
    with pytest.raises(FileNotFoundError):
        paths.dataset_dir("absent")


@pytest.mark.parametrize("bad", ["", ".", "..", "a/b", "../demo"])
def test_dataset_dir_rejects_paths(bad: str) -> None:
    with pytest.raises(ValueError):
        paths.dataset_dir(bad)


def test_dataset_card_is_in_repo() -> None:
    assert paths.dataset_card("example") == paths.REPO_DATASETS / "example" / "README.md"


def test_model_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / paths.MODELS_SUBDIR / "demo").mkdir(parents=True)
    monkeypatch.setenv(paths.DATA_ROOT_ENV, str(tmp_path))
    assert paths.model_dir("demo") == tmp_path / "models" / "demo"
    with pytest.raises(FileNotFoundError):
        paths.model_dir("absent")


@pytest.mark.parametrize("bad", ["", ".", "..", "a/b", "../demo"])
def test_model_dir_rejects_paths(bad: str) -> None:
    with pytest.raises(ValueError):
        paths.model_dir(bad)
