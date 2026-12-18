"""Tests for the torchvision RAFT wrapper; real weights are only used if staged."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from rficlib import raft
from rficlib.paths import DATA_ROOT_ENV, model_dir
from rficlib.synthetic import fourier_shift, gaussian_dots


def test_raft_input() -> None:
    tiles = torch.stack([torch.zeros(1, 8, 8), torch.full((1, 8, 8), 255.0)])
    x = raft.raft_input(tiles)
    assert x.shape == (2, 3, 8, 8)
    torch.testing.assert_close(x[0], torch.full((3, 8, 8), -1.0))
    torch.testing.assert_close(x[1], torch.full((3, 8, 8), 1.0))


def test_untrained_raft_small_shapes() -> None:
    from torchvision.models.optical_flow import raft_small

    torch.manual_seed(0)
    config = replace(raft.RAFT_CONFIGS["small"], num_flow_updates=2)  # shapes only: keep it fast
    pred = raft.RAFTPredictor(raft_small(weights=None).eval(), config, torch.device("cpu"))
    tiles = np.random.default_rng(0).uniform(0, 255, (1, 1, 128, 128)).astype(np.float32)
    flow = pred(tiles, tiles)
    assert flow.shape == (1, 2, 128, 128) and np.isfinite(flow).all()


def test_missing_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DATA_ROOT_ENV, str(tmp_path))
    with pytest.raises(FileNotFoundError):
        raft.load_raft("large")  # no models/raft folder
    (tmp_path / "models" / "raft").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="raft_large_C_T_SKHT_V2"):
        raft.load_raft("large")


def test_checksum_and_strict_load(tmp_path: Path) -> None:
    from torchvision.models.optical_flow import raft_small

    torch.manual_seed(0)
    path = tmp_path / raft.RAFT_CONFIGS["small"].weights_file
    torch.save(raft_small(weights=None).state_dict(), path)
    with pytest.raises(RuntimeError, match="SHA-256"):
        raft.load_raft("small", root=tmp_path, device="cpu")
    pred = raft.load_raft("small", root=tmp_path, device="cpu", verify_hash=False)
    assert pred.provenance["checkpoint"] == str(path)
    assert pred.provenance["code_commit"].startswith("torchvision ")
    assert pred.num_parameters > 0


def _staged() -> bool:
    try:
        return (model_dir("raft") / raft.RAFT_CONFIGS["large"].weights_file).is_file()
    except (FileNotFoundError, NotADirectoryError):
        return False


@pytest.mark.skipif(not _staged(), reason="RAFT weights not staged")
def test_raft_large_shift_convention() -> None:
    # Checks sign and axes of the flow, not accuracy (RAFT is not trained on speckle).
    pred = raft.load_raft("large", device="cpu")
    ref = 40 + 0.7 * gaussian_dots((256, 256), 2.5, density=0.3, seed=0)
    tar = fourier_shift(ref, 2.0, -1.0)
    flow = pred(ref[None, None], tar[None, None])[0]
    inner = (slice(32, -32), slice(32, -32))
    assert abs(np.median(flow[0][inner]) - 2.0) < 0.25
    assert abs(np.median(flow[1][inner]) + 1.0) < 0.25
