"""Tests for the DICTr wrapper; the real network is only used if a clone is staged.

Tiled inference is tested in ``test_tiling.py``.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from rficlib import dictr
from rficlib.synthetic import fourier_shift, gaussian_dots


def test_dictr_repo_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(dictr.DICTR_ROOT_ENV, str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError):
        dictr.dictr_repo()
    monkeypatch.setenv(dictr.DICTR_ROOT_ENV, str(tmp_path))
    with pytest.raises(FileNotFoundError):
        dictr.load_dictr("v2s")  # repo exists but has no checkpoint


def _staged_repo() -> Path | None:
    try:
        repo = dictr.dictr_repo()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return repo if (repo / dictr.CONFIGS["v2s"].checkpoint).is_file() else None


@pytest.mark.skipif(_staged_repo() is None, reason="DICTr clone not staged")
def test_dictr_v2s_subpixel_shift() -> None:
    model = dictr.load_dictr("v2s", device="cpu")
    ref = 40 + 0.7 * gaussian_dots((256, 256), 1.5, density=0.3, seed=0)
    tar = fourier_shift(ref, 0.5, 0.0)
    flow = model(ref[None, None], tar[None, None])[0]
    interior = (slice(16, -16), slice(16, -16))
    assert abs(flow[0][interior].mean() - 0.5) < 0.05
    assert abs(flow[1][interior].mean()) < 0.05


@pytest.mark.skipif(_staged_repo() is None, reason="DICTr clone not staged")
@pytest.mark.parametrize("key", sorted(dictr.CONFIGS))
def test_dictr_checkpoints_load_strictly(key: str) -> None:
    path_before = list(sys.path)
    model = dictr.load_dictr(key, device="cpu")
    assert sys.path == path_before  # the clone is not left on sys.path
    assert "networks" not in sys.modules
    assert model.provenance["checkpoint"].endswith(dictr.CONFIGS[key].checkpoint)
    assert len(model.provenance["checkpoint_sha256"]) == 64


class _CudnnRejectingNet(torch.nn.Module):
    """Fails like an unsupported cuDNN call whenever cuDNN is enabled."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, img0, img1, **kwargs):
        self.calls += 1
        if torch.backends.cudnn.enabled:
            raise RuntimeError("cuDNN error: CUDNN_STATUS_NOT_SUPPORTED. This error may appear ...")
        b, _, h, w = img0.shape
        return {"flow_preds": [torch.ones(b, 2, h, w)]}


def test_predictor_falls_back_without_cudnn() -> None:
    net = _CudnnRejectingNet()
    predictor = dictr.DICTrPredictor(net, dictr.CONFIGS["v2s"], torch.device("cpu"))
    tiles = np.zeros((2, 1, 32, 32), dtype=np.float32)
    with pytest.warns(RuntimeWarning, match="without cuDNN"):
        flow = predictor(tiles, tiles)
    assert flow.shape == (2, 2, 32, 32)
    assert predictor.use_cudnn is False
    predictor(tiles, tiles)  # later calls skip the failing cuDNN attempt
    assert net.calls == 3
    assert torch.backends.cudnn.enabled  # the global flag is restored


def test_predictor_reraises_other_errors() -> None:
    class Broken(torch.nn.Module):
        def forward(self, img0, img1, **kwargs):
            raise RuntimeError("something else")

    predictor = dictr.DICTrPredictor(Broken(), dictr.CONFIGS["v2s"], torch.device("cpu"))
    tiles = np.zeros((1, 1, 32, 32), dtype=np.float32)
    with pytest.raises(RuntimeError, match="something else"):
        predictor(tiles, tiles)


def test_predictor_tiling_attributes() -> None:
    for key, config in dictr.CONFIGS.items():
        pred = dictr.DICTrPredictor(torch.nn.Identity(), config, torch.device("cpu"))
        assert pred.multiple_px == config.multiple_px, key
        assert pred.min_tile_px == pred.default_tile_px == config.tile_px, key
        assert pred.default_stride_px < pred.default_tile_px, key
