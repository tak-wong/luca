"""Tests for model-agnostic tiled inference."""

import numpy as np
import pytest
import torch

from rficlib import dictr, tiling


def _constant_flow(ref: np.ndarray, tar: np.ndarray) -> np.ndarray:
    flow = np.empty((ref.shape[0], 2, *ref.shape[2:]), dtype=np.float32)
    flow[:, 0], flow[:, 1] = 0.25, -1.5
    return flow


def _echo_flow(ref: np.ndarray, tar: np.ndarray) -> np.ndarray:
    # Returns the tile's own pixels, so the stitched result must reproduce the image.
    return np.concatenate([ref, tar], axis=1)


def _four_channels(ref: np.ndarray, tar: np.ndarray) -> np.ndarray:
    out = np.empty((ref.shape[0], 4, *ref.shape[2:]), dtype=np.float32)
    out[:, 0], out[:, 1], out[:, 2], out[:, 3] = 1.0, -0.5, 0.04, 0.8
    return out


def test_tile_starts_cover_axis() -> None:
    assert tiling.tile_starts(256, 256, 192) == [0]
    assert tiling.tile_starts(600, 256, 192) == [0, 192, 344]
    with pytest.raises(ValueError):
        tiling.tile_starts(100, 128, 64)


def test_predict_tiled_constant_flow() -> None:
    img = np.zeros((300, 520))
    flow = tiling.predict_tiled(_constant_flow, img, img, tile_px=128, stride_px=96, batch_size=5)
    assert flow.shape == (2, 300, 520)
    np.testing.assert_allclose(flow[0], 0.25, rtol=1e-6)
    np.testing.assert_allclose(flow[1], -1.5, rtol=1e-6)


def test_predict_tiled_positions_and_coverage() -> None:
    rng = np.random.default_rng(0)
    ref = rng.uniform(0, 255, (333, 271))
    tar = rng.uniform(0, 255, (333, 271))
    flow = tiling.predict_tiled(_echo_flow, ref, tar, tile_px=64, stride_px=40, batch_size=7)
    np.testing.assert_allclose(flow[0], ref, rtol=1e-5)
    np.testing.assert_allclose(flow[1], tar, rtol=1e-5)


def test_predict_tiled_extra_channels() -> None:
    img = np.zeros((200, 150))
    out = tiling.predict_tiled(_four_channels, img, img, tile_px=64, stride_px=48, batch_size=3)
    assert out.shape == (4, 200, 150)
    for channel, value in enumerate([1.0, -0.5, 0.04, 0.8]):
        np.testing.assert_allclose(out[channel], value, rtol=1e-6)


def test_predict_tiled_rejects_wrong_output_shape() -> None:
    img = np.zeros((128, 128))

    def cropped(ref: np.ndarray, tar: np.ndarray) -> np.ndarray:
        return _constant_flow(ref, tar)[..., :-8, :]  # forgot to unpad

    def one_channel(ref: np.ndarray, tar: np.ndarray) -> np.ndarray:
        return _constant_flow(ref, tar)[:, :1]

    for fn in (cropped, one_channel):
        with pytest.raises(ValueError, match="Tile estimator returned shape"):
            tiling.predict_tiled(fn, img, img, tile_px=64, stride_px=64)


def test_rescale_and_upsample_flow() -> None:
    img = np.full((100, 120), 7.0)
    small = tiling.rescale(img, 2.0)
    assert small.shape == (50, 60)
    np.testing.assert_allclose(small, 7.0, rtol=1e-6)
    flow = np.stack([np.full((50, 60), 1.0), np.full((50, 60), -0.5)])
    up = tiling.upsample_flow(flow, (100, 120))
    assert up.shape == (2, 100, 120)
    np.testing.assert_allclose(up[0], 2.0, rtol=1e-6)
    np.testing.assert_allclose(up[1], -1.0, rtol=1e-6)
    with pytest.raises(ValueError):
        tiling.rescale(img, 0.5)


def test_upsample_flow_leaves_extra_channels_unscaled() -> None:
    small = np.stack([np.full((50, 60), v) for v in (1.0, -0.5, 0.04, 0.8)])
    up = tiling.upsample_flow(small, (100, 120))
    np.testing.assert_allclose(up[:2, 0, 0], [2.0, -1.0], rtol=1e-6)
    np.testing.assert_allclose(up[2], 0.04, rtol=1e-6)
    np.testing.assert_allclose(up[3], 0.8, rtol=1e-6)


def test_predict_field_scales_flow_back() -> None:
    img = np.zeros((256, 256))
    flow = tiling.predict_field(_constant_flow, img, img, scale=2.0, tile_px=64, stride_px=48)
    np.testing.assert_allclose(flow[0], 0.5, rtol=1e-5)
    np.testing.assert_allclose(flow[1], -3.0, rtol=1e-5)


def test_fit_tile_px() -> None:
    assert tiling.fit_tile_px((1000, 800), 512, 8, 128) == 512
    assert tiling.fit_tile_px((300, 203), 512, 8, 128) == 200
    assert tiling.fit_tile_px((300, 260), 256, 32, 256) == 256
    with pytest.raises(ValueError, match="too small"):
        tiling.fit_tile_px((300, 250), 256, 32, 256)
    with pytest.raises(ValueError, match="too small"):
        tiling.fit_tile_px((100, 100), 512, 8, 128)


def test_dictr_reexports_tiling() -> None:
    for name in ("FlowFn", "predict_field", "predict_tiled", "rescale", "tile_starts"):
        assert getattr(dictr, name) is getattr(tiling, name)
    for name in ("tile_window", "upsample_flow"):
        assert getattr(dictr, name) is getattr(tiling, name)


class _Doubler(tiling.TorchFlowPredictor):
    channels = ("u_px", "v_px", "var_px2")

    def _forward(self, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.cat([r, t, r + t], dim=1) * 2


def test_torch_flow_predictor_roundtrip() -> None:
    pred = _Doubler(torch.nn.Linear(2, 3), torch.device("cpu"))
    tiles = np.ones((2, 1, 16, 16), dtype=np.float32)
    out = pred(tiles, 3 * tiles)
    assert out.shape == (2, 3, 16, 16) and out.dtype == np.float32
    np.testing.assert_allclose(out[:, 0], 2.0)
    np.testing.assert_allclose(out[:, 1], 6.0)
    np.testing.assert_allclose(out[:, 2], 8.0)
    assert pred.num_parameters == 9
    assert pred.provenance == {}
