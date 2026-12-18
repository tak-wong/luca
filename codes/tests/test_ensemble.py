"""Tests for the black-box ensemble, with mock predictors instead of real networks."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rficlib import ensemble
from rficlib.ensemble import Ensemble, FieldSet, MemberSpec, run_ensemble, validate_pair
from rficlib.speckle import rescale_factor, speckle_size_px
from rficlib.synthetic import fourier_shift, gaussian_dots
from rficlib.tiling import TorchFlowPredictor


class _Constant(TorchFlowPredictor):
    """Returns a constant residual flow (and optional variance/confidence) for every tile."""

    multiple_px = 8
    min_tile_px = 32
    default_tile_px = 64
    default_stride_px = 48
    default_batch_size = 8

    def __init__(self, u: float, v: float, var: float | None = None, conf: float | None = None):
        super().__init__(torch.nn.Linear(1, 1), torch.device("cpu"))
        self.values = [u, v] + [x for x in (var, conf) if x is not None]
        if var is not None:
            self.channels = ("u_px", "v_px", "var_px2", "confidence")
        self.provenance = {"label": "mock", "checkpoint": "/nowhere/mock.pth"}
        self.calls = 0

    def _forward(self, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        b, _, h, w = r.shape
        return torch.tensor(self.values, dtype=torch.float32).view(1, -1, 1, 1).expand(b, -1, h, w)


@pytest.fixture
def mocks(monkeypatch: pytest.MonkeyPatch) -> dict[str, _Constant]:
    """Register a mock family whose keys map to predictors; returns the predictors by key."""
    predictors = {
        "a": _Constant(0.25, -0.5),
        "b": _Constant(-0.1, 0.2, var=0.04, conf=0.8),
    }

    def load(key: str, device: torch.device) -> _Constant:
        if key not in predictors:
            raise FileNotFoundError(f"mock weights {key} not staged")
        return predictors[key]

    monkeypatch.setitem(ensemble.LOADERS, "mock", load)
    return predictors


def _pair(shift: tuple[int, int] = (5, -3), side: int = 160) -> tuple[np.ndarray, np.ndarray]:
    """Crops of one speckle image displaced by an integer shift, without wrap-around."""
    big = gaussian_dots((side + 40, side + 40), 1.5, density=0.3, seed=1)
    dx, dy = shift
    ref = big[20 : 20 + side, 20 : 20 + side]
    tar = big[20 - dy : 20 - dy + side, 20 - dx : 20 - dx + side]  # tar(x + d) = ref(x)
    return ref, tar


def test_fields_on_reference_grid(mocks: dict[str, _Constant]) -> None:
    ref, tar = _pair((5, -3))
    spec = MemberSpec("m-a", "mock", "a", scale=2.0)
    fs = run_ensemble(ref, tar, [spec], device="cpu", verbose=False)
    assert fs.names == ["m-a"] and fs.shape == ref.shape
    assert fs.prealign.shift_px == (5, -3)
    assert fs.prealign.origin_px == (3, 0) and fs.prealign.overlap_shape == (157, 155)
    u, v = fs.u_px[0], fs.v_px[0]
    valid = np.zeros(ref.shape, dtype=bool)
    valid[3:, :155] = True
    np.testing.assert_array_equal(np.isfinite(u), valid)
    # integer shift + residual scaled by the actual size ratio of the downsampled grid
    np.testing.assert_allclose(u[valid], 5 + 0.25 * 155 / round(155 / 2), rtol=1e-5)
    np.testing.assert_allclose(v[valid], -3 - 0.5 * 157 / round(157 / 2), rtol=1e-5)
    assert np.isnan(fs.sigma_px).all() and np.isnan(fs.confidence).all()
    assert fs.members[0].scale_mode == "fixed" and fs.members[0].n_tiles > 1


def test_uncertainty_channels_scaled(mocks: dict[str, _Constant]) -> None:
    ref, tar = _pair((0, 0))
    specs = [MemberSpec("m-a", "mock", "a"), MemberSpec("m-b", "mock", "b", scale=2.0)]
    fs = run_ensemble(ref, tar, specs, device="cpu", verbose=False, shift_px=(0, 0))
    assert fs.prealign.peak is None
    np.testing.assert_allclose(fs.sigma_px[1], 0.4, rtol=1e-4)  # sqrt(0.04) * 2
    np.testing.assert_allclose(fs.confidence[1], 0.8, rtol=1e-5)
    assert np.isnan(fs.sigma_px[0]).all() and np.isnan(fs.confidence[0]).all()
    np.testing.assert_allclose(fs.member("m-b")["u_px"], -0.2, rtol=1e-5)


def test_auto_scale_from_speckle(mocks: dict[str, _Constant]) -> None:
    ref, tar = _pair((2, 1))
    spec = MemberSpec("m-a", "mock", "a", scale="auto", target_dot_px=2.0)
    fs = run_ensemble(ref, tar, [spec], device="cpu", verbose=False)
    row0, col0 = fs.prealign.origin_px
    h, w = fs.prealign.overlap_shape
    dot = speckle_size_px(ref[row0 : row0 + h, col0 : col0 + w])
    assert fs.prealign.dot_size_px == pytest.approx(dot)
    assert fs.members[0].scale == pytest.approx(rescale_factor(dot, 2.0))
    assert fs.members[0].scale_mode == "auto" and fs.members[0].target_dot_px == 2.0


def test_missing_members(mocks: dict[str, _Constant]) -> None:
    specs = [
        MemberSpec("m-a", "mock", "a"),
        MemberSpec("m-x", "mock", "x"),
        MemberSpec("m-y", "mock", "y"),
    ]
    with pytest.raises(FileNotFoundError, match=r"2 member\(s\)") as err:
        Ensemble(specs, device="cpu", verbose=False)
    assert "m-x" in str(err.value) and "m-y" in str(err.value)
    assert mocks["a"].calls == 0  # nothing ran before the error

    with pytest.warns(RuntimeWarning, match="Skipping member m-[xy]"):
        ens = Ensemble(specs, device="cpu", missing="skip", verbose=False)
    assert ens.names == ["m-a"]
    ref, tar = _pair()
    fs = ens(ref, tar)
    assert [s["name"] for s in fs.metadata["skipped"]] == ["m-x", "m-y"]

    with pytest.raises(FileNotFoundError, match="No ensemble member"), pytest.warns(RuntimeWarning):
        Ensemble(specs[1:], device="cpu", missing="skip", verbose=False)


def test_member_names_and_registry(mocks: dict[str, _Constant]) -> None:
    spec = MemberSpec("m-a", "mock", "a")
    with pytest.raises(ValueError, match="unique"):
        Ensemble([spec, spec], device="cpu", verbose=False)
    with pytest.raises(KeyError, match="Unknown member"):
        Ensemble(["no-such-member"], device="cpu", verbose=False)
    assert set(ensemble.DEFAULT_MEMBERS) <= set(ensemble.MEMBERS)
    assert {s.family for s in ensemble.MEMBERS.values()} <= set(ensemble.LOADERS)


def test_shared_model_loaded_once(mocks: dict[str, _Constant], monkeypatch) -> None:
    loads = []
    original = ensemble.LOADERS["mock"]
    monkeypatch.setitem(ensemble.LOADERS, "mock", lambda k, d: loads.append(k) or original(k, d))
    specs = [MemberSpec("m-1", "mock", "a", scale=1.0), MemberSpec("m-2", "mock", "a", scale=2.0)]
    ens = Ensemble(specs, device="cpu", verbose=False)
    assert loads == ["a"] and ens.names == ["m-1", "m-2"]


def test_too_small_for_member(mocks: dict[str, _Constant]) -> None:
    ref, tar = _pair((0, 0), side=64)
    spec = MemberSpec("m-a", "mock", "a", scale=4.0)  # 16 px after downsampling < 32 px tile
    with pytest.raises(ValueError, match="Member m-a"):
        run_ensemble(ref, tar, [spec], device="cpu", verbose=False)


def test_validate_pair() -> None:
    img = np.full((40, 50), 100, dtype=np.uint8)
    ref, tar = validate_pair(img, img)
    assert ref.dtype == np.float32 and ref.shape == (40, 50)
    with pytest.raises(ValueError, match="equal shape"):
        validate_pair(img, img[:-1])
    with pytest.raises(ValueError, match="equal shape"):
        validate_pair(np.zeros((2, 40, 50)), np.zeros((2, 40, 50)))
    with pytest.raises(ValueError, match="NaN"):
        validate_pair(np.where(img > 0, np.nan, 0.0), img)
    with pytest.raises(ValueError, match="outside 0-255"):
        validate_pair(img.astype(np.uint16) * 4, img)
    with pytest.raises(ValueError, match="real numbers"):
        validate_pair(img > 0, img)
    with pytest.warns(UserWarning, match="clipping"):
        ref, _ = validate_pair(np.full((4, 4), 255.6), np.full((4, 4), 10.0))
    assert ref.max() == 255


def test_save_load_roundtrip(mocks: dict[str, _Constant], tmp_path: Path) -> None:
    ref, tar = _pair((3, 2))
    specs = [MemberSpec("m-a", "mock", "a"), MemberSpec("m-b", "mock", "b")]
    fs = run_ensemble(ref, tar, specs, device="cpu", verbose=False, inputs={"pair": "test"})
    path = fs.save(tmp_path / "out" / "fields")
    assert path.suffix == ".npz"
    back = FieldSet.load(path)
    for key in ("u_px", "v_px", "sigma_px", "confidence"):
        np.testing.assert_array_equal(getattr(back, key), getattr(fs, key))
    assert back.describe() == fs.describe()
    assert back.prealign == fs.prealign
    meta = back.metadata
    assert meta["format"] == "rficlib.FieldSet" and meta["inputs"]["pair"] == "test"
    assert len(meta["inputs"]["ref_array_sha256"]) == 64
    with np.load(path, allow_pickle=False) as npz:
        assert set(npz.files) == {"u_px", "v_px", "sigma_px", "confidence", "metadata"}
        assert json.loads(npz["metadata"].item())["members"][1]["name"] == "m-b"


def _dictr_staged() -> bool:
    try:
        from rficlib.dictr import CONFIGS, dictr_repo

        return (dictr_repo() / CONFIGS["v2s"].checkpoint).is_file()
    except (FileNotFoundError, NotADirectoryError):
        return False


@pytest.mark.skipif(not _dictr_staged(), reason="DICTr clone not staged")
def test_dictr_member_known_shift() -> None:
    big = 40 + 0.7 * gaussian_dots((300, 300), 1.5, density=0.3, seed=0)
    ref = big[20:279, 20:279]
    # tar(x + 3.3, y + 3) = ref(x, y): sub-pixel part by Fourier shift, integer part by cropping
    tar = np.round(fourier_shift(big, 0.3, 0.0))[17:276, 17:276]
    spec = MemberSpec("dictr-v2s-native", "dictr", "v2s", scale=1.0)  # overlap = one 256 px tile
    fs = Ensemble([spec], device="cpu", verbose=False)(ref, tar, warmup=False)  # CPU: ~10 s/tile
    assert fs.prealign.shift_px == (3, 3) and fs.members[0].n_tiles == 1
    assert fs.members[0].checkpoint == "models/dictr/checkpoints/v2/Supervised.pth"
    inner = (slice(40, -40), slice(40, -40))
    assert abs(np.nanmedian(fs.u_px[0][inner]) - 3.3) < 0.05
    assert abs(np.nanmedian(fs.v_px[0][inner]) - 3.0) < 0.05


def test_cpu_runs_one_tile_at_a_time(mocks: dict[str, _Constant]) -> None:
    """Large batches of a full image do not fit into main memory."""
    ref, tar = _pair((0, 0))
    spec = MemberSpec("m-a", "mock", "a", batch_size=64)
    fs = Ensemble([spec], device="cpu", verbose=False)(ref, tar, warmup=False)
    info = fs.members[0]
    assert info.batch_size == ensemble.CPU_BATCH_SIZE == 1
    assert info.n_tiles > 1 and mocks["a"].calls == info.n_tiles
