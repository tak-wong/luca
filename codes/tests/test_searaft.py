"""Tests for the SEA-RAFT wrapper with a fake clone; the real model only if staged."""

import json
import math
import sys
import warnings
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

from rficlib import searaft
from rficlib.paths import model_dir
from rficlib.synthetic import fourier_shift, gaussian_dots

# A minimal stand-in for SEA-RAFT's core/: flat imports, a namespace package `utils`, and an
# ImageNet backbone requested at construction time, as in upstream ResNetFPN._init_weights.
_FAKE_RAFT = """
import torch
from torch import nn
from update import Head
from utils.utils import unit


class RAFT(nn.Module):
    def __init__(self, args):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)  # downloads unless suppressed
        args.corr_levels = 4  # upstream adds fields to args
        self.head = Head()

    def forward(self, image1, image2, iters=None, flow_gt=None, test_mode=False):
        assert image1.shape[1] == 3 and test_mode
        out = self.head(unit(image1 - image2))
        flow, info = out[:, :2], out[:, 2:]
        return {"final": flow, "flow": [flow], "info": [info], "nf": None}
"""
_FAKE_UPDATE = """
from torch import nn


class Head(nn.Conv2d):
    def __init__(self):
        super().__init__(3, 6, 1)
"""


def _fake_clone(root: Path) -> Path:
    core = root / "core"
    (core / "utils").mkdir(parents=True)
    (core / "raft.py").write_text(_FAKE_RAFT)
    (core / "update.py").write_text(_FAKE_UPDATE)
    (core / "utils" / "utils.py").write_text("def unit(x):\n    return x / 255.0\n")
    config = searaft.SEARAFT_CONFIGS["spring-M"]
    (root / config.config_json).parent.mkdir(parents=True)
    args = {"iters": 4, "var_min": 0, "var_max": 10, "dim": 128}
    (root / config.config_json).write_text(json.dumps(args))
    (root / config.checkpoint).parent.mkdir(parents=True)
    torch.manual_seed(0)
    head = torch.nn.Conv2d(3, 6, 1)
    torch.save({f"head.{k}": v for k, v in head.state_dict().items()}, root / config.checkpoint)
    return root


def test_mixture_moments() -> None:
    info = torch.tensor([0.0, 0.0, 1.0, -0.5]).view(1, 4, 1, 1)
    var, conf = searaft.mixture_moments(info, var_min=0, var_max=10)
    assert var.shape == conf.shape == (1, 1, 1, 1)
    assert var.item() == pytest.approx(math.e**2 + 1)  # 2 (0.5 e^2 + 0.5 * 1^2)
    assert conf.item() == pytest.approx(0.5)
    var, _ = searaft.mixture_moments(info, var_min=-2, var_max=10)
    assert var.item() == pytest.approx(math.e**2 + math.exp(-1))
    clamped = torch.tensor([3.0, -3.0, 12.0, 1.0]).view(1, 4, 1, 1)
    var, conf = searaft.mixture_moments(clamped, var_min=0, var_max=10)
    p_large = 1 / (1 + math.exp(-6))
    assert var.item() == pytest.approx(2 * (p_large * math.exp(20) + (1 - p_large)), rel=1e-5)
    assert conf.item() == pytest.approx(1 - p_large, rel=1e-4)
    # with var_min = 0 the standard deviation never drops below sqrt(2) px
    raw = torch.randn(1000, 4, 1, 1) * 5
    assert searaft.mixture_moments(raw, 0, 10)[0].min().item() >= 2 - 1e-5


def test_offline_backbones_restores() -> None:
    import torch.hub
    import torchvision.models as tvm

    before = (tvm.resnet18, tvm.resnet34, torch.hub.download_url_to_file)
    with searaft.offline_backbones():
        assert tvm.resnet34 is not before[1]
        with pytest.raises(RuntimeError, match="offline"):
            torch.hub.download_url_to_file("https://example.invalid/w.pth", "w.pth")
    assert (tvm.resnet18, tvm.resnet34, torch.hub.download_url_to_file) == before


def test_load_fake_clone_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch-home"))  # no cached ImageNet weights
    repo = _fake_clone(tmp_path / "sea-raft")
    path_before = list(sys.path)
    pred = searaft.load_searaft("spring-M", repo=repo, device="cpu")
    assert sys.path == path_before
    assert not {"raft", "update", "utils"} & set(sys.modules)
    assert not (tmp_path / "torch-home").exists()
    assert pred.provenance["options"]["args"] == {
        "iters": 4,
        "var_min": 0,
        "var_max": 10,
        "dim": 128,
    }
    assert "sqrt(2)" in pred.provenance["sigma_definition"]

    tiles = np.random.default_rng(0).uniform(0, 255, (2, 1, 16, 16)).astype(np.float32)
    out = pred(tiles, tiles[::-1].copy())
    assert out.shape == (2, 4, 16, 16)
    assert (out[:, 2] >= 2 - 1e-5).all()  # variance floor with var_min = 0
    assert ((out[:, 3] >= 0) & (out[:, 3] <= 1)).all()


def test_only_the_meshgrid_warning_is_hidden() -> None:
    class Noisy(torch.nn.Module):
        def forward(self, image1, image2, iters, test_mode):
            warnings.warn("torch.meshgrid: in an upcoming release, ...", UserWarning, stacklevel=1)
            warnings.warn("something else", UserWarning, stacklevel=1)
            b, _, h, w = image1.shape
            return {"flow": [torch.zeros(b, 2, h, w)], "info": [torch.zeros(b, 4, h, w)]}

    config = searaft.SEARAFT_CONFIGS["spring-M"]
    args = Namespace(iters=1, var_min=0, var_max=10)
    pred = searaft.SEARAFTPredictor(Noisy(), config, args, torch.device("cpu"))
    tiles = np.zeros((1, 1, 8, 8), np.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pred(tiles, tiles)
    assert [str(w.message) for w in caught] == ["something else"]


def test_strict_loading(tmp_path: Path) -> None:
    repo = _fake_clone(tmp_path / "sea-raft")
    checkpoint = repo / searaft.SEARAFT_CONFIGS["spring-M"].checkpoint
    state = torch.load(checkpoint, weights_only=True)
    torch.save({f"module.{k}": v for k, v in state.items()}, checkpoint)
    searaft.load_searaft("spring-M", repo=repo, device="cpu")  # prefix stripped
    torch.save({**state, "extra.weight": torch.zeros(1)}, checkpoint)
    with pytest.raises(RuntimeError, match="extra.weight"):
        searaft.load_searaft("spring-M", repo=repo, device="cpu")


def test_missing_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="spring-M.json"):
        searaft.load_searaft("spring-M", repo=tmp_path, device="cpu")


def _staged() -> bool:
    try:
        repo = model_dir("sea-raft")
    except (FileNotFoundError, NotADirectoryError):
        return False
    return (repo / searaft.SEARAFT_CONFIGS["spring-M"].checkpoint).is_file()


@pytest.mark.skipif(not _staged(), reason="SEA-RAFT clone or checkpoint not staged")
def test_searaft_shift_convention() -> None:
    # Checks sign, axes and the uncertainty floor, not accuracy (not trained on speckle).
    pred = searaft.load_searaft("spring-M", device="cpu")
    ref = 40 + 0.7 * gaussian_dots((256, 256), 2.5, density=0.3, seed=0)
    tar = fourier_shift(ref, 2.0, -1.0)
    out = pred(ref[None, None], tar[None, None])[0]
    inner = (slice(32, -32), slice(32, -32))
    assert abs(np.median(out[0][inner]) - 2.0) < 0.25
    assert abs(np.median(out[1][inner]) + 1.0) < 0.25
    assert np.sqrt(out[2]).min() >= np.sqrt(2) * math.exp(pred.args.var_min) - 1e-4
