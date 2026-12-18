"""Zero-shot inference with SEA-RAFT, including its mixture-of-Laplace uncertainty.

SEA-RAFT (https://arxiv.org/abs/2405.14793, https://github.com/princeton-vl/SEA-RAFT, BSD-3) is a
RAFT variant that also predicts, per pixel, a two-component Laplace mixture for the flow error.
Like RAFT it is trained on natural scenes, not on speckle.

Code and checkpoints are not vendored: a human clones the repository to
``<data root>/models/sea-raft`` and puts the released checkpoints in its ``models/`` folder
(ADR 0003; see ``knowledge/notes/inference-ensemble.md``). The model arguments are read from the
clone's own ``config/eval/*.json``. Upstream builds the network with ImageNet ResNet weights
downloaded from the internet; :func:`offline_backbones` suppresses that, since the checkpoint
overwrites every weight anyway.

Uncertainty: the mixture weights are ``softmax(info[:, :2])``; the log scale of the large
component is clamped to ``[0, var_max]``, of the small one to ``[var_min, 0]`` (as upstream). A
Laplace distribution with scale b has variance 2 b^2, so the mixture variance per flow component
is ``sum_k pi_k 2 b_k^2`` (the same for u and v). With the released ``var_min = 0`` the small
component has b = 1 px, so the standard deviation is at least sqrt(2) px of the network grid: it
flags outliers but cannot express sub-pixel uncertainty. The weight of the small component is
returned as a confidence in [0, 1].

Conventions: tiles are gray values in 0-255; the flow ``(u, v)`` in px maps reference to deformed,
``ref(x, y) ~ tar(x + u, y + v)``, with u along columns (channel 0).
"""

import argparse
import functools
import importlib
import json
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from rficlib.paths import model_dir
from rficlib.thirdparty import git_commit, isolated_imports, sha256_file, top_level_names
from rficlib.tiling import TorchFlowPredictor

SIGMA_DEFINITION = (
    "standard deviation of the SEA-RAFT Laplace mixture per flow component, "
    "sqrt(sum_k pi_k 2 b_k^2), scaled to original px; at least sqrt(2) * exp(var_min) * scale px"
)
CONFIDENCE_DEFINITION = "SEA-RAFT mixture weight of the small-scale (inlier) Laplace component"


@dataclass(frozen=True)
class SEARAFTConfig:
    """One released SEA-RAFT checkpoint and its evaluation config."""

    label: str
    config_json: str  # relative to the clone
    checkpoint: str  # relative to the clone


_CHECKPOINTS = {
    "spring": ("Spring", "models/Tartan-C-T-TSKH-spring540x960-{size}.pth"),
    "sintel": ("Sintel", "models/Tartan-C-T-TSKH432x960-{size}.pth"),
    "kitti": ("KITTI", "models/Tartan-C-T-TSKH-kitti432x960-{size}.pth"),
}

SEARAFT_CONFIGS: dict[str, SEARAFTConfig] = {
    f"{name}-{size}": SEARAFTConfig(
        f"SEA-RAFT {size}, {label} checkpoint"
        + (" (M weights, 12 iterations)" if size == "L" else ""),
        f"config/eval/{name}-{size}.json",
        path.format(size="M" if size == "L" else size),
    )
    for name, (label, path) in _CHECKPOINTS.items()
    for size in ("S", "M", "L")
}
"""Checkpoints of the SEA-RAFT model zoo with the clone's ``config/eval`` files. S uses a
ResNet18 and M a ResNet34 encoder, both with 4 iterations. No L checkpoint is released; the L
configs equal M except ``iters: 12``, so L runs the M weights with 12 iterations (pairing inferred
from the configs, not documented upstream)."""


def read_args(path: Path) -> argparse.Namespace:
    """Read a SEA-RAFT config JSON into the namespace the network expects."""
    return argparse.Namespace(**json.loads(Path(path).read_text()))


def mixture_moments(
    info: torch.Tensor, var_min: float, var_max: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Variance and inlier weight of SEA-RAFT's Laplace mixture.

    Parameters
    ----------
    info : torch.Tensor
        Shape (B, 4, H, W): two mixture logits, then the raw log scales of the large and the small
        component.
    var_min, var_max : float
        Clamp limits of the log scales from the model config.

    Returns
    -------
    tuple of torch.Tensor
        Variance in px^2 per flow component and weight of the small component, each (B, 1, H, W).
    """
    weight = info[:, :2].softmax(dim=1)
    log_b_large = info[:, 2:3].clamp(min=0, max=var_max)
    log_b_small = info[:, 3:4].clamp(min=var_min, max=0)
    variance = 2 * (
        weight[:, 0:1] * torch.exp(2 * log_b_large) + weight[:, 1:2] * torch.exp(2 * log_b_small)
    )
    return variance, weight[:, 1:2]


@contextmanager
def offline_backbones() -> Iterator[None]:
    """Build torchvision ResNets without pretrained weights and refuse downloads meanwhile.

    Inside the block, ``torchvision.models.resnet18`` and ``resnet34`` ignore their ``weights``
    argument, and ``torch.hub.download_url_to_file`` raises instead of contacting the network.
    Both are restored on exit.
    """
    import torch.hub
    import torchvision.models as tvm

    originals = {name: getattr(tvm, name) for name in ("resnet18", "resnet34")}

    def without_weights(builder):
        @functools.wraps(builder)
        def build(*args, weights=None, pretrained=None, **kwargs):
            return builder(*args, weights=None, **kwargs)

        return build

    def refuse(url: str, *args, **kwargs):
        raise RuntimeError(f"Download of {url} attempted while building a model offline.")

    download = torch.hub.download_url_to_file
    try:
        for name, builder in originals.items():
            setattr(tvm, name, without_weights(builder))
        torch.hub.download_url_to_file = refuse
        yield
    finally:
        for name, builder in originals.items():
            setattr(tvm, name, builder)
        torch.hub.download_url_to_file = download


class SEARAFTPredictor(TorchFlowPredictor):
    """A loaded SEA-RAFT network as a :data:`~rficlib.tiling.FlowFn` with uncertainty channels.

    Parameters
    ----------
    model : torch.nn.Module
        SEA-RAFT network in eval mode on ``device``.
    config : SEARAFTConfig
        Checkpoint the network was loaded with.
    args : argparse.Namespace
        Model arguments from the config JSON (``iters``, ``var_min``, ``var_max``).
    device : torch.device
        Device of the network.
    use_cudnn : bool
        Start with cuDNN (see :class:`~rficlib.tiling.TorchFlowPredictor` for the fallback).
    """

    name = "SEA-RAFT"
    channels = ("u_px", "v_px", "var_px2", "confidence")
    multiple_px = 8  # SEA-RAFT pads internally; multiples of 8 avoid the padding
    min_tile_px = 128
    default_tile_px = 512
    default_stride_px = 384
    default_batch_size = 4

    def __init__(
        self,
        model: torch.nn.Module,
        config: SEARAFTConfig,
        args: argparse.Namespace,
        device: torch.device,
        use_cudnn: bool = True,
    ):
        super().__init__(model, device, use_cudnn)
        self.config = config
        self.args = args

    def _forward(self, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # SEA-RAFT normalises 0-255 RGB input itself.
        with warnings.catch_warnings():
            # The clone calls torch.meshgrid without `indexing`; it needs today's default ("ij").
            warnings.filterwarnings("ignore", message="torch.meshgrid", category=UserWarning)
            out = self.model(
                r.repeat(1, 3, 1, 1), t.repeat(1, 3, 1, 1), iters=self.args.iters, test_mode=True
            )
        variance, confidence = mixture_moments(
            out["info"][-1], self.args.var_min, self.args.var_max
        )
        return torch.cat([out["flow"][-1], variance, confidence], dim=1)


def _strip_module_prefix(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Remove a ``module.`` prefix (DataParallel checkpoints) if every key has it."""
    if state and all(k.startswith("module.") for k in state):
        return {k.removeprefix("module."): v for k, v in state.items()}
    return state


def load_searaft(
    key: str = "spring-M",
    repo: Path | None = None,
    device: str | torch.device | None = None,
    use_cudnn: bool = True,
) -> SEARAFTPredictor:
    """Build SEA-RAFT from a staged clone and load a checkpoint, without any download.

    Parameters
    ----------
    key : str
        Key in :data:`SEARAFT_CONFIGS` (``"spring-M"``, ``"sintel-M"``, ``"kitti-M"``).
    repo : Path, optional
        SEA-RAFT clone; default ``<data root>/models/sea-raft``.
    device : str or torch.device, optional
        Default ``"cuda"`` if available, else ``"cpu"``.
    use_cudnn : bool
        Start with cuDNN enabled.

    Returns
    -------
    SEARAFTPredictor
        The network in eval mode on ``device``, with ``provenance`` filled in.

    Raises
    ------
    FileNotFoundError
        If the clone, its config or the checkpoint is missing.
    RuntimeError
        If the checkpoint does not match the architecture exactly (strict loading; upstream loads
        with ``strict=False``), or if building the network tries to download anything.
    """
    config = SEARAFT_CONFIGS[key]
    repo = model_dir("sea-raft") if repo is None else Path(repo)
    config_path, checkpoint = repo / config.config_json, repo / config.checkpoint
    for path in (config_path, checkpoint):
        if not path.is_file():
            raise FileNotFoundError(f"SEA-RAFT file {path} not found.")
    args = read_args(config_path)
    options = dict(vars(args))  # before the network adds its own fields to args
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    core = repo / "core"  # flat imports (raft, update, corr, utils, ...) relative to core/
    with isolated_imports(core, top_level_names(core)), offline_backbones():
        model = importlib.import_module("raft").RAFT(args)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(_strip_module_prefix(state), strict=True)
    predictor = SEARAFTPredictor(model.to(device).eval(), config, args, device, use_cudnn)
    predictor.provenance = {
        "label": config.label,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "code_commit": git_commit(repo),
        "options": {**asdict(config), "args": options},
        "sigma_definition": SIGMA_DEFINITION,
        "confidence_definition": CONFIDENCE_DEFINITION,
    }
    return predictor
