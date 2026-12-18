"""Zero-shot inference with the pretrained DICTr networks.

DICTr (https://github.com/vincentjzy/dictr, Apache-2.0) is a GMFlow-based transformer for
digital image correlation. Its code and checkpoints are not vendored: a human clones the
repository to ``<data root>/models/dictr`` (ADR 0003), or sets ``DICTR_ROOT`` to a clone.
This module imports the network class from that clone and loads a checkpoint; tiled inference on
arbitrarily large images is in :mod:`rficlib.tiling` (re-exported here for existing notebooks).

Conventions: images are gray values in 0-255 (DICTr divides by 255 internally; 8-bit data only).
A flow ``(u, v)`` is in pixels along (columns, rows) and maps reference to deformed:
``ref(x, y) ~ tar(x + u, y + v)``.
"""

import importlib
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from rficlib.paths import model_dir
from rficlib.thirdparty import git_commit, isolated_imports, sha256_file
from rficlib.tiling import (
    FlowFn,
    TorchFlowPredictor,
    predict_field,
    predict_tiled,
    rescale,
    tile_starts,
    tile_window,
    upsample_flow,
)

__all__ = [
    "CONFIGS",
    "DICTR_ROOT_ENV",
    "DICTrConfig",
    "DICTrPredictor",
    "FlowFn",
    "dictr_repo",
    "git_commit",
    "load_dictr",
    "predict_field",
    "predict_tiled",
    "rescale",
    "tile_starts",
    "tile_window",
    "upsample_flow",
]

DICTR_ROOT_ENV = "DICTR_ROOT"


@dataclass(frozen=True)
class DICTrConfig:
    """Architecture and checkpoint of one released DICTr model."""

    label: str
    checkpoint: str  # relative to the repository root
    feature_channels: int
    num_transformer_layers: int
    attn_splits_list: tuple[int, int]
    tile_px: int  # tile side used in training
    multiple_px: int  # tile sides must be a multiple of this


CONFIGS: dict[str, DICTrConfig] = {
    "v1": DICTrConfig("v1 supervised", "checkpoints/v1/step_080000.pth", 128, 12, (2, 8), 128, 16),
    "v2s": DICTrConfig("v2 supervised", "checkpoints/v2/Supervised.pth", 256, 6, (4, 16), 256, 32),
    "v2u": DICTrConfig("v2 unsupervised Base", "checkpoints/v2/Base.pth", 256, 6, (4, 16), 256, 32),
    "v2u-smooth": DICTrConfig(
        "v2 unsupervised Smooth", "checkpoints/v2/Smooth.pth", 256, 6, (4, 16), 256, 32
    ),
    "v2u-nomrdgc": DICTrConfig(
        "v2 unsupervised without MrDGC", "checkpoints/v2/WithoutMrDGC.pth", 256, 6, (4, 16), 256, 32
    ),
}
"""Released checkpoints; arguments as in ``knowledge/notes/learned-dic-methods.md``. Smooth and
WithoutMrDGC are unsupervised v2 variants trained with other loss weights (DICTr README)."""


def dictr_repo() -> Path:
    """Return the root of the DICTr clone.

    Returns
    -------
    Path
        ``$DICTR_ROOT`` if set and non-empty, otherwise ``<data root>/models/dictr``.

    Raises
    ------
    FileNotFoundError
        If the folder does not exist.
    """
    value = os.environ.get(DICTR_ROOT_ENV, "").strip()
    if not value:
        return model_dir("dictr")
    path = Path(value).expanduser()
    if not path.is_dir():
        raise FileNotFoundError(f"{DICTR_ROOT_ENV}={path} is not a directory.")
    return path


class DICTrPredictor(TorchFlowPredictor):
    """A loaded DICTr network as a :data:`~rficlib.tiling.FlowFn` for tiled inference.

    Parameters
    ----------
    model : torch.nn.Module
        DICTr network in eval mode on ``device``.
    config : DICTrConfig
        Configuration the network was built with; sets the tile size and multiple.
    device : torch.device
        Device of the network.
    use_cudnn : bool
        Start with cuDNN (see :class:`~rficlib.tiling.TorchFlowPredictor` for the fallback).
    """

    name = "DICTr"
    # Local matching samples B * channels * (tile / 2)^2 * 81 values in one tensor. With 16 tiles
    # of 256 px that is 20 GiB and more than 2^31 values: too much for a 24 GB GPU, and cuDNN
    # rejected it. Four tiles (5 GiB) ran with cuDNN on an RTX 4090.
    default_batch_size = 4

    def __init__(
        self,
        model: torch.nn.Module,
        config: DICTrConfig,
        device: torch.device,
        use_cudnn: bool = True,
    ):
        super().__init__(model, device, use_cudnn)
        self.config = config
        self.multiple_px = config.multiple_px
        self.min_tile_px = config.tile_px  # never shrink tiles below the training size
        self.default_tile_px = config.tile_px
        self.default_stride_px = config.tile_px * 3 // 4

    def _forward(self, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        out = self.model(
            r,
            t,
            attn_splits_list=list(self.config.attn_splits_list),
            corr_radius_list=[-1, 4],
            prop_radius_list=[-1, 1],
        )
        return out["flow_preds"][-1]


def load_dictr(
    key: str = "v2s",
    repo: Path | None = None,
    device: str | torch.device | None = None,
    use_cudnn: bool = True,
) -> DICTrPredictor:
    """Build a DICTr network and load a released checkpoint.

    Parameters
    ----------
    key : str
        Key in :data:`CONFIGS` (for example ``"v1"``, ``"v2s"``, ``"v2u"``).
    repo : Path, optional
        DICTr clone; default :func:`dictr_repo`.
    device : str or torch.device, optional
        Default ``"cuda"`` if available, else ``"cpu"``.
    use_cudnn : bool
        Start with cuDNN enabled (see :class:`DICTrPredictor` for the automatic fallback).

    Returns
    -------
    DICTrPredictor
        The network in eval mode on ``device``; ``provenance`` holds the checkpoint path, its
        SHA-256 and the commit of the clone.

    Raises
    ------
    FileNotFoundError
        If the clone or the checkpoint is missing.
    RuntimeError
        If the checkpoint does not match the architecture exactly (strict loading).
    """
    config = CONFIGS[key]
    repo = dictr_repo() if repo is None else Path(repo)
    checkpoint = repo / config.checkpoint
    if not checkpoint.is_file():
        raise FileNotFoundError(f"DICTr checkpoint {checkpoint} not found.")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    # The network package uses imports relative to the repo root; keep it off sys.path afterwards.
    with isolated_imports(repo, ("networks",)):
        model = importlib.import_module("networks.dictr").DICTr(
            num_scales=2,
            upsample_factor=2,
            feature_channels=config.feature_channels,
            attention_type="swin",
            num_transformer_layers=config.num_transformer_layers,
            ffn_dim_expansion=4,
            num_head=1,
        )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
    model.load_state_dict(state, strict=True)
    predictor = DICTrPredictor(model.to(device).eval(), config, device, use_cudnn)
    predictor.provenance = {
        "label": config.label,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "code_commit": git_commit(repo),
        "options": asdict(config),
    }
    return predictor
