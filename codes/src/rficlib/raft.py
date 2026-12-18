"""Zero-shot inference with torchvision's RAFT optical-flow networks.

RAFT (https://arxiv.org/abs/2003.12039; torchvision implementation, BSD-3) estimates dense optical
flow with an all-pairs correlation volume at 1/8 resolution and iterative refinement. The released
weights are trained on natural-scene datasets (FlyingChairs, FlyingThings3D; the ``SKHT`` weights
are fine-tuned on Sintel, KITTI, HD1K and Things), not on speckle, so they serve as a different
architecture in the ensemble rather than as an accurate DIC method.

The weights are not downloaded at run time: a human stages the files from
``https://download.pytorch.org/models/<file>`` in ``<data root>/models/raft/`` (ADR 0003; see
``knowledge/notes/inference-ensemble.md``). Each file name ends in the first 8 hex digits of its
SHA-256, which :func:`load_raft` checks.

Conventions: tiles are gray values in 0-255; the flow ``(u, v)`` in px maps reference to deformed,
``ref(x, y) ~ tar(x + u, y + v)``, with u along columns (channel 0).
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from rficlib.paths import model_dir
from rficlib.thirdparty import sha256_file
from rficlib.tiling import TorchFlowPredictor


@dataclass(frozen=True)
class RAFTConfig:
    """One set of released torchvision RAFT weights."""

    label: str
    builder: str  # name of the builder in torchvision.models.optical_flow
    weights_file: str  # file name in <data root>/models/raft/
    num_flow_updates: int = 12


RAFT_CONFIGS: dict[str, RAFTConfig] = {
    "large": RAFTConfig(
        "RAFT large, C+T+SKHT (torchvision V2)", "raft_large", "raft_large_C_T_SKHT_V2-ff5fadd5.pth"
    ),
    "large-ct": RAFTConfig(
        "RAFT large, C+T (torchvision V2)", "raft_large", "raft_large_C_T_V2-1bb1363a.pth"
    ),
    "small": RAFTConfig(
        "RAFT small, C+T (torchvision V2)", "raft_small", "raft_small_C_T_V2-01064c6d.pth"
    ),
}
"""Released torchvision weights (``Raft_Large_Weights``, ``Raft_Small_Weights``)."""


def raft_input(tiles: torch.Tensor) -> torch.Tensor:
    """Convert gray tiles (B, 1, H, W) in 0-255 to RAFT's input (B, 3, H, W) in [-1, 1].

    This is torchvision's ``OpticalFlow`` preset (scale to [0, 1], normalise with mean and std
    0.5) applied to a gray image repeated in three channels.
    """
    return (tiles / 127.5 - 1.0).repeat(1, 3, 1, 1)


class RAFTPredictor(TorchFlowPredictor):
    """A loaded torchvision RAFT network as a :data:`~rficlib.tiling.FlowFn`.

    Parameters
    ----------
    model : torch.nn.Module
        RAFT network in eval mode on ``device``.
    config : RAFTConfig
        Weights the network was loaded with.
    device : torch.device
        Device of the network.
    use_cudnn : bool
        Start with cuDNN (see :class:`~rficlib.tiling.TorchFlowPredictor` for the fallback).
    """

    name = "RAFT"
    multiple_px = 8  # torchvision RAFT requires H and W divisible by 8
    min_tile_px = 128  # 4-level correlation pyramid at 1/8 resolution
    default_tile_px = 512  # all-pairs correlation of a 512 px tile: ~67 MB
    default_stride_px = 384
    default_batch_size = 4

    def __init__(
        self,
        model: torch.nn.Module,
        config: RAFTConfig,
        device: torch.device,
        use_cudnn: bool = True,
    ):
        super().__init__(model, device, use_cudnn)
        self.config = config

    def _forward(self, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        flows = self.model(
            raft_input(r), raft_input(t), num_flow_updates=self.config.num_flow_updates
        )
        return flows[-1]


def load_raft(
    key: str = "large",
    root: Path | None = None,
    device: str | torch.device | None = None,
    use_cudnn: bool = True,
    verify_hash: bool = True,
) -> RAFTPredictor:
    """Build a torchvision RAFT network and load staged weights, without any download.

    Parameters
    ----------
    key : str
        Key in :data:`RAFT_CONFIGS` (``"large"``, ``"large-ct"``, ``"small"``).
    root : Path, optional
        Folder with the weight files; default ``<data root>/models/raft``.
    device : str or torch.device, optional
        Default ``"cuda"`` if available, else ``"cpu"``.
    use_cudnn : bool
        Start with cuDNN enabled.
    verify_hash : bool
        Check that the file's SHA-256 starts with the hex suffix of its name.

    Returns
    -------
    RAFTPredictor
        The network in eval mode on ``device``, with ``provenance`` filled in.

    Raises
    ------
    FileNotFoundError
        If the folder or the weight file is missing.
    RuntimeError
        If the checksum does not match or the weights do not fit the architecture exactly.
    """
    config = RAFT_CONFIGS[key]
    root = model_dir("raft") if root is None else Path(root)
    path = root / config.weights_file
    if not path.is_file():
        raise FileNotFoundError(f"RAFT weights {path} not found.")
    import torchvision
    from torchvision.models import optical_flow

    digest = sha256_file(path)
    expected = Path(config.weights_file).stem.rpartition("-")[2]
    if verify_hash and not digest.startswith(expected):
        raise RuntimeError(
            f"SHA-256 of {path} starts with {digest[:8]}, expected {expected}; "
            "the download is corrupt or not the released file."
        )
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    model = getattr(optical_flow, config.builder)(weights=None, progress=False)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    predictor = RAFTPredictor(model.to(device).eval(), config, device, use_cudnn)
    predictor.provenance = {
        "label": config.label,
        "checkpoint": str(path),
        "checkpoint_sha256": digest,
        "code_commit": f"torchvision {torchvision.__version__}",
        "options": asdict(config),
    }
    return predictor
