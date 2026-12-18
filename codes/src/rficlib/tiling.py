"""Model-agnostic tiled inference of dense displacement fields.

A tile estimator (:data:`FlowFn`) maps batches of reference and deformed tiles to per-pixel
outputs: channels 0 and 1 are the flow ``(u, v)`` in px, further channels (for example a variance
or a confidence) are optional. :func:`predict_tiled` runs it on overlapping tiles of a large image
and blends them with a Hann window; :func:`predict_field` adds downsampling before and upsampling
after. :class:`TorchFlowPredictor` wraps a torch network as a tile estimator.

Conventions: images are gray values in 0-255. A flow ``(u, v)`` is in pixels along (columns,
rows) and maps reference to deformed: ``ref(x, y) ~ tar(x + u, y + v)``.
"""

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

FlowFn = Callable[[np.ndarray, np.ndarray], np.ndarray]
"""Maps batched tiles ``ref, tar`` of shape (B, 1, H, W) to outputs of shape (B, C, H, W), C >= 2;
channels 0 and 1 are the flow (u, v) in px."""


def tile_starts(length_px: int, tile_px: int, stride_px: int) -> list[int]:
    """Return tile origins along one axis: a regular grid with the last tile flush to the end.

    Raises
    ------
    ValueError
        If the axis is shorter than one tile or the stride is not positive.
    """
    if length_px < tile_px:
        raise ValueError(f"Image side {length_px} px is shorter than the tile ({tile_px} px).")
    if stride_px <= 0:
        raise ValueError(f"stride_px must be positive, got {stride_px}.")
    starts = list(range(0, length_px - tile_px + 1, stride_px))
    if starts[-1] != length_px - tile_px:
        starts.append(length_px - tile_px)
    return starts


def tile_window(tile_px: int, floor: float = 1e-3) -> np.ndarray:
    """Separable Hann blending window of shape (tile_px, tile_px), floored at ``floor``.

    The floor keeps image borders covered by a single tile defined; elsewhere the tile borders,
    where the network sees less context, get almost no weight.
    """
    w = np.sin(np.pi * (np.arange(tile_px) + 0.5) / tile_px) ** 2
    w = np.maximum(w, floor)
    return np.outer(w, w)


def fit_tile_px(shape: tuple[int, int], tile_px: int, multiple_px: int = 1, min_px: int = 1) -> int:
    """Return the largest usable tile side for an image: at most ``tile_px`` and the image side.

    Parameters
    ----------
    shape : tuple of int
        (rows, columns) of the image the tiles are cut from.
    tile_px : int
        Preferred tile side in px.
    multiple_px : int
        The tile side must be a multiple of this.
    min_px : int
        Smallest tile side the model accepts.

    Returns
    -------
    int
        Tile side in px.

    Raises
    ------
    ValueError
        If the image is too small for a tile of at least ``min_px``.
    """
    tile = min(tile_px, *shape) // multiple_px * multiple_px
    if tile < max(min_px, multiple_px):
        raise ValueError(
            f"Image of {shape[0]} x {shape[1]} px is too small for a tile of at least "
            f"{max(min_px, multiple_px)} px."
        )
    return tile


def predict_tiled(
    flow_fn: FlowFn,
    ref: np.ndarray,
    tar: np.ndarray,
    tile_px: int = 256,
    stride_px: int = 192,
    batch_size: int = 16,
) -> np.ndarray:
    """Estimate a dense flow of a large image pair on overlapping, blended tiles.

    Parameters
    ----------
    flow_fn : FlowFn
        Tile estimator, for example a :class:`TorchFlowPredictor`.
    ref, tar : np.ndarray
        Reference and deformed images, same 2-D shape, gray values in 0-255.
    tile_px : int
        Tile side in px (use the model's training size).
    stride_px : int
        Distance between tile origins in px; ``tile_px - stride_px`` is the overlap.
    batch_size : int
        Tiles per call of ``flow_fn``.

    Returns
    -------
    np.ndarray
        Output of shape (C, rows, columns), float32: flow (u, v) in px in channels 0 and 1, then
        any further channels of ``flow_fn``, all blended linearly.
    """
    if ref.shape != tar.shape or ref.ndim != 2:
        raise ValueError(f"ref and tar must be 2-D with equal shape, got {ref.shape}, {tar.shape}.")
    rows = tile_starts(ref.shape[0], tile_px, stride_px)
    cols = tile_starts(ref.shape[1], tile_px, stride_px)
    origins = [(r, c) for r in rows for c in cols]
    window = tile_window(tile_px)

    acc = None
    weight = np.zeros(ref.shape, dtype=np.float64)
    ref32 = ref.astype(np.float32, copy=False)
    tar32 = tar.astype(np.float32, copy=False)
    for i in range(0, len(origins), batch_size):
        batch = origins[i : i + batch_size]
        r_tiles = np.stack([ref32[r : r + tile_px, c : c + tile_px] for r, c in batch])[:, None]
        t_tiles = np.stack([tar32[r : r + tile_px, c : c + tile_px] for r, c in batch])[:, None]
        flows = np.asarray(flow_fn(r_tiles, t_tiles))
        if acc is None and flows.ndim == 4 and flows.shape[1] >= 2:
            acc = np.zeros((flows.shape[1], *ref.shape), dtype=np.float64)
        if acc is None or flows.shape != (len(batch), acc.shape[0], tile_px, tile_px):
            raise ValueError(
                f"Tile estimator returned shape {flows.shape}, expected ({len(batch)}, C >= 2, "
                f"{tile_px}, {tile_px}) with the same C for every batch."
            )
        for (r, c), flow in zip(batch, flows, strict=True):
            acc[:, r : r + tile_px, c : c + tile_px] += flow * window
            weight[r : r + tile_px, c : c + tile_px] += window
    return (acc / weight).astype(np.float32)


def rescale(img: np.ndarray, factor: float) -> np.ndarray:
    """Downsample an image by ``factor`` with antialiasing (area-like averaging).

    Parameters
    ----------
    img : np.ndarray
        2-D image.
    factor : float
        Downsampling factor >= 1; the output has ``round(side / factor)`` px per side.

    Returns
    -------
    np.ndarray
        Rescaled image, float32. A copy in float32 if ``factor == 1``.
    """
    if factor < 1:
        raise ValueError(f"factor must be >= 1 (downsampling only), got {factor}.")
    x = torch.from_numpy(np.asarray(img, dtype=np.float32))[None, None]
    if factor == 1:
        return x[0, 0].numpy().copy()
    size = (round(img.shape[0] / factor), round(img.shape[1] / factor))
    y = F.interpolate(x, size=size, mode="bilinear", antialias=True, align_corners=False)
    return y[0, 0].numpy()


def upsample_flow(flow: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Resize a flow from a rescaled grid back to ``shape`` and scale its vectors accordingly.

    Parameters
    ----------
    flow : np.ndarray
        Output of the small grid, shape (C, h, w): flow (u, v) in px in channels 0 and 1, then
        optional further channels.
    shape : tuple of int
        Target (rows, columns).

    Returns
    -------
    np.ndarray
        Output on the target grid, shape (C, *shape), float32. Channels 0 and 1 are multiplied by
        the size ratio along columns and rows; further channels are resized but not scaled.
    """
    h, w = flow.shape[1:]
    if (h, w) == tuple(shape):
        return flow.astype(np.float32, copy=True)
    x = torch.from_numpy(np.asarray(flow, dtype=np.float32))[None]
    y = F.interpolate(x, size=tuple(shape), mode="bilinear", align_corners=False)[0].numpy()
    y[0] *= shape[1] / w
    y[1] *= shape[0] / h
    return y


def predict_field(
    flow_fn: FlowFn,
    ref: np.ndarray,
    tar: np.ndarray,
    scale: float = 1.0,
    tile_px: int = 256,
    stride_px: int = 192,
    batch_size: int = 16,
) -> np.ndarray:
    """Rescale an image pair, estimate the flow on tiles and return it on the original grid.

    Parameters
    ----------
    flow_fn : FlowFn
        Tile estimator.
    ref, tar : np.ndarray
        Reference and deformed images, same 2-D shape, gray values in 0-255.
    scale : float
        Downsampling factor >= 1 applied before inference (speckle dots ~2-4 px for DICTr, see
        :func:`rficlib.speckle.rescale_factor`).
    tile_px, stride_px, batch_size : int
        As in :func:`predict_tiled`.

    Returns
    -------
    np.ndarray
        Output of shape (C, rows, columns) on the original images, float32; flow (u, v) in px of
        the original images in channels 0 and 1 (see :func:`upsample_flow` for the others).
    """
    small = predict_tiled(
        flow_fn, rescale(ref, scale), rescale(tar, scale), tile_px, stride_px, batch_size
    )
    return upsample_flow(small, ref.shape)


class TorchFlowPredictor:
    """A torch network as a :data:`FlowFn`; subclasses implement :meth:`_forward`.

    Parameters
    ----------
    model : torch.nn.Module
        Network in eval mode on ``device``.
    device : torch.device
        Device of the network.
    use_cudnn : bool
        Run with cuDNN. If cuDNN rejects an operation (``CUDNN_STATUS_NOT_SUPPORTED``, seen with
        PyTorch 2.15 + CUDA 13.2 on an H100), the predictor warns once and continues without
        cuDNN, using PyTorch's native CUDA kernels; ``use_cudnn`` is then ``False``.
        The likely cause is a batch so large that one tensor exceeds 2^31 values.

    Attributes
    ----------
    name : str
        Model family, used in messages.
    channels : tuple of str
        Names of the output channels; the first two are ``("u_px", "v_px")``.
    multiple_px, min_tile_px : int
        Tile sides must be multiples of ``multiple_px`` and at least ``min_tile_px``.
    default_tile_px, default_stride_px, default_batch_size : int
        Tiling used when the caller does not choose.
    provenance : dict
        Checkpoint, checksum, code version and options, filled in by the loader.
    """

    name = "network"
    channels: tuple[str, ...] = ("u_px", "v_px")
    multiple_px = 1
    min_tile_px = 1
    default_tile_px = 256
    default_stride_px = 192
    default_batch_size = 16

    def __init__(self, model: torch.nn.Module, device: torch.device, use_cudnn: bool = True):
        self.model = model
        self.device = device
        self.use_cudnn = use_cudnn
        self.provenance: dict[str, Any] = {}

    @property
    def num_parameters(self) -> int:
        """Number of network parameters."""
        return sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def __call__(self, ref: np.ndarray, tar: np.ndarray) -> np.ndarray:
        """Run the network on a batch of tiles.

        Parameters
        ----------
        ref, tar : np.ndarray
            Reference and deformed tiles, shape (B, 1, H, W), gray values in 0-255.

        Returns
        -------
        np.ndarray
            Shape (B, len(channels), H, W), float32; channel 0 is u (columns), 1 is v (rows).
        """
        r = torch.as_tensor(ref, dtype=torch.float32, device=self.device).contiguous()
        t = torch.as_tensor(tar, dtype=torch.float32, device=self.device).contiguous()
        if self.use_cudnn:
            try:
                return self._forward(r, t).float().cpu().numpy()
            except RuntimeError as err:
                if "CUDNN_STATUS_NOT_SUPPORTED" not in str(err):
                    raise
                warnings.warn(
                    f"cuDNN rejected an operation in {self.name} ("
                    + str(err).splitlines()[0]
                    + "); continuing without cuDNN.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self.use_cudnn = False
        with torch.backends.cudnn.flags(enabled=False):
            return self._forward(r, t).float().cpu().numpy()

    def _forward(self, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Map float32 tiles (B, 1, H, W) in 0-255 on ``device`` to (B, C, H, W)."""
        raise NotImplementedError
