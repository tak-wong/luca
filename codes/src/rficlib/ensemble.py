"""Black-box ensemble of pretrained displacement-field estimators.

:func:`run_ensemble` (or an :class:`Ensemble` reused for many pairs) runs several pretrained
networks on one image pair and returns a :class:`FieldSet`: one displacement field per member on
the full reference grid, per-member uncertainty channels where a model provides them, and the
settings needed to reproduce every field. Combining the members (uncertainty quantification) is
done downstream.

For every member alike:

1. validate the pair: 2-D, same shape, finite, gray values in 0-255 (no per-image rescaling);
2. remove the global integer shift (phase correlation) and crop both images to their overlap,
   because the networks are accurate for small displacements only;
3. downsample by the member's scale (``"auto"``: speckle dots to ``target_dot_px``), run the
   network on overlapping tiles, upsample, and add the integer shift back;
4. paste the result into the reference grid; pixels outside the overlap are NaN.

Not done here (preprocessing): denoising, ROI or crack masks, intensity windowing.

Conventions: ``ref(x, y) ~ tar(x + u, y + v)``; u along columns, v along rows, in px of the
reference image.
"""

import copy
import hashlib
import json
import platform
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

import rficlib
from rficlib.align import estimate_shift_px, overlap_crops
from rficlib.device import pick_device
from rficlib.dictr import load_dictr
from rficlib.paths import REPO_ROOT, data_root
from rficlib.raft import load_raft
from rficlib.searaft import load_searaft
from rficlib.speckle import rescale_factor, speckle_size_px
from rficlib.thirdparty import git_commit
from rficlib.tiling import TorchFlowPredictor, fit_tile_px, predict_field, tile_starts

Family = Literal["dictr", "raft", "searaft"]

FORMAT = "rficlib.FieldSet"
FORMAT_VERSION = 1
CONVENTION = (
    "ref(x, y) ~ tar(x + u, y + v); u along columns, v along rows; px of the reference grid; "
    "NaN outside the overlap left by the global integer shift; no ROI applied"
)
MIN_PEAK = 0.02
"""Phase-correlation peaks below this trigger a warning (noise-only peaks are ~0.01 or lower)."""
CPU_BATCH_SIZE = 1
"""Largest batch on the CPU. Batches do not change the fields, but a full image in GPU batches
needed more than 31 GB of main memory."""


@dataclass(frozen=True)
class MemberSpec:
    """How one ensemble member is run.

    Attributes
    ----------
    name : str
        Unique member name.
    family : {"dictr", "raft", "searaft"}
        Model family, a key of :data:`LOADERS`.
    key : str
        Checkpoint key within the family (for example ``"v2s"``).
    scale : float or "auto"
        Downsampling factor >= 1 before inference; ``"auto"`` brings the measured speckle dot
        size of the reference to ``target_dot_px``.
    target_dot_px : float
        Dot diameter in px after downsampling, used with ``scale="auto"``.
    tile_px, stride_px, batch_size : int, optional
        Tiling; default from the model. On the CPU, batches have at most
        :data:`CPU_BATCH_SIZE` tiles.
    """

    name: str
    family: Family
    key: str
    scale: float | Literal["auto"] = 1.0
    target_dot_px: float = 3.0
    tile_px: int | None = None
    stride_px: int | None = None
    batch_size: int | None = None


MEMBERS: dict[str, MemberSpec] = {
    s.name: s
    for s in (
        MemberSpec("dictr-v2s", "dictr", "v2s", "auto"),
        MemberSpec("dictr-v2u", "dictr", "v2u", "auto"),
        MemberSpec("dictr-v2u-smooth", "dictr", "v2u-smooth", "auto"),
        MemberSpec("dictr-v2u-nomrdgc", "dictr", "v2u-nomrdgc", "auto"),
        MemberSpec("dictr-v1", "dictr", "v1", "auto", batch_size=16),
        MemberSpec("raft-large", "raft", "large"),
        MemberSpec("raft-large-ct", "raft", "large-ct"),
        MemberSpec("raft-small", "raft", "small"),
        *(
            MemberSpec(f"searaft-{name}-{size.lower()}", "searaft", f"{name}-{size}")
            for name in ("spring", "sintel", "kitti")
            for size in ("S", "M", "L")
        ),
    )
}
"""Registered members. RAFT-family scales are 1.0 until a scale sweep on staged weights."""

DEFAULT_MEMBERS: tuple[str, ...] = (
    "dictr-v2s",
    "dictr-v2u",
    "dictr-v2u-smooth",
    "dictr-v1",
    "raft-large",
    "searaft-spring-m",
)

LOADERS: dict[str, Callable[[str, torch.device], TorchFlowPredictor]] = {
    "dictr": lambda key, device: load_dictr(key, device=device),
    "raft": lambda key, device: load_raft(key, device=device),
    "searaft": lambda key, device: load_searaft(key, device=device),
}
"""Family -> loader ``(key, device) -> predictor``; raises ``FileNotFoundError`` if unstaged."""


@dataclass(frozen=True)
class Prealign:
    """Global integer pre-alignment shared by all members.

    Attributes
    ----------
    shift_px : tuple of int
        (dx, dy) removed before inference and added back to every field.
    peak : float or None
        Phase-correlation peak height; ``None`` if the shift was given by the caller.
    origin_px : tuple of int
        (row, column) of the overlap in the reference image.
    overlap_shape : tuple of int
        (rows, columns) of the overlap.
    dot_size_px : float or None
        Speckle dot diameter of the reference overlap; ``None`` if no member used ``"auto"``.
    runtime_ms : float
        Time for validation, shift estimate, cropping and dot size.
    """

    shift_px: tuple[int, int]
    peak: float | None
    origin_px: tuple[int, int]
    overlap_shape: tuple[int, int]
    dot_size_px: float | None
    runtime_ms: float


@dataclass(frozen=True)
class MemberInfo:
    """What was run for one member, in the order of the field arrays."""

    name: str
    family: str
    key: str
    label: str
    scale: float
    scale_mode: str  # "auto" or "fixed"
    target_dot_px: float | None
    tile_px: int
    stride_px: int
    batch_size: int
    n_tiles: int
    checkpoint: str  # relative to the data root where possible
    checkpoint_sha256: str
    code_commit: str | None
    num_parameters: int
    device: str
    cudnn_used: bool
    channels: list[str]
    sigma_definition: str | None
    confidence_definition: str | None
    options: dict[str, Any]
    load_ms: float
    runtime_ms: float


@dataclass
class FieldSet:
    """Displacement fields of all ensemble members for one image pair.

    Attributes
    ----------
    u_px, v_px : np.ndarray
        Displacement along columns and rows, shape (M, rows, columns), float32, on the reference
        grid; NaN outside the overlap.
    sigma_px : np.ndarray
        Isotropic standard deviation per flow component, same shape; NaN for members without one.
    confidence : np.ndarray
        Confidence in [0, 1], same shape; NaN for members without one.
    members : list of MemberInfo
        One entry per member, in the order of axis 0.
    prealign : Prealign
        Shared integer pre-alignment.
    metadata : dict
        Format, convention, skipped members, inputs, environment and total runtime.
    """

    u_px: np.ndarray
    v_px: np.ndarray
    sigma_px: np.ndarray
    confidence: np.ndarray
    members: list[MemberInfo]
    prealign: Prealign
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def names(self) -> list[str]:
        """Member names in the order of axis 0."""
        return [m.name for m in self.members]

    @property
    def shape(self) -> tuple[int, int]:
        """(rows, columns) of the reference grid."""
        return self.u_px.shape[1:]

    def member(self, name: str) -> dict[str, np.ndarray]:
        """Arrays of one member: ``u_px``, ``v_px``, ``sigma_px``, ``confidence``."""
        i = self.names.index(name)
        return {
            "u_px": self.u_px[i],
            "v_px": self.v_px[i],
            "sigma_px": self.sigma_px[i],
            "confidence": self.confidence[i],
        }

    def describe(self) -> dict[str, Any]:
        """All metadata as a JSON-compatible dict (stored in the ``metadata`` key on disk)."""
        return json.loads(
            json.dumps(
                {
                    **self.metadata,
                    "members": [asdict(m) for m in self.members],
                    "prealign": asdict(self.prealign),
                }
            )
        )

    def save(self, path: Path) -> Path:
        """Write a compressed ``.npz`` file that loads without pickle.

        Keys: ``u_px``, ``v_px``, ``sigma_px``, ``confidence`` and ``metadata`` (a 0-d string
        holding the JSON from :meth:`describe`). Returns the path written.
        """
        path = Path(path).with_suffix(".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            u_px=self.u_px,
            v_px=self.v_px,
            sigma_px=self.sigma_px,
            confidence=self.confidence,
            metadata=np.array(json.dumps(self.describe())),
        )
        return path

    @classmethod
    def load(cls, path: Path) -> "FieldSet":
        """Read a file written by :meth:`save`."""
        with np.load(Path(path), allow_pickle=False) as npz:
            meta = json.loads(npz["metadata"].item())
            arrays = {k: npz[k] for k in ("u_px", "v_px", "sigma_px", "confidence")}
        if meta.get("format") != FORMAT or meta.get("format_version", 0) > FORMAT_VERSION:
            raise ValueError(f"{path} is not a {FORMAT} version <= {FORMAT_VERSION}.")
        members = [MemberInfo(**m) for m in meta.pop("members")]
        pre = meta.pop("prealign")
        prealign = Prealign(
            shift_px=tuple(pre["shift_px"]),
            peak=pre["peak"],
            origin_px=tuple(pre["origin_px"]),
            overlap_shape=tuple(pre["overlap_shape"]),
            dot_size_px=pre["dot_size_px"],
            runtime_ms=pre["runtime_ms"],
        )
        return cls(**arrays, members=members, prealign=prealign, metadata=meta)


def validate_pair(
    ref: np.ndarray, tar: np.ndarray, tolerance_gl: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Check an image pair and return float32 copies.

    Parameters
    ----------
    ref, tar : np.ndarray
        Reference and deformed image, 2-D, same shape, real numbers in 0-255.
    tolerance_gl : float
        Values at most this far outside 0-255 (for example after denoising) are clipped with a
        warning; values further outside raise.

    Returns
    -------
    tuple of np.ndarray
        ``ref`` and ``tar`` as float32, clipped to 0-255.

    Raises
    ------
    ValueError
        If the shapes, dtypes or values are not acceptable.
    """
    ref, tar = np.asarray(ref), np.asarray(tar)
    if ref.ndim != 2 or ref.shape != tar.shape:
        raise ValueError(f"ref and tar must be 2-D with equal shape, got {ref.shape}, {tar.shape}.")
    out = []
    for name, img in (("ref", ref), ("tar", tar)):
        if not (np.issubdtype(img.dtype, np.integer) or np.issubdtype(img.dtype, np.floating)):
            raise ValueError(f"{name} must hold real numbers, got dtype {img.dtype}.")
        if not np.isfinite(img).all():
            raise ValueError(
                f"{name} contains NaN or inf; fill masked pixels before inference "
                "(masks are applied to the fields downstream)."
            )
        lo, hi = float(img.min()), float(img.max())
        if lo < -tolerance_gl or hi > 255 + tolerance_gl:
            raise ValueError(
                f"{name} has gray values {lo:g}..{hi:g}, outside 0-255; map the data with one "
                "fixed intensity window per series (preprocessing), never per image."
            )
        if lo < 0 or hi > 255:
            warnings.warn(f"{name}: clipping {lo:g}..{hi:g} to 0-255.", stacklevel=3)
        out.append(np.clip(img, 0, 255).astype(np.float32))
    return out[0], out[1]


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _relative_to_data_root(path: str) -> str:
    try:
        return str(Path(path).resolve().relative_to(data_root().resolve()))
    except (ValueError, NotADirectoryError):
        return str(path)


def _environment(device: torch.device) -> dict[str, Any]:
    def version(package: str) -> str | None:
        try:
            return metadata.version(package)
        except metadata.PackageNotFoundError:
            return None

    env = {
        "rficlib_version": rficlib.__version__,
        "rficlib_commit": git_commit(REPO_ROOT),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torchvision": version("torchvision"),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "host": platform.node(),
    }
    return env


@dataclass
class _Plan:
    scale: float
    tile_px: int
    stride_px: int
    batch_size: int
    n_tiles: int


class Ensemble:
    """Loaded ensemble members, reusable for many image pairs.

    All members are loaded when the ensemble is created, so missing weights are reported before
    any inference, and loading time is kept out of the per-pair runtime.

    Parameters
    ----------
    members : sequence of str or MemberSpec, optional
        Member names from :data:`MEMBERS` or custom specs; default :data:`DEFAULT_MEMBERS`.
    device : str or torch.device, optional
        Default :func:`rficlib.device.pick_device` (least occupied GPU, else CPU).
    missing : {"error", "skip"}
        What to do if a member's code or weights are not staged: raise one error listing all
        missing members, or warn and continue without them (recorded in the metadata).
        Checksum and strict-loading errors always raise.
    verbose : bool
        Print the device choice and one line per member.
    """

    def __init__(
        self,
        members: Sequence[str | MemberSpec] | None = None,
        device: str | torch.device | None = None,
        missing: Literal["error", "skip"] = "error",
        verbose: bool = True,
    ):
        if missing not in ("error", "skip"):
            raise ValueError(f"missing must be 'error' or 'skip', got {missing!r}.")
        specs = []
        for m in DEFAULT_MEMBERS if members is None else members:
            if isinstance(m, MemberSpec):
                specs.append(m)
            elif m in MEMBERS:
                specs.append(MEMBERS[m])
            else:
                raise KeyError(f"Unknown member {m!r}; registered: {', '.join(MEMBERS)}.")
        names = [s.name for s in specs]
        if len(set(names)) != len(names):
            raise ValueError(f"Member names must be unique, got {names}.")
        self.verbose = verbose
        self.device = pick_device(verbose) if device is None else torch.device(device)
        self.members: list[tuple[MemberSpec, TorchFlowPredictor, float]] = []
        self.skipped: list[dict[str, str]] = []

        loaded: dict[tuple[str, str], tuple[TorchFlowPredictor, float]] = {}
        unstaged = []
        for spec in specs:
            if (spec.family, spec.key) not in loaded:
                t0 = time.perf_counter()
                try:
                    predictor = LOADERS[spec.family](spec.key, self.device)
                except FileNotFoundError as err:
                    unstaged.append((spec.name, str(err)))
                    continue
                loaded[spec.family, spec.key] = predictor, 1e3 * (time.perf_counter() - t0)
            self.members.append((spec, *loaded[spec.family, spec.key]))
        if unstaged and missing == "error":
            lines = "\n".join(f"  {name}: {reason}" for name, reason in unstaged)
            raise FileNotFoundError(
                f"Code or weights missing for {len(unstaged)} member(s):\n{lines}\n"
                "Stage them (knowledge/notes/inference-ensemble.md) or pass missing='skip'."
            )
        for name, reason in unstaged:
            warnings.warn(f"Skipping member {name}: {reason}", RuntimeWarning, stacklevel=2)
            self.skipped.append({"name": name, "reason": reason})
        if not self.members:
            raise FileNotFoundError("No ensemble member could be loaded.")

    @property
    def names(self) -> list[str]:
        """Names of the loaded members."""
        return [spec.name for spec, _, _ in self.members]

    def subset(self, names: Sequence[str]) -> "Ensemble":
        """Ensemble of some of the loaded members, in the given order, sharing their weights."""
        unknown = set(names) - set(self.names)
        if unknown:
            raise KeyError(f"not loaded: {', '.join(sorted(unknown))}.")
        part = copy.copy(self)
        part.members = [self.members[self.names.index(n)] for n in names]
        return part

    def _plan(
        self, spec: MemberSpec, predictor: TorchFlowPredictor, shape: tuple[int, int], dot: float
    ) -> _Plan:
        scale = rescale_factor(dot, spec.target_dot_px) if spec.scale == "auto" else spec.scale
        small = (round(shape[0] / scale), round(shape[1] / scale))
        try:
            tile = fit_tile_px(
                small,
                spec.tile_px or predictor.default_tile_px,
                predictor.multiple_px,
                predictor.min_tile_px,
            )
        except ValueError as err:
            raise ValueError(f"Member {spec.name} at scale {scale:.2f}: {err}") from None
        default_stride = tile * predictor.default_stride_px // predictor.default_tile_px
        stride = min(spec.stride_px or max(1, default_stride), tile)
        n_tiles = len(tile_starts(small[0], tile, stride)) * len(
            tile_starts(small[1], tile, stride)
        )
        batch = spec.batch_size or predictor.default_batch_size
        if self.device.type == "cpu":
            batch = min(batch, CPU_BATCH_SIZE)
        return _Plan(float(scale), tile, stride, batch, n_tiles)

    def __call__(
        self,
        ref: np.ndarray,
        tar: np.ndarray,
        *,
        shift_px: tuple[int, int] | None = None,
        dot_size_px: float | None = None,
        inputs: Mapping[str, Any] | None = None,
        warmup: bool = True,
    ) -> FieldSet:
        """Run every member on one image pair.

        Parameters
        ----------
        ref, tar : np.ndarray
            Reference and deformed image, 2-D, same shape, gray values in 0-255.
        shift_px : tuple of int, optional
            Global integer shift (dx, dy) to remove instead of estimating it (for example the
            previous result in a series).
        dot_size_px : float, optional
            Speckle dot diameter for members with scale ``"auto"``, instead of measuring it on
            ``ref``.
        inputs : mapping, optional
            JSON-compatible description of the inputs (dataset, file names, crop), stored in the
            metadata.
        warmup : bool
            Run one tile per member before timing, so CUDA initialisation and the cuDNN fallback
            are not counted in ``runtime_ms``.

        Returns
        -------
        FieldSet
            Fields of all loaded members on the reference grid.
        """
        t0 = time.perf_counter()
        ref32, tar32 = validate_pair(ref, tar)
        if shift_px is None:
            dx, dy, peak = estimate_shift_px(ref32, tar32)
            if peak < MIN_PEAK:
                warnings.warn(
                    f"Phase-correlation peak {peak:.3f} is low; the integer shift ({dx}, {dy}) "
                    "may be wrong, which affects every member.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        else:
            (dx, dy), peak = (int(shift_px[0]), int(shift_px[1])), None
        ref_c, tar_c, (row0, col0) = overlap_crops(ref32, tar32, dx, dy)
        h, w = ref_c.shape
        auto = any(spec.scale == "auto" for spec, _, _ in self.members)
        dot = None
        if auto:
            dot = speckle_size_px(ref_c) if dot_size_px is None else float(dot_size_px)
        plans = [self._plan(spec, pred, (h, w), dot) for spec, pred, _ in self.members]
        prealign = Prealign(
            (dx, dy), peak, (row0, col0), (h, w), dot, 1e3 * (time.perf_counter() - t0)
        )
        if self.verbose:
            peak_text = "given" if peak is None else f"peak {peak:.3f}"
            print(f"integer shift ({dx:+d}, {dy:+d}) px ({peak_text}), overlap {h} x {w} px")

        shape = (len(self.members), *ref32.shape)
        u, v = np.full(shape, np.nan, np.float32), np.full(shape, np.nan, np.float32)
        sigma, conf = np.full(shape, np.nan, np.float32), np.full(shape, np.nan, np.float32)
        rows, cols = slice(row0, row0 + h), slice(col0, col0 + w)
        infos = []
        for i, ((spec, pred, load_ms), plan) in enumerate(zip(self.members, plans, strict=True)):
            if warmup:
                tile = (None, None, slice(plan.tile_px), slice(plan.tile_px))
                pred(ref_c[tile], tar_c[tile])
            _synchronize(self.device)
            t1 = time.perf_counter()
            out = predict_field(
                pred, ref_c, tar_c, plan.scale, plan.tile_px, plan.stride_px, plan.batch_size
            )
            u[i, rows, cols] = out[0] + dx
            v[i, rows, cols] = out[1] + dy
            channels = list(pred.channels)
            if "var_px2" in channels:
                small = (round(h / plan.scale), round(w / plan.scale))
                var = np.clip(out[channels.index("var_px2")], 0, None)
                sigma[i, rows, cols] = np.sqrt(var * (h / small[0]) * (w / small[1]))
            if "confidence" in channels:
                conf[i, rows, cols] = np.clip(out[channels.index("confidence")], 0, 1)
            _synchronize(self.device)
            runtime_ms = 1e3 * (time.perf_counter() - t1)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            prov = pred.provenance
            infos.append(
                MemberInfo(
                    name=spec.name,
                    family=spec.family,
                    key=spec.key,
                    label=prov.get("label", spec.key),
                    scale=plan.scale,
                    scale_mode="auto" if spec.scale == "auto" else "fixed",
                    target_dot_px=spec.target_dot_px if spec.scale == "auto" else None,
                    tile_px=plan.tile_px,
                    stride_px=plan.stride_px,
                    batch_size=plan.batch_size,
                    n_tiles=plan.n_tiles,
                    checkpoint=_relative_to_data_root(prov.get("checkpoint", "")),
                    checkpoint_sha256=prov.get("checkpoint_sha256", ""),
                    code_commit=prov.get("code_commit"),
                    num_parameters=pred.num_parameters,
                    device=str(self.device),
                    cudnn_used=bool(pred.use_cudnn and self.device.type == "cuda"),
                    channels=channels,
                    sigma_definition=prov.get("sigma_definition"),
                    confidence_definition=prov.get("confidence_definition"),
                    options=prov.get("options", {}),
                    load_ms=load_ms,
                    runtime_ms=runtime_ms,
                )
            )
            if self.verbose:
                print(
                    f"{spec.name:<20} scale {plan.scale:4.2f}  {plan.n_tiles:4d} tiles of "
                    f"{plan.tile_px} px  {runtime_ms:9.0f} ms"
                )

        metadata = {
            "format": FORMAT,
            "format_version": FORMAT_VERSION,
            "convention": CONVENTION,
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "skipped": list(self.skipped),
            "runtime_ms_total": prealign.runtime_ms + sum(m.runtime_ms for m in infos),
            "inputs": {
                "ref_array_sha256": hashlib.sha256(ref32.tobytes()).hexdigest(),
                "tar_array_sha256": hashlib.sha256(tar32.tobytes()).hexdigest(),
                "input_dtype": str(np.asarray(ref).dtype),
                **dict(inputs or {}),
            },
            "environment": _environment(self.device),
        }
        return FieldSet(u, v, sigma, conf, infos, prealign, metadata)

    def reverse(self, ref: np.ndarray, tar: np.ndarray, forward: FieldSet) -> FieldSet:
        """Predict from the deformed image back to the reference, for a consistency check.

        Only the order of the images changes: the members get the same two crops and the same
        scale as in ``forward``, because the global shift is inverted and the speckle size is not
        measured again.

        Parameters
        ----------
        ref, tar : np.ndarray
            The images ``forward`` was computed from, in the same order.
        forward : FieldSet
            Result of calling this ensemble on ``(ref, tar)``.

        Returns
        -------
        FieldSet
            Displacements from ``tar`` to ``ref``, on the grid of ``tar``.
        """
        dx, dy = forward.prealign.shift_px
        return self(
            tar,
            ref,
            shift_px=(-dx, -dy),
            dot_size_px=forward.prealign.dot_size_px,
            inputs={"direction": "backward: 'ref' is the deformed image, 'tar' the reference"},
            warmup=False,
        )


def run_ensemble(
    ref: np.ndarray,
    tar: np.ndarray,
    members: Sequence[str | MemberSpec] | None = None,
    *,
    device: str | torch.device | None = None,
    missing: Literal["error", "skip"] = "error",
    shift_px: tuple[int, int] | None = None,
    inputs: Mapping[str, Any] | None = None,
    verbose: bool = True,
) -> FieldSet:
    """Load the ensemble and run it on one image pair (see :class:`Ensemble`).

    Parameters
    ----------
    ref, tar : np.ndarray
        Reference and deformed image, 2-D, same shape, gray values in 0-255.
    members : sequence of str or MemberSpec, optional
        Default :data:`DEFAULT_MEMBERS`.
    device, missing, verbose
        As in :class:`Ensemble`.
    shift_px, inputs
        As in :meth:`Ensemble.__call__`.

    Returns
    -------
    FieldSet
        One displacement field per member on the reference grid.
    """
    ensemble = Ensemble(members, device=device, missing=missing, verbose=verbose)
    return ensemble(ref, tar, shift_px=shift_px, inputs=inputs)
