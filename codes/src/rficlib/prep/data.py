"""Module A: loading, validation and standardisation of image pairs and sequences.

Coordinate convention (used throughout :mod:`rficlib.prep`)
-----------------------------------------------------------
- Arrays are indexed ``img[row, col]``; ``x`` is the column index and ``y`` the row index.
- Pixel centres lie at integer coordinates; the centre of the top-left pixel is (x, y) = (0, 0).
- A displacement ``(u, v)`` is given in px along (x, y) at reference-image positions
  (Lagrangian description) with ``ref(x, y) ≈ cur(x + u, y + v)``, as in :mod:`rficlib.fields`.

Intensity convention
--------------------
Images are converted to float32 **without rescaling**: a working value equals the stored value
(gray level, GL). The nominal range of the stored data (for example 0-255 for 8-bit data, or
0-4095 for 12-bit data in a 16-bit container) is recorded in an :class:`IntensityMapping` that is
shared by all images of a pair or sequence. Intensities are therefore never autoscaled per image;
operators that need a normalised range (for example CLAHE or TV-L1 optical flow) use the shared
mapping, so relative intensities between reference and current image are preserved.

Original files are only read, never written.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

PathLike = str | Path
ImageSource = PathLike | np.ndarray

SATURATION_WARN_FRACTION = 1e-3
"""Fraction of pixels at the nominal minimum or maximum above which a warning is issued."""

_TIFF_SUFFIXES = {".tif", ".tiff"}
_NUMPY_SUFFIXES = {".npy"}


class ImageFormatError(ValueError):
    """Raised for unsupported or inconsistent image data."""


@dataclass(frozen=True)
class IntensityMapping:
    """Nominal intensity range shared by all images of a pair or sequence.

    Working values equal stored values; this record only documents the range, so that
    operators needing a normalised scale use the same mapping for every image.

    Attributes
    ----------
    stored_dtype : str
        NumPy dtype name of the stored data (for example ``"uint8"``).
    bit_depth : int or None
        Nominal bit depth (8, 10, 12, 14, 16), ``None`` for floating-point data.
    nominal_min, nominal_max : float
        Range of representable (or declared) values in gray levels.
    source : str
        How the range was determined: ``"dtype"``, ``"declared"``, ``"inferred"`` (12-bit data in
        a 16-bit container, from the maximum of all images) or ``"data"`` (float data).
    """

    stored_dtype: str
    bit_depth: int | None
    nominal_min: float
    nominal_max: float
    source: str = "dtype"

    @property
    def span(self) -> float:
        """``nominal_max - nominal_min`` (at least a tiny positive number)."""
        return max(float(self.nominal_max - self.nominal_min), 1e-12)

    def normalized(self, img: np.ndarray) -> np.ndarray:
        """Map gray levels linearly to the unit interval of the nominal range (no clipping)."""
        return ((np.asarray(img, dtype=np.float32) - self.nominal_min) / self.span).astype(
            np.float32
        )

    def from_normalized(self, img01: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`normalized`."""
        return (np.asarray(img01, dtype=np.float32) * self.span + self.nominal_min).astype(
            np.float32
        )

    def to_8bit_scale(self, img: np.ndarray) -> np.ndarray:
        """Map the nominal range linearly to 0-255 (for backends such as DICTr); no clipping."""
        return 255.0 * self.normalized(img)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation."""
        return {
            "stored_dtype": self.stored_dtype,
            "bit_depth": self.bit_depth,
            "nominal_min": float(self.nominal_min),
            "nominal_max": float(self.nominal_max),
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> IntensityMapping:
        """Inverse of :meth:`to_dict`."""
        return cls(
            str(d["stored_dtype"]),
            None if d.get("bit_depth") is None else int(d["bit_depth"]),
            float(d["nominal_min"]),
            float(d["nominal_max"]),
            str(d.get("source", "dtype")),
        )


@dataclass
class ImageRecord:
    """Identity and basic properties of one original image (never modified).

    Attributes
    ----------
    identifier : str
        File name, ``"array"`` or a user-provided identifier.
    path : str or None
        Absolute path of the source file.
    sha256 : str or None
        SHA-256 of the source file (``None`` for arrays).
    page : int or None
        Page of a multi-page TIFF.
    shape : tuple of int
        (rows, columns) after conversion to grayscale.
    stored_dtype : str
        Dtype of the stored data.
    stats : dict
        Minimum, maximum, mean, standard deviation, number of distinct values and fractions of
        pixels at the nominal limits (filled by :func:`load_pair` once the mapping is known).
    n_invalid : int
        Number of NaN or infinite pixels found (they are excluded via the mask).
    metadata : dict
        Format information and user metadata.
    warnings : list of str
        Problems found while loading.
    """

    identifier: str
    path: str | None
    sha256: str | None
    page: int | None
    shape: tuple[int, int]
    stored_dtype: str
    stats: dict[str, float] = field(default_factory=dict)
    n_invalid: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation."""
        return {
            "identifier": self.identifier,
            "path": self.path,
            "sha256": self.sha256,
            "page": self.page,
            "shape": list(self.shape),
            "stored_dtype": self.stored_dtype,
            "stats": {k: float(v) for k, v in self.stats.items()},
            "n_invalid": int(self.n_invalid),
            "metadata": _jsonable(self.metadata),
            "warnings": list(self.warnings),
        }


@dataclass
class ImagePair:
    """Reference and current image in working representation, with provenance.

    Attributes
    ----------
    ref, cur : np.ndarray
        float32 images of equal shape, values equal to the stored gray levels.
    mask : np.ndarray or None
        Boolean region of interest on the reference grid (``True`` = evaluate); invalid pixels
        found while loading are already excluded. ``None`` means the whole image.
    ref_record, cur_record : ImageRecord
        Provenance of the two original images.
    intensity : IntensityMapping
        Nominal range shared by both images.
    pixel_size_um : float or None
        Physical pixel size; ``None`` if unknown (results then stay in px).
    metadata : dict
        Acquisition and user metadata (modality, timestamps, force, ...).
    warnings : list of str
        Problems found while loading or validating.
    """

    ref: np.ndarray
    cur: np.ndarray
    mask: np.ndarray | None
    ref_record: ImageRecord
    cur_record: ImageRecord
    intensity: IntensityMapping
    pixel_size_um: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def shape(self) -> tuple[int, int]:
        """(rows, columns)."""
        return (int(self.ref.shape[0]), int(self.ref.shape[1]))

    def roi(self) -> np.ndarray:
        """Boolean ROI on the reference grid (all ``True`` if no mask is set)."""
        if self.mask is None:
            return np.ones(self.shape, dtype=bool)
        return self.mask

    def crop(self, rows: slice, cols: slice, label: str | None = None) -> ImagePair:
        """Return a pair cropped to the same window in both images.

        The crop origin is stored in ``metadata["crop_origin_xy"]`` (added to any earlier crop),
        so that coordinates can be related to the full original images.

        Parameters
        ----------
        rows, cols : slice
            Window in px (step must be 1).
        label : str, optional
            Text added to ``metadata["crops"]``.
        """
        r0, r1, rs = rows.indices(self.shape[0])
        c0, c1, cs = cols.indices(self.shape[1])
        if rs != 1 or cs != 1 or r1 <= r0 or c1 <= c0:
            raise ValueError("crop windows must be non-empty slices with step 1.")
        ox, oy = self.metadata.get("crop_origin_xy", (0, 0))
        meta = dict(self.metadata)
        meta["crop_origin_xy"] = (int(ox + c0), int(oy + r0))
        meta["crops"] = [*meta.get("crops", []), label or f"rows {r0}:{r1}, cols {c0}:{c1}"]
        return replace(
            self,
            ref=self.ref[r0:r1, c0:c1].copy(),
            cur=self.cur[r0:r1, c0:c1].copy(),
            mask=None if self.mask is None else self.mask[r0:r1, c0:c1].copy(),
            metadata=meta,
            warnings=list(self.warnings),
        )

    def center_crop(self, side_px: int) -> ImagePair:
        """Central square crop of at most ``side_px`` per side (see :meth:`crop`)."""
        h, w = min(side_px, self.shape[0]), min(side_px, self.shape[1])
        r0, c0 = (self.shape[0] - h) // 2, (self.shape[1] - w) // 2
        return self.crop(slice(r0, r0 + h), slice(c0, c0 + w), f"center {h}x{w}")

    def describe(self) -> dict[str, Any]:
        """JSON-serialisable description without pixel data."""
        return {
            "shape": list(self.shape),
            "ref": self.ref_record.to_dict(),
            "cur": self.cur_record.to_dict(),
            "intensity": self.intensity.to_dict(),
            "pixel_size_um": self.pixel_size_um,
            "mask_fraction": None if self.mask is None else float(self.mask.mean()),
            "metadata": _jsonable(self.metadata),
            "warnings": list(self.warnings),
            "coordinate_convention": COORDINATE_CONVENTION,
        }


COORDINATE_CONVENTION = (
    "img[row, col]; x = column, y = row; pixel centres at integer coordinates, (0, 0) = centre "
    "of the top-left pixel; displacement (u, v) in px on the reference grid with "
    "ref(x, y) ~ cur(x + u, y + v)."
)


@dataclass
class ImageSequence:
    """An image series with one shared intensity mapping.

    Frame 0 is the reference (unloaded state) unless stated otherwise.

    Attributes
    ----------
    frames : list of np.ndarray
        float32 frames of equal shape.
    records : list of ImageRecord
        Provenance per frame.
    intensity : IntensityMapping
        Shared nominal range.
    mask : np.ndarray or None
        ROI on the reference grid.
    pixel_size_um : float or None
        Pixel size.
    metadata : dict
        Series metadata.
    """

    frames: list[np.ndarray]
    records: list[ImageRecord]
    intensity: IntensityMapping
    mask: np.ndarray | None = None
    pixel_size_um: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.frames)

    def pair(self, index: int, mode: str = "reference", reference_index: int = 0) -> ImagePair:
        """Return the pair for frame ``index``.

        Parameters
        ----------
        index : int
            Current frame.
        mode : str
            ``"reference"``: frame ``reference_index`` vs ``index``; ``"incremental"``: frame
            ``index - 1`` vs ``index``.
        reference_index : int
            Reference frame for ``mode="reference"``.
        """
        if mode == "reference":
            i0 = reference_index
        elif mode == "incremental":
            if index < 1:
                raise ValueError("incremental mode needs index >= 1.")
            i0 = index - 1
        else:
            raise ValueError(f"mode must be 'reference' or 'incremental', got {mode!r}.")
        if i0 == index:
            raise ValueError("reference and current frame are identical.")
        return ImagePair(
            ref=self.frames[i0],
            cur=self.frames[index],
            mask=self.mask,
            ref_record=self.records[i0],
            cur_record=self.records[index],
            intensity=self.intensity,
            pixel_size_um=self.pixel_size_um,
            metadata={**self.metadata, "frames": (i0, index), "mode": mode},
        )

    def pairs(self, mode: str = "reference") -> Iterator[ImagePair]:
        """Iterate over all pairs (frames 1..n-1)."""
        for i in range(1, len(self)):
            yield self.pair(i, mode)


# --------------------------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------------------------


def sha256_file(path: PathLike, chunk_bytes: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def count_pages(path: PathLike) -> int:
    """Number of 2-D frames in an image file (pages of a TIFF, 1 for other formats)."""
    path = Path(path)
    if path.suffix.lower() in _TIFF_SUFFIXES:
        import tifffile

        with tifffile.TiffFile(path) as tif:
            return len(tif.pages)
    if path.suffix.lower() in _NUMPY_SUFFIXES:
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        return 1 if arr.ndim == 2 else int(arr.shape[0])
    return 1


def _to_gray(arr: np.ndarray, name: str) -> tuple[np.ndarray, list[str]]:
    """Reduce an array to 2-D grayscale; equal RGB channels become one channel."""
    notes: list[str] = []
    arr = np.asarray(arr)
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):
        rgb = arr[..., :3]
        if np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 0], rgb[..., 2]):
            arr = rgb[..., 0]
        else:
            notes.append(f"{name}: colour channels differ; converted to luminance (ITU-R 601).")
            arr = rgb.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ImageFormatError(f"{name}: expected a 2-D grayscale image, got shape {arr.shape}.")
    if arr.dtype.kind not in "uif":
        raise ImageFormatError(f"{name}: unsupported dtype {arr.dtype}.")
    return arr, notes


def read_image(path: PathLike, page: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Read one 2-D frame of an image file in its stored dtype.

    TIFF files (including multi-page, 8/16/32-bit and palette TIFFs) are read with
    ``tifffile``; palette indices are returned as gray values, as recorded on the ``example``
    data card. ``.npy`` files are read with NumPy (no pickles). Other formats (BMP, PNG, ...)
    use :func:`rficlib.io.load_gray`.

    Parameters
    ----------
    path : str or Path
        Image file.
    page : int, optional
        Page of a multi-page TIFF or index along the first axis of a 3-D ``.npy`` stack.

    Returns
    -------
    tuple
        ``(array, info)`` with the 2-D array and a dict with format information.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ImageFormatError
        If the content is not a supported grayscale image.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file {path} not found.")
    suffix = path.suffix.lower()
    info: dict[str, Any] = {"format": suffix.lstrip("."), "notes": []}
    if suffix in _TIFF_SUFFIXES:
        import tifffile

        with tifffile.TiffFile(path) as tif:
            n = len(tif.pages)
            idx = 0 if page is None else page
            if not 0 <= idx < n:
                raise ImageFormatError(f"{path.name}: page {idx} out of range (0..{n - 1}).")
            pg = tif.pages[idx]
            arr = pg.asarray()
            info.update(pages=n, photometric=str(pg.photometric), page=idx)
            if pg.colormap is not None:
                cmap = np.asarray(pg.colormap, dtype=np.float64)
                ramp = np.linspace(cmap.min(), cmap.max(), cmap.shape[1])
                off = np.flatnonzero(np.any(np.abs(cmap - ramp) > 0.5 * (ramp[1] - ramp[0]), 0))
                info["palette_off_ramp_entries"] = off.tolist()
                info["notes"].append(
                    "palette image: palette indices are used as gray values "
                    f"({off.size} palette entries differ from a gray ramp)."
                )
    elif suffix in _NUMPY_SUFFIXES:
        arr = np.load(path, allow_pickle=False)
        if arr.ndim == 3 and arr.shape[-1] not in (3, 4):
            idx = 0 if page is None else page
            info.update(pages=int(arr.shape[0]), page=idx)
            arr = arr[idx]
    else:
        from rficlib.io import load_gray

        if page not in (None, 0):
            raise ImageFormatError(f"{path.name}: format has a single page only.")
        arr = load_gray(path)
    arr, conversion_warnings = _to_gray(arr, path.name)
    info["warnings"] = conversion_warnings
    return arr, info


# --------------------------------------------------------------------------------------------
# Intensity mapping and validation
# --------------------------------------------------------------------------------------------


def infer_intensity(arrays: Sequence[np.ndarray], bit_depth: int | None = None) -> IntensityMapping:
    """Determine the nominal intensity range shared by a set of images.

    Parameters
    ----------
    arrays : sequence of np.ndarray
        Images in their stored dtype (all images of a pair or series).
    bit_depth : int, optional
        Declared bit depth (for example 12 for 12-bit data in 16-bit files). Overrides the
        inference for integer data.

    Returns
    -------
    IntensityMapping
        For unsigned integer data the range ``0 .. 2**bits - 1``. For 16-bit data without a
        declared depth, the smallest of 10/12/14/16 bits that contains the maximum of *all*
        images is used (``source="inferred"``), never a per-image range. For float data the
        combined minimum and maximum of all images (``source="data"``).
    """
    dtypes = {a.dtype for a in arrays}
    if len(dtypes) != 1:
        raise ImageFormatError(f"Images have different dtypes {sorted(map(str, dtypes))}.")
    dtype = dtypes.pop()
    if dtype.kind == "u":
        container = dtype.itemsize * 8
        if bit_depth is not None:
            if not 1 <= bit_depth <= container:
                raise ImageFormatError(f"bit_depth {bit_depth} invalid for {dtype}.")
            return IntensityMapping(str(dtype), bit_depth, 0.0, float(2**bit_depth - 1), "declared")
        if container == 8:
            return IntensityMapping(str(dtype), 8, 0.0, 255.0, "dtype")
        vmax = max(int(a.max()) for a in arrays)
        for bits in (10, 12, 14, container):
            if vmax <= 2**bits - 1:
                source = "dtype" if bits == container else "inferred"
                return IntensityMapping(str(dtype), bits, 0.0, float(2**bits - 1), source)
    if dtype.kind == "i":
        info = np.iinfo(dtype)
        return IntensityMapping(str(dtype), dtype.itemsize * 8, float(info.min), float(info.max))
    finite = [a[np.isfinite(a)] for a in arrays]
    lo = min(float(f.min()) for f in finite if f.size)
    hi = max(float(f.max()) for f in finite if f.size)
    return IntensityMapping(str(dtype), None, lo, hi if hi > lo else lo + 1.0, "data")


def image_stats(stored: np.ndarray, intensity: IntensityMapping) -> dict[str, float]:
    """Basic statistics of a stored image (finite pixels only).

    Returns
    -------
    dict
        ``min``, ``max``, ``mean``, ``std``, ``distinct_values``, ``frac_at_nominal_min``,
        ``frac_at_nominal_max`` (saturation / clipping indicators).
    """
    finite = stored[np.isfinite(stored)] if stored.dtype.kind == "f" else stored.ravel()
    if finite.size == 0:
        raise ImageFormatError("image has no finite pixels.")
    distinct = np.unique(finite).size if finite.dtype.kind in "ui" else np.unique(finite[::7]).size
    return {
        "min": float(finite.min()),
        "max": float(finite.max()),
        "mean": float(finite.mean()),
        "std": float(finite.std()),
        "distinct_values": float(distinct),
        "frac_at_nominal_min": float(np.mean(finite <= intensity.nominal_min)),
        "frac_at_nominal_max": float(np.mean(finite >= intensity.nominal_max)),
    }


def _prepare(
    stored: np.ndarray, record: ImageRecord, intensity: IntensityMapping
) -> tuple[np.ndarray, np.ndarray]:
    """Convert to float32, replace invalid pixels and fill the record; returns (image, valid)."""
    img = stored.astype(np.float32)
    valid = np.isfinite(img)
    record.n_invalid = int((~valid).sum())
    if record.n_invalid:
        fill = float(np.median(img[valid])) if valid.any() else 0.0
        img = np.where(valid, img, fill).astype(np.float32)
        record.warnings.append(
            f"{record.identifier}: {record.n_invalid} NaN/Inf pixels replaced by the median "
            f"({fill:g}) and excluded from the ROI mask."
        )
    record.stats = image_stats(stored, intensity)
    for side in ("min", "max"):
        frac = record.stats[f"frac_at_nominal_{side}"]
        if frac > SATURATION_WARN_FRACTION:
            record.warnings.append(
                f"{record.identifier}: {100 * frac:.2f} % of pixels at the nominal {side}imum "
                "(clipping or saturation); such regions carry no texture."
            )
    return img, valid


def _record_for(source: ImageSource, page: int | None, identifier: str | None) -> tuple:
    """Read ``source`` and create its ImageRecord (stats are filled later)."""
    if isinstance(source, np.ndarray):
        arr, notes = _to_gray(source, identifier or "array")
        rec = ImageRecord(identifier or "array", None, None, None, arr.shape, str(arr.dtype))
        rec.warnings.extend(notes)
        return arr, rec
    path = Path(source)
    arr, info = read_image(path, page)
    rec = ImageRecord(
        identifier or path.name,
        str(path.resolve()),
        sha256_file(path),
        info.get("page"),
        (int(arr.shape[0]), int(arr.shape[1])),
        str(arr.dtype),
        metadata={"format": info},
    )
    rec.warnings.extend(info.get("warnings", []))
    return arr, rec


def load_mask(source: ImageSource, shape: tuple[int, int]) -> np.ndarray:
    """Load an ROI mask: nonzero (or ``True``) pixels are valid.

    Parameters
    ----------
    source : str, Path or np.ndarray
        Mask image file or array.
    shape : tuple of int
        Expected (rows, columns).
    """
    arr = source if isinstance(source, np.ndarray) else read_image(Path(source))[0]
    mask = np.asarray(arr) != 0
    if mask.shape != tuple(shape):
        raise ImageFormatError(f"mask shape {mask.shape} does not match image shape {shape}.")
    return mask


def load_metadata(path: PathLike) -> dict[str, Any]:
    """Read acquisition metadata from a YAML or JSON side-car file."""
    path = Path(path)
    text = path.read_text()
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name}: metadata must be a mapping.")
    return data


def load_pair(
    ref: ImageSource,
    cur: ImageSource,
    *,
    mask: ImageSource | None = None,
    pixel_size_um: float | None = None,
    bit_depth: int | None = None,
    metadata: dict[str, Any] | None = None,
    ref_page: int | None = None,
    cur_page: int | None = None,
    ref_id: str | None = None,
    cur_id: str | None = None,
    exclude_rows_from: int | None = None,
) -> ImagePair:
    """Load and validate a reference/current image pair.

    Parameters
    ----------
    ref, cur : str, Path or np.ndarray
        Image files or arrays (2-D grayscale; equal-channel RGB is reduced to one channel).
    mask : str, Path or np.ndarray, optional
        ROI on the reference grid, nonzero = valid.
    pixel_size_um : float, optional
        Physical pixel size; a warning is recorded if missing.
    bit_depth : int, optional
        Declared bit depth for integer data (see :func:`infer_intensity`).
    metadata : dict, optional
        Additional metadata stored with the pair.
    ref_page, cur_page : int, optional
        Pages of multi-page files.
    ref_id, cur_id : str, optional
        Identifiers used in reports instead of the file names.
    exclude_rows_from : int, optional
        Crop both images to rows ``0 .. exclude_rows_from - 1`` (for burned-in data bars at the
        bottom, see :func:`rficlib.io.find_bottom_band`); the origin is unchanged.

    Returns
    -------
    ImagePair
        Validated pair; ``ref`` and ``cur`` are float32 copies with unchanged values.

    Raises
    ------
    ImageFormatError
        If the images are not 2-D, have different shapes or dtypes.
    """
    ref_arr, ref_rec = _record_for(ref, ref_page, ref_id)
    cur_arr, cur_rec = _record_for(cur, cur_page, cur_id)
    roi = None if mask is None else load_mask(mask, ref_arr.shape)
    if exclude_rows_from is not None:
        ref_arr, cur_arr = ref_arr[:exclude_rows_from], cur_arr[:exclude_rows_from]
        roi = None if roi is None else roi[:exclude_rows_from]
        for rec, arr in ((ref_rec, ref_arr), (cur_rec, cur_arr)):
            rec.metadata["rows_excluded_from"] = int(exclude_rows_from)
            rec.shape = (int(arr.shape[0]), int(arr.shape[1]))
    if ref_arr.shape != cur_arr.shape:
        raise ImageFormatError(
            f"Incompatible pair: reference {ref_arr.shape} vs current {cur_arr.shape}; crop both "
            "to the same field of view first."
        )
    if ref_arr.dtype != cur_arr.dtype:
        raise ImageFormatError(
            f"Incompatible pair: dtypes {ref_arr.dtype} vs {cur_arr.dtype}; convert both to one "
            "stored type with a documented mapping first."
        )
    intensity = infer_intensity([ref_arr, cur_arr], bit_depth)
    ref_img, ref_valid = _prepare(ref_arr, ref_rec, intensity)
    cur_img, cur_valid = _prepare(cur_arr, cur_rec, intensity)
    if not (ref_valid.all() and cur_valid.all()):
        roi = (np.ones(ref_img.shape, bool) if roi is None else roi) & ref_valid & cur_valid
    warn = [*ref_rec.warnings, *cur_rec.warnings]
    if intensity.source == "inferred":
        warn.append(
            f"bit depth inferred as {intensity.bit_depth} from the maximum of both images; "
            "declare bit_depth to record the acquisition setting."
        )
    if pixel_size_um is None:
        meta_px = (metadata or {}).get("pixel_size_um")
        pixel_size_um = None if meta_px is None else float(meta_px)
    if pixel_size_um is None:
        warn.append("pixel size unknown: displacements and lengths are reported in px only.")
    elif pixel_size_um <= 0:
        raise ValueError(f"pixel_size_um must be positive, got {pixel_size_um}.")
    return ImagePair(
        ref=ref_img,
        cur=cur_img,
        mask=roi,
        ref_record=ref_rec,
        cur_record=cur_rec,
        intensity=intensity,
        pixel_size_um=pixel_size_um,
        metadata=dict(metadata or {}),
        warnings=warn,
    )


def load_sequence(
    sources: PathLike | Sequence[ImageSource],
    *,
    mask: ImageSource | None = None,
    pixel_size_um: float | None = None,
    bit_depth: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> ImageSequence:
    """Load an image series from a multi-page file, a list of files or a list of arrays.

    Parameters
    ----------
    sources : str, Path or sequence
        Multi-page TIFF / 3-D ``.npy`` path, or a sequence of files or 2-D arrays in
        acquisition order (frame 0 = reference).
    mask, pixel_size_um, bit_depth, metadata
        As in :func:`load_pair`.

    Returns
    -------
    ImageSequence
        Frames as float32 with one shared intensity mapping.
    """
    if isinstance(sources, str | Path):
        n = count_pages(sources)
        items = [(sources, i) for i in range(n)]
    else:
        items = [(s, None) for s in sources]
    if len(items) < 2:
        raise ImageFormatError("a sequence needs at least two frames.")
    raw = [_record_for(src, page, None) for src, page in items]
    shapes = {a.shape for a, _ in raw}
    if len(shapes) != 1:
        raise ImageFormatError(f"frames have different shapes: {sorted(shapes)}.")
    intensity = infer_intensity([a for a, _ in raw], bit_depth)
    frames, records, valid_all = [], [], None
    for k, (arr, rec) in enumerate(raw):
        if rec.identifier == "array":
            rec.identifier = f"frame{k:04d}"
        img, valid = _prepare(arr, rec, intensity)
        frames.append(img)
        records.append(rec)
        valid_all = valid if valid_all is None else valid_all & valid
    roi = None if mask is None else load_mask(mask, frames[0].shape)
    if valid_all is not None and not valid_all.all():
        roi = (np.ones(frames[0].shape, bool) if roi is None else roi) & valid_all
    return ImageSequence(frames, records, intensity, roi, pixel_size_um, dict(metadata or {}))


def pair_from_arrays(
    ref: np.ndarray,
    cur: np.ndarray,
    mask: np.ndarray | None = None,
    intensity: IntensityMapping | None = None,
    **kwargs: Any,
) -> ImagePair:
    """Build a pair from arrays, optionally with a known intensity mapping.

    Convenience wrapper around :func:`load_pair` for synthetic data and tests. With an explicit
    ``intensity`` (for example from a synthetic generator) the mapping is not inferred.
    """
    pair = load_pair(ref, cur, mask=mask, **kwargs)
    if intensity is not None:
        pair = replace(pair, intensity=intensity)
    return pair


def _jsonable(obj: Any) -> Any:
    """Recursively convert NumPy scalars, arrays, tuples and paths for JSON output."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist() if obj.size <= 64 else f"<array shape={obj.shape} dtype={obj.dtype}>"
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


jsonable = _jsonable
