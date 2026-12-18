"""Stage 0: how reliable are the raw images? Image quality and observability, block by block.

Runs on the raw pair before artefact removal and before the preprocessing agent. It only reads:
no filtering, no registration, no influence on any later stage.

- **Quality**: intensity, contrast, pixels near the ends of the gray scale, three noise proxies.
- **Observability**: is there enough texture to see a displacement, and in every direction? Per
  block, the structure tensor (mean outer product of the intensity gradients) is computed. Its
  smaller eigenvalue ``lambda_min`` is the texture along the weakest direction; a block with
  ``lambda_min`` near 0 cannot show motion along that direction (aperture problem).

Both images are analysed on their own pixel grid. Blocks at the same place do not show the same
material, because the current image is displaced.

These are diagnostics, not calibrated uncertainties: without repeated images of one state the
noise cannot be separated from fine texture, and the thresholds are exploratory. Blocks of the
reference count as "low texture" below a quantile of the reference itself, so their share in the
reference is fixed by the settings; only the share in the current image is a result. Noise has
gradients too and adds about ``sigma**2 / 2`` to ``lambda_min``, so images of different noise
cannot be compared by ``lambda_min`` alone.

Based on the stand-alone module ``uq_input`` 1.0.0 (``knowledge/notes/raw-image-uq.md``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rficlib.prep.artefacts import is_corrected
from rficlib.prep.data import ImagePair, ImageRecord, IntensityMapping, jsonable

Record = dict[str, Any]
Maps = dict[str, np.ndarray]

ROLES = ("ref", "cur")
SEM_TAG = 34118
"""TIFF tag in which Zeiss SEMs store the acquisition settings."""
SEM_KEYS = (
    "ap_image_pixel_size",
    "ap_width",
    "ap_height",
    "ap_mag",
    "ap_brightness",
    "ap_contrast",
    "ap_wd",
    "ap_date",
    "ap_time",
    "ap_frame_time",
    "dp_noise_reduction",
)
NOTES = (
    "No repeated images of one state: the noise values are proxies and can share a bias.",
    "Cracks, occlusions, periodic seams and repeating patterns are not detected here.",
    "The thresholds are exploratory, not acceptance criteria.",
)


@dataclass
class RawUQConfig:
    """Settings of the raw image analysis.

    Attributes
    ----------
    enabled : bool
        ``False`` skips the stage.
    block_px : int
        Side of the square blocks in px.
    dark_gl8, bright_gl8 : float
        Pixels at or beyond these values are near the ends of the gray scale. Given on the 8-bit
        scale and converted to the nominal range of the images.
    near_limit_fraction : float
        Share of such pixels from which a block is flagged.
    texture_quantile : float
        Quantile of ``lambda_min`` in the reference used as low-texture threshold for both images.
    low_coarse_quantile : float
        Share of the blocks with the least coarse structure from which the noise is read.
    border_px : int
        Blocks closer to the image border are flagged.
    pca_patch_px, pca_max_patches : int
        Patch side and number of patches of the PCA noise proxy.
    seed : int
        Seed of the patch selection.
    """

    enabled: bool = True
    block_px: int = 32
    dark_gl8: float = 20.0
    bright_gl8: float = 250.0
    near_limit_fraction: float = 0.01
    texture_quantile: float = 0.10
    low_coarse_quantile: float = 0.20
    border_px: int = 32
    pca_patch_px: int = 5
    pca_max_patches: int = 10000
    seed: int = 26

    def __post_init__(self) -> None:
        if self.block_px < 4 or self.border_px < 0 or self.seed < 0:
            raise ValueError("raw_uq needs block_px >= 4, border_px >= 0 and seed >= 0.")
        if not 0 <= self.dark_gl8 < self.bright_gl8 <= 255:
            raise ValueError("raw_uq needs 0 <= dark_gl8 < bright_gl8 <= 255.")
        shares = (self.near_limit_fraction, self.texture_quantile, self.low_coarse_quantile)
        if not all(0 < v < 1 for v in shares):
            raise ValueError("the quantiles and fractions of raw_uq must lie between 0 and 1.")
        if self.pca_patch_px < 3 or self.pca_max_patches < 2 * self.pca_patch_px**2:
            raise ValueError("raw_uq needs pca_patch_px >= 3 and more PCA patches.")


# --------------------------------------------------------------------------------------------
# One image
# --------------------------------------------------------------------------------------------


def _mad_sigma(a: np.ndarray) -> float:
    return float(np.median(np.abs(a - np.median(a))) / 0.67448975)


def _plane_residual(b: np.ndarray) -> float:
    """Standard deviation around a fitted plane, n - 3 degrees of freedom."""
    yy = np.arange(b.shape[0], dtype=float)
    xx = np.arange(b.shape[1], dtype=float)
    yy -= yy.mean()
    xx -= xx.mean()
    r = b - b.mean()
    r = r - (np.mean(b * xx) / np.mean(xx**2)) * xx
    r = r - (np.mean(b * yy[:, None]) / np.mean(yy**2)) * yy[:, None]
    return float(np.sqrt(np.sum(r * r) / (b.size - 3)))


def block_maps(img: np.ndarray, cfg: RawUQConfig, dark_gl: float, bright_gl: float) -> Maps:
    """Measurements per block of one image.

    Parameters
    ----------
    img : np.ndarray
        2-D image in stored gray levels.
    cfg : RawUQConfig
        Settings.
    dark_gl, bright_gl : float
        Limits in stored gray levels.

    Returns
    -------
    dict of np.ndarray
        Arrays (block rows, block columns), NaN where a block is too small for a value, and the
        block edges ``x_edges``, ``y_edges`` in px (upper ends exclusive). ``lambda_min`` and
        ``lambda_max`` in GL²/px², ``direction_ratio`` is their quotient (1: equal texture in all
        directions, 0: lines).
    """
    f = np.asarray(img, dtype=np.float32)
    h, w = f.shape
    gy, gx = np.gradient(f)
    size = cfg.block_px
    xe = np.r_[np.arange(0, w, size), w]
    ye = np.r_[np.arange(0, h, size), h]
    names = (
        "n mean contrast gradient_rms lambda_min lambda_max direction_ratio haar_noise "
        "coarse_sd plane_residual dark_fraction bright_fraction border"
    ).split()
    maps = {k: np.full((len(ye) - 1, len(xe) - 1), np.nan) for k in names}
    for i, (y0, y1) in enumerate(zip(ye[:-1], ye[1:], strict=True)):
        for j, (x0, x1) in enumerate(zip(xe[:-1], xe[1:], strict=True)):
            b, bx, by = (a[y0:y1, x0:x1] for a in (f, gx, gy))
            jxx, jyy, jxy = np.mean(bx * bx), np.mean(by * by), np.mean(bx * by)
            trace = jxx + jyy
            delta = np.sqrt((jxx - jyy) ** 2 + 4 * jxy * jxy)
            lo, hi = max(0, (trace - delta) / 2), (trace + delta) / 2
            # 2 x 2 Haar transform: diagonal detail (noise) and local mean (coarse structure)
            z = b[: b.shape[0] // 2 * 2, : b.shape[1] // 2 * 2]
            p, q, r, s = z[::2, ::2], z[::2, 1::2], z[1::2, ::2], z[1::2, 1::2]
            detail, coarse = (p - q - r + s) / 2, (p + q + r + s) / 4
            enough = detail.size >= 4
            values = (
                b.size,
                b.mean(),
                b.std(),
                np.sqrt(trace),
                lo,
                hi,
                lo / max(hi, 1e-12),
                _mad_sigma(detail) if enough else np.nan,
                coarse.std() if enough else np.nan,
                _plane_residual(b) if min(b.shape) >= 4 else np.nan,
                np.mean(b <= dark_gl),
                np.mean(b >= bright_gl),
                x0 < cfg.border_px
                or y0 < cfg.border_px
                or x1 > w - cfg.border_px
                or y1 > h - cfg.border_px,
            )
            for k, v in zip(names, values, strict=True):
                maps[k][i, j] = v
    return {**maps, "x_edges": xe, "y_edges": ye}


def pca_noise(img: np.ndarray, cfg: RawUQConfig) -> tuple[float | None, int]:
    """Noise proxy from the least varying directions of small patches.

    Square root of the median of the lowest quarter of the covariance eigenvalues of
    non-overlapping patches without their mean. Too low for spatially correlated noise.

    Returns
    -------
    tuple
        Sigma in GL (``None`` if the image has too few patches) and the number of patches.
    """
    p = cfg.pca_patch_px
    nh, nw = img.shape[0] // p, img.shape[1] // p
    n, dim = nh * nw, p * p - 1
    if n < 2 * dim:
        return None, n
    rng = np.random.default_rng(cfg.seed)
    idx = rng.choice(n, size=min(n, cfg.pca_max_patches), replace=False)
    y, x = (idx // nw) * p, (idx % nw) * p
    rows = y[:, None, None] + np.arange(p)[None, :, None]
    cols = x[:, None, None] + np.arange(p)[None, None, :]
    patches = img[rows, cols].reshape(-1, p * p).astype(float)
    # orthonormal basis of all patches with zero mean
    basis = np.linalg.qr(np.column_stack([np.ones(p * p), np.eye(p * p)[:, :-1]]))[0][:, 1:]
    eig = np.linalg.eigvalsh(np.cov(patches @ basis, rowvar=False))
    return float(np.sqrt(max(0, np.median(eig[: max(1, dim // 4)])))), len(idx)


def _quartiles(values: np.ndarray) -> Record:
    v = values[np.isfinite(values)]
    if not v.size:
        return {"median": None, "q25": None, "q75": None, "n_blocks": 0}
    q25, q50, q75 = (float(np.quantile(v, q)) for q in (0.25, 0.5, 0.75))
    return {"median": q50, "q25": q25, "q75": q75, "n_blocks": int(v.size)}


def _metrics(
    img: np.ndarray, maps: Maps, cfg: RawUQConfig, intensity: IntensityMapping, cutoff: float
) -> Record:
    """Summary of one image; needs the flags in ``maps``."""

    def area_pct(name: str) -> float:
        return float(100 * np.average(maps[name], weights=maps["n"]))

    a = img.astype(np.float64)
    dark, bright = limits_gl(cfg, intensity)
    coarse = maps["coarse_sd"]
    flat = np.isfinite(coarse)
    if flat.any():
        flat &= coarse <= np.quantile(coarse[flat], cfg.low_coarse_quantile)
    pca, n_patches = pca_noise(img, cfg)
    haar = _quartiles(maps["haar_noise"][flat])
    return {
        "quality": {
            "mean_gl": float(a.mean()),
            "sd_gl": float(a.std()),
            "p01_gl": float(np.quantile(a, 0.01)),
            "p99_gl": float(np.quantile(a, 0.99)),
            "at_minimum_pct": float(100 * np.mean(a == intensity.nominal_min)),
            "at_maximum_pct": float(100 * np.mean(a == intensity.nominal_max)),
            "dark_pct": float(100 * np.mean(a <= dark)),
            "bright_pct": float(100 * np.mean(a >= bright)),
            "near_limit_area_pct": area_pct("near_limit"),
            "median_contrast_gl": float(np.median(maps["contrast"])),
            "noise_gl": {
                "haar": haar,
                "pca": {"estimate": pca, "n_patches": n_patches},
                "plane_residual": _quartiles(maps["plane_residual"][flat]),
            },
        },
        "observability": {
            "median_gradient_rms_gl_px": float(np.median(maps["gradient_rms"])),
            "median_lambda_min": float(np.median(maps["lambda_min"])),
            # central differences of white noise have the variance sigma^2 / 2
            "lambda_min_from_noise": None if haar["median"] is None else haar["median"] ** 2 / 2,
            "median_direction_ratio": float(np.median(maps["direction_ratio"])),
            "lambda_min_threshold": cutoff,
            "low_texture_area_pct": area_pct("low_texture"),
            "border_area_pct": area_pct("border"),
            "flagged_area_pct": area_pct("flag_any"),
        },
    }


def limits_gl(cfg: RawUQConfig, intensity: IntensityMapping) -> tuple[float, float]:
    """Dark and bright limit in stored gray levels."""
    lo, scale = intensity.nominal_min, intensity.span / 255
    return lo + cfg.dark_gl8 * scale, lo + cfg.bright_gl8 * scale


# --------------------------------------------------------------------------------------------
# Pair
# --------------------------------------------------------------------------------------------


def sem_metadata(record: ImageRecord) -> Record:
    """Acquisition settings a Zeiss SEM wrote into the TIFF file; empty if there are none."""
    path = record.path
    if path is None or Path(path).suffix.lower() not in (".tif", ".tiff"):
        return {}
    import tifffile

    with tifffile.TiffFile(path) as tif:
        tag = tif.pages[record.page or 0].tags.get(SEM_TAG)
        values = None if tag is None else tag.value
    if not isinstance(values, dict):
        return {}
    return {k: list(values[k]) for k in SEM_KEYS if k in values}


@dataclass
class RawUQ:
    """Quality and observability of a raw image pair.

    Attributes
    ----------
    settings : RawUQConfig
        Settings used.
    images : dict
        Per image (``ref``, ``cur``): ``file``, ``quality``, ``observability``.
    change_pct : dict
        Change of medians from reference to current image in percent.
    maps : dict
        Per image, see :func:`block_maps`, plus the flags ``low_texture``, ``near_limit`` and
        ``flag_any``.
    shape : tuple of int
        Analysed rows and columns (without data bar).
    notes : list of str
        Limits of the analysis and problems of these images.
    """

    settings: RawUQConfig
    images: dict[str, Record]
    change_pct: Record
    maps: dict[str, Maps]
    shape: tuple[int, int]
    notes: list[str] = field(default_factory=lambda: list(NOTES))

    def summary(self) -> Record:
        """The numbers worth repeating in other records (JSON-compatible)."""
        out: Record = {}
        for role, im in self.images.items():
            q, o = im["quality"], im["observability"]
            out[role] = {
                "noise_haar_gl": q["noise_gl"]["haar"]["median"],
                "noise_pca_gl": q["noise_gl"]["pca"]["estimate"],
                "median_contrast_gl": q["median_contrast_gl"],
                "near_limit_area_pct": q["near_limit_area_pct"],
                "median_lambda_min": o["median_lambda_min"],
                "lambda_min_from_noise": o["lambda_min_from_noise"],
                "low_texture_area_pct": o["low_texture_area_pct"],
            }
        out["note"] = "diagnostics of the raw images, not a displacement uncertainty"
        return jsonable(out)

    def to_dict(self) -> Record:
        """JSON-serialisable form without the maps."""
        return jsonable(
            {
                "kind": "rfic_raw_image_uq",
                "settings": asdict(self.settings),
                "shape": self.shape,
                "images": self.images,
                "change_pct": self.change_pct,
                "notes": self.notes,
            }
        )


def assess(pair: ImagePair, cfg: RawUQConfig | None = None) -> RawUQ:
    """Quality and observability of a raw image pair (nothing is modified).

    Parameters
    ----------
    pair : ImagePair
        Raw pair as loaded, without data bar. A mask of the pair is not used: the whole image is
        analysed.
    cfg : RawUQConfig, optional
        Settings (``enabled`` is not evaluated here).

    Returns
    -------
    RawUQ
        Numbers and block maps of both images.

    Raises
    ------
    ValueError
        If artefacts were removed from the pair, because it is not raw any more.
    """
    if is_corrected(pair):
        raise ValueError("the pair was corrected for artefacts; assess the raw pair.")
    cfg = cfg or RawUQConfig()
    dark, bright = limits_gl(cfg, pair.intensity)
    images: dict[str, Record] = {}
    maps: dict[str, Maps] = {}
    notes = list(NOTES)
    cutoff = 0.0
    for role, img, rec in (
        ("ref", pair.ref, pair.ref_record),
        ("cur", pair.cur, pair.cur_record),
    ):
        m = block_maps(img, cfg, dark, bright)
        if role == "ref":
            cutoff = float(np.quantile(m["lambda_min"], cfg.texture_quantile))
        m["low_texture"] = (m["lambda_min"] < cutoff) | (m["lambda_min"] <= 0)
        m["near_limit"] = (m["dark_fraction"] >= cfg.near_limit_fraction) | (
            m["bright_fraction"] >= cfg.near_limit_fraction
        )
        m["border"] = m["border"].astype(bool)
        m["flag_any"] = m["low_texture"] | m["near_limit"] | m["border"]
        maps[role] = m
        info = {"name": rec.identifier, "sha256": rec.sha256, "sem": sem_metadata(rec)}
        images[role] = {"file": info, **_metrics(img, m, cfg, pair.intensity, cutoff)}
        if rec.n_invalid:
            notes.append(
                f"{rec.identifier}: {rec.n_invalid} invalid pixels were replaced by the median "
                "when loading and are analysed as such."
            )

    def change(section: str, key: str) -> float | None:
        a, b = (images[r][section][key] for r in ROLES)
        return 100 * (b / a - 1) if a else None

    changes = {
        "mean": change("quality", "mean_gl"),
        "contrast": change("quality", "median_contrast_gl"),
        "gradient_rms": change("observability", "median_gradient_rms_gl_px"),
        "lambda_min": change("observability", "median_lambda_min"),
    }
    return RawUQ(cfg, images, changes, maps, pair.shape, notes)
