"""Rigid integer pre-alignment of image pairs.

Learned DIC models are accurate for small displacements only (DICTr v2 was tested up to ~12 px),
so a global integer shift is removed first and the network estimates the residual field.
"""

import numpy as np


def estimate_shift_px(
    ref: np.ndarray, tar: np.ndarray, max_side_px: int = 1024
) -> tuple[int, int, float]:
    """Estimate the global integer shift between two images by phase correlation.

    Parameters
    ----------
    ref, tar : np.ndarray
        2-D images, same shape. A central crop of at most ``max_side_px`` per side is used.
    max_side_px : int
        Maximum crop side in px.

    Returns
    -------
    tuple
        ``(dx_px, dy_px, peak)``: the shift such that ``tar(x) ~ ref(x - d)`` (the same sign as
        the displacement ``(u, v)``), and the phase-correlation peak height in (0, 1], a rough
        measure of how well the images match (noise-only peaks are ~0.01 or lower).
    """
    if ref.shape != tar.shape:
        raise ValueError(f"Shapes differ: {ref.shape} vs {tar.shape}.")
    rows, cols = ref.shape
    h, w = min(rows, max_side_px), min(cols, max_side_px)
    r0, c0 = (rows - h) // 2, (cols - w) // 2
    window = np.outer(np.hanning(h), np.hanning(w))

    def spectrum(img: np.ndarray) -> np.ndarray:
        crop = np.asarray(img[r0 : r0 + h, c0 : c0 + w], dtype=np.float64)
        return np.fft.fft2((crop - crop.mean()) * window)

    cross = np.conj(spectrum(ref)) * spectrum(tar)
    corr = np.fft.ifft2(cross / (np.abs(cross) + 1e-12)).real
    iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)
    dy = iy if iy < h // 2 else iy - h
    dx = ix if ix < w // 2 else ix - w
    return int(dx), int(dy), float(corr[iy, ix])


def overlap_crops(
    ref: np.ndarray, tar: np.ndarray, dx_px: int, dy_px: int
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Crop two images to their overlap after an integer shift.

    Parameters
    ----------
    ref, tar : np.ndarray
        2-D images, same shape.
    dx_px, dy_px : int
        Integer shift with ``tar(x) ~ ref(x - d)`` (from :func:`estimate_shift_px`).

    Returns
    -------
    tuple
        ``(ref_crop, tar_crop, (row0, col0))`` where ``ref_crop = ref[row0:row0+h, col0:col0+w]``
        and ``tar_crop[i, j] = tar[row0 + i + dy, col0 + j + dx]``. A field estimated on the
        crops is the residual; add ``(dx_px, dy_px)`` to get the displacement of ``ref_crop``.
    """
    rows, cols = ref.shape
    row0, col0 = max(0, -dy_px), max(0, -dx_px)
    h, w = rows - abs(dy_px), cols - abs(dx_px)
    if h <= 0 or w <= 0:
        raise ValueError(f"Shift ({dx_px}, {dy_px}) leaves no overlap for shape {ref.shape}.")
    ref_crop = ref[row0 : row0 + h, col0 : col0 + w]
    tar_crop = tar[row0 + dy_px : row0 + dy_px + h, col0 + dx_px : col0 + dx_px + w]
    return ref_crop, tar_crop, (row0, col0)
