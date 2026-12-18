"""Image loading for RFIC datasets.

``load_gray`` returns one gray value per pixel in the file's native dtype. It handles the quirks
recorded on the ``example`` data card (``datasets/example/README.md``): palette TIFFs whose
palette is the gray ramp except for a few display colours, and 24-bit BMPs with equal channels.
"""

from pathlib import Path

import numpy as np
from PIL import Image


def load_gray(path: Path) -> np.ndarray:
    """Load an image file as a 2-D grayscale array.

    Parameters
    ----------
    path : Path
        Image file (palette, RGB, 8-bit or 16-bit gray, 32-bit float; anything Pillow opens).

    Returns
    -------
    np.ndarray
        Array of shape (rows, columns) in the file's native dtype. For palette images the
        palette indices are returned (the palette only affects display); for RGB images with
        equal channels the first channel, otherwise Pillow's luminance ``L``.

    Raises
    ------
    ValueError
        If the image mode is not supported.
    """
    with Image.open(path) as img:
        mode = img.mode
        if mode == "P":
            # The indices are the stored gray values; the palette only affects display.
            # Report palette entries that differ from the gray ramp (e.g. overlay colours).
            indices = np.asarray(img)
            palette = np.asarray(img.getpalette(), dtype=np.int64).reshape(-1, 3)
            off_ramp = np.flatnonzero((palette != np.arange(len(palette))[:, None]).any(axis=1))
            if off_ramp.size:
                share_pct = 100 * np.isin(indices, off_ramp).mean()
                print(
                    f"note: {path.name}: {off_ramp.size} palette entries are not gray "
                    f"(indices {off_ramp.tolist()}); {share_pct:.2f}% of pixels use them; "
                    "using the indices as gray values"
                )
            return indices
        if mode == "RGB":
            rgb = np.asarray(img)
            if np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(
                rgb[..., 0], rgb[..., 2]
            ):
                return rgb[..., 0].copy()
            print(f"note: {path.name}: RGB channels differ, converting to luminance L")
            return np.asarray(img.convert("L"))
        if mode in {"L", "I;16", "I;16B", "I", "F"}:
            return np.asarray(img)
        raise ValueError(f"{path.name}: unsupported image mode {mode!r}")


def find_bottom_band(img: np.ndarray, value: int = 243, min_fraction: float = 0.5) -> int | None:
    """Find the first row of a burned-in band of constant value at the bottom of an image.

    Rows are scanned upward from the bottom; a row belongs to the band when at least
    ``min_fraction`` of its pixels equal ``value``. A few non-band rows at the very bottom (the
    ``example`` TIFFs end with ~5 image rows below the band) are skipped.

    Parameters
    ----------
    img : np.ndarray
        2-D image (rows, columns).
    value : int
        Gray value (palette index) that fills the band.
    min_fraction : float
        Minimum share of pixels in a row equal to ``value`` for the row to count as band.

    Returns
    -------
    int or None
        Index of the topmost band row, so that ``img[:row]`` is free of the band; ``None`` if no
        band row lies in the bottom quarter of the image.
    """
    is_band = (img == value).mean(axis=1) >= min_fraction
    search_from = img.shape[0] - img.shape[0] // 4
    band_rows = np.flatnonzero(is_band[search_from:]) + search_from
    if band_rows.size == 0:
        return None
    # Walk up from the lowest band row while rows remain band rows.
    row = int(band_rows[-1])
    while row > 0 and is_band[row - 1]:
        row -= 1
    return row
