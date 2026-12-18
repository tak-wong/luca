"""Repair the periodic seams of a pair that was filtered and shifted before the artefact check.

:func:`rficlib.prep.remove_artefacts` expects raw images, whose seams are at the same place in both.
An image pair that was saved after registration does not fulfil this. Here the stored shift is
undone first. The decision comes from the raw pair, because filters can weaken the seams below the
detection limit; the jump is then measured on the filtered pair, before and after the repair.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from rficlib.artefacts import median_jump, respaced_positions, seam_jumps, seam_positions
from rficlib.prep.artefacts import (
    AXES,
    CORRECT,
    ArtefactConfig,
    ArtefactScreening,
    _base_field,
    is_corrected,
    remove_artefacts,
    screen_artefacts,
)
from rficlib.prep.data import ImagePair


@dataclass(frozen=True)
class Repair:
    """Repaired pair and the evidence for it.

    Attributes
    ----------
    pair : ImagePair
        Filtered images without seams, both on their own recorded grid (no registration).
    screening : ArtefactScreening
        Decision made on the raw pair.
    before_px, after_px : dict
        Jump at the seams of the filtered pair per axis, as (value, standard error) in px.
    """

    pair: ImagePair
    screening: ArtefactScreening
    before_px: dict[str, tuple[float, float]]
    after_px: dict[str, tuple[float, float]]

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible summary."""
        return {
            "decision_on_raw_pair": self.screening.to_dict(),
            "jump_before_px": {k: list(v) for k, v in self.before_px.items()},
            "jump_after_px": {k: list(v) for k, v in self.after_px.items()},
        }


def undo_shift(img: np.ndarray, shift_xy_px: tuple[int, int]) -> np.ndarray:
    """Move an image that was registered by an integer shift back to its recorded grid.

    Parameters
    ----------
    img : np.ndarray
        Registered image, ``img(x, y) = recorded(x + dx, y + dy)``.
    shift_xy_px : tuple of int
        ``(dx, dy)``.

    Returns
    -------
    np.ndarray
        Image of equal shape. The part that the registration cut off is unknown. It contains the
        fill values of the registered image, which lie outside the common area of the pair.
    """
    dx, dy = shift_xy_px
    if dx != int(dx) or dy != int(dy):
        raise ValueError(f"only integer shifts can be undone, got {shift_xy_px}.")
    return np.roll(img, (int(dy), int(dx)), axis=(0, 1))


def _jumps(
    pair: ImagePair, screening: ArtefactScreening, repaired: bool
) -> dict[str, tuple[float, float]]:
    """Median content jump at the known seam positions, with standard error."""
    places = {}
    for name, a in screening.axes.items():
        if a.status != CORRECT:
            continue
        n = pair.shape[AXES[name]]
        at = seam_positions(n, a.phase, a.period_px)
        if repaired:
            moved = respaced_positions(n, a.phase, a.jump_px, a.period_px)
            at = np.round(np.interp(at, moved, np.arange(n))).astype(int)
        places[name] = at
    by_axis = {AXES[name]: at for name, at in places.items()}
    gaps = seam_jumps(pair.ref, pair.cur, *_base_field(pair), by_axis, mask=pair.mask)
    return {name: median_jump(gaps[AXES[name]])[:2] for name in places}


def repair_processed_pair(
    processed: ImagePair,
    raw: ImagePair,
    shift_xy_px: tuple[int, int] = (0, 0),
    cfg: ArtefactConfig | None = None,
    max_remaining_fraction: float = 0.3,
) -> Repair:
    """Remove the seams from filtered images; no other change.

    Parameters
    ----------
    processed : ImagePair
        Filtered pair on the raw pixel grid, the current image shifted by ``shift_xy_px``.
    raw : ImagePair
        The raw pair it was made from.
    shift_xy_px : tuple of int
        Registration ``(dx, dy)`` stored in the filtered current image.
    cfg : ArtefactConfig, optional
        Settings of the check on the raw pair.
    max_remaining_fraction : float
        Largest accepted remaining jump, relative to the jump before.

    Returns
    -------
    Repair
        Repaired pair with the jumps before and after.

    Raises
    ------
    ValueError
        If the grids differ, there is nothing to repair, the seams are not at the expected place in
        both images, or a clear jump remains.
    """
    if processed.shape != raw.shape:
        raise ValueError(f"processed {processed.shape} and raw {raw.shape} images differ in size.")
    screening = screen_artefacts(raw, cfg)
    if not screening.needed:
        raise ValueError(f"the raw pair needs no repair. {screening.explain()}")
    unshifted = replace(processed, cur=undo_shift(processed.cur, shift_xy_px))
    repaired = remove_artefacts(unshifted, screening)
    if not is_corrected(repaired):
        raise ValueError(
            "the seams of the raw pair are not visible at the same place in both processed images; "
            f"check the shift {tuple(shift_xy_px)}."
        )
    before, after = _jumps(unshifted, screening, False), _jumps(repaired, screening, True)
    for name, (left, _) in after.items():
        if not abs(left) <= max_remaining_fraction * abs(before[name][0]):
            raise ValueError(
                f"the repair does not remove the seams of the {name}: "
                f"{before[name][0]:+.2f} px before, {left:+.2f} px after."
            )
    return Repair(repaired, screening, before, after)
