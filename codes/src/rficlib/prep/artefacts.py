"""Artefact removal before the pipeline: checked for every pair, applied only where it is needed.

*Artefacts* are periodic seams between columns or rows at which the image content jumps by a
fraction of a pixel (``knowledge/notes/tiff-artefacts.md``). They stay fixed to the sensor while
the sample moves, which causes stripes in displacement fields. Many images have none.

:func:`screen_artefacts` decides separately for columns and rows. An axis is corrected only if

1. both images show the same periodic seams (fast; images without seams stop here),
2. the displacement along the axis is large enough to measure the jump,
3. the image content really jumps there (seams in brightness only do not count), and
4. the correction removes most of the jump in image bands that were not used to measure it.

Otherwise the images stay untouched. :func:`remove_artefacts` re-spaces both images identically.

This is deliberately not a pipeline operator. A pipeline maps displacements back to the pixel
positions of its input, which would put the jump back into the field. The corrected pair therefore
*is* the input of the pipeline, and displacements refer to the corrected images. Use
:func:`to_raw_points` to find a point of the corrected reference in the raw image.

Do not confuse this with the operator ``mask_artifacts``, which masks saturated areas.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from rficlib.artefacts import (
    Seams,
    find_seams,
    median_jump,
    respaced_positions,
    seam_jumps,
    seam_positions,
    seam_z,
)
from rficlib.prep.data import ImagePair, jsonable
from rficlib.prep.motion import block_shifts

log = logging.getLogger(__name__)

AXES = {"columns": 1, "rows": 0}
"""Seam direction -> numpy axis along which the content jumps."""

CORRECT = "correct"
"""Status of an axis that is corrected. All other statuses leave the axis unchanged."""

WARN_STATUSES = ("unclear", "inconsistent", "not_measurable", "not_confirmed")
"""Seams are (or may be) present but not corrected; the fields may contain stripes."""


@dataclass
class ArtefactConfig:
    """Settings of the artefact check. There is no setting that forces a correction.

    Attributes
    ----------
    enabled : bool
        ``False`` skips the check; the images are then never changed.
    periods_px : list of int
        Seam spacings to look for.
    min_z : float
        Seam strength needed in both images. Raw TIFFs of the ``example`` dataset reach 17-24,
        images without seams at most about 5.
    min_seams : int
        Seams needed in the image for a period to be tested.
    min_visible_fraction : float
        Share of the single seams that must be visible (guards against one strong line).
    min_displacement_px : float
        Median displacement along the axis needed to measure the jump.
    min_jump_px : float
        Smaller jumps are not corrected.
    min_significance : float
        The jump must exceed this multiple of its standard error.
    max_remaining_fraction : float
        Share of the jump that may remain in the bands used for the check.
    """

    enabled: bool = True
    periods_px: list[int] = field(default_factory=lambda: [64, 128, 256, 512])
    min_z: float = 8.0
    min_seams: int = 4
    min_visible_fraction: float = 0.75
    min_displacement_px: float = 8.0
    min_jump_px: float = 0.1
    min_significance: float = 4.0
    max_remaining_fraction: float = 0.35


@dataclass(frozen=True)
class AxisScreening:
    """Decision for the seams along one axis.

    Attributes
    ----------
    status : str
        ``correct``: corrected. ``not_needed``: no periodic seams. ``no_jump``: seams, but the
        content does not jump. ``unclear``: weak seams at the same place in both images, as in
        small crops. ``inconsistent``: seams in one image only or at different
        positions. ``not_measurable``: displacement too small or too few usable places.
        ``not_confirmed``: the correction did not remove the jump.
    reason : str
        The decision in plain words, with numbers.
    period_px, phase : int or None
        Seams of the reference; ``None`` if there are none.
    z_ref, z_cur : float or None
        Seam strength in both images.
    displacement_px : float or None
        Median displacement along the axis.
    jump_px, jump_se_px : float or None
        Content missing at every seam, with standard error.
    remaining_px : float or None
        Jump left after the correction, in bands not used to measure it.
    """

    status: str
    reason: str
    period_px: int | None = None
    phase: int | None = None
    z_ref: float | None = None
    z_cur: float | None = None
    displacement_px: float | None = None
    jump_px: float | None = None
    jump_se_px: float | None = None
    remaining_px: float | None = None


@dataclass(frozen=True)
class ArtefactScreening:
    """Result of :func:`screen_artefacts`: one decision for column seams, one for row seams."""

    columns: AxisScreening
    rows: AxisScreening

    @property
    def axes(self) -> dict[str, AxisScreening]:
        """Decisions by seam direction."""
        return {"columns": self.columns, "rows": self.rows}

    @property
    def needed(self) -> bool:
        """``True`` if at least one axis is corrected."""
        return any(a.status == CORRECT for a in self.axes.values())

    @property
    def conclusive(self) -> bool:
        """``False`` if another image of the same series could still change the decision."""
        return not any(a.status in WARN_STATUSES for a in self.axes.values())

    def warnings(self) -> list[str]:
        """Axes with seams that are left uncorrected."""
        return [
            f"artefacts ({name}) not corrected, stripes in the displacement field are possible: "
            f"{a.reason}"
            for name, a in self.axes.items()
            if a.status in WARN_STATUSES
        ]

    def explain(self) -> str:
        """One sentence per axis."""
        return " ".join(f"{n.capitalize()}: {a.status}, {a.reason}." for n, a in self.axes.items())

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return jsonable({"needed": self.needed, **{n: asdict(a) for n, a in self.axes.items()}})

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ArtefactScreening:
        """Inverse of :meth:`to_dict`."""
        return cls(AxisScreening(**d["columns"]), AxisScreening(**d["rows"]))


# --------------------------------------------------------------------------------------------
# Screening
# --------------------------------------------------------------------------------------------


def _clear(s: Seams | None, cfg: ArtefactConfig) -> bool:
    return s is not None and s.z >= cfg.min_z and s.visible_fraction >= cfg.min_visible_fraction


def _screen_seams(pair: ImagePair, axis: int, cfg: ArtefactConfig) -> AxisScreening | Seams:
    """Step 1: the seams of the reference, or a decision if there is nothing to correct."""
    r, c = (find_seams(i, axis, cfg.periods_px, cfg.min_seams) for i in (pair.ref, pair.cur))
    if r is None or c is None:
        return AxisScreening("not_needed", "image too small to look for periodic seams")
    z = {"z_ref": r.z, "z_cur": c.z}
    text = f"seam strength z {r.z:.1f} (reference) and {c.z:.1f} (current), needed {cfg.min_z:g}"
    found = [_clear(s, cfg) for s in (r, c)]
    if not any(found):
        strong, other = (r, pair.cur) if r.z >= c.z else (c, pair.ref)
        if strong.z >= 5 and seam_z(other, axis, strong.period_px, strong.phase) >= 4:
            return AxisScreening(
                "unclear",
                f"weak signs of seams every {strong.period_px} px at the same place in both "
                f"images, {text}; check the full image instead of a crop",
                strong.period_px,
                strong.phase,
                **z,
            )
        return AxisScreening("not_needed", f"no periodic seams, {text}", **z)
    where = {"period_px": r.period_px, "phase": r.phase} if found[0] else {}
    if not all(found):
        which = "reference" if found[0] else "current image"
        return AxisScreening(
            "inconsistent", f"clear seams only in the {which}, {text}", **where, **z
        )
    apart = abs(r.phase - c.phase)
    if r.period_px != c.period_px or min(apart, r.period_px - apart) > 1:
        return AxisScreening(
            "inconsistent",
            f"seams every {r.period_px} px at {r.phase} in the reference but every "
            f"{c.period_px} px at {c.phase} in the current image; one image was probably shifted "
            "or resampled before",
            **where,
            **z,
        )
    return r


def _base_field(pair: ImagePair) -> tuple[np.ndarray, np.ndarray]:
    """Smooth displacement field from block matching; blocks that match badly are filled in."""
    motion = block_shifts(pair.ref, pair.cur)
    if len(motion) == 0:
        raise ValueError("no block lies inside both images.")
    xs, ys = np.unique(motion.x), np.unique(motion.y)
    iy, ix = np.searchsorted(ys, motion.y), np.searchsorted(xs, motion.x)
    ok = np.zeros((ys.size, xs.size), dtype=bool)
    ok[iy, ix] = motion.peak >= 0.3 * np.median(motion.peak)
    nearest = ndi.distance_transform_edt(~ok, return_distances=False, return_indices=True)
    step = motion.block_px // 2
    rows, cols = pair.shape
    at = np.meshgrid(
        (np.arange(rows) - ys[0]) / step, (np.arange(cols) - xs[0]) / step, indexing="ij"
    )
    fields = []
    for values in (motion.u, motion.v):
        grid = np.zeros(ok.shape)
        grid[iy, ix] = values
        grid = ndi.median_filter(grid[tuple(nearest)], 3, mode="nearest")
        full = ndi.map_coordinates(grid, at, order=1, mode="nearest")
        fields.append(ndi.gaussian_filter(full, step / 6))
    return fields[0], fields[1]


def screen_artefacts(pair: ImagePair, cfg: ArtefactConfig | None = None) -> ArtefactScreening:
    """Check whether a pair has artefacts that should be removed; nothing is changed.

    Parameters
    ----------
    pair : ImagePair
        Raw pair, before any shift, rescaling or filter. Crops are fine if both images were
        cropped to the same window.
    cfg : ArtefactConfig, optional
        Periods and thresholds.

    Returns
    -------
    ArtefactScreening
        Decision and reason for column seams and for row seams.
    """
    cfg = cfg or ArtefactConfig()
    done: dict[str, AxisScreening] = {}
    seams: dict[str, Seams] = {}
    for name, axis in AXES.items():
        s = _screen_seams(pair, axis, cfg)
        if isinstance(s, AxisScreening):
            done[name] = s
        else:
            seams[name] = s
    if seams:
        done.update(_screen_jumps(pair, seams, cfg))
    return ArtefactScreening(done["columns"], done["rows"])


def _screen_jumps(
    pair: ImagePair, seams: dict[str, Seams], cfg: ArtefactConfig
) -> dict[str, AxisScreening]:
    """Steps 2 to 4 for the axes that have seams."""
    zs = {n: seam_z(pair.cur, AXES[n], s.period_px, s.phase) for n, s in seams.items()}

    def result(name: str, status: str, reason: str, **kw: Any) -> AxisScreening:
        s = seams[name]
        place = f"seams every {s.period_px} px"
        return AxisScreening(
            status, f"{place}, {reason}", s.period_px, s.phase, s.z, zs[name], **kw
        )

    try:
        base = _base_field(pair)
    except ValueError as exc:
        return {n: result(n, "not_measurable", f"no displacement estimate ({exc})") for n in seams}
    roi = pair.roi() if pair.roi().any() else np.ones(pair.shape, bool)
    shift = {n: float(np.median(base[0 if n == "columns" else 1][roi])) for n in seams}
    out: dict[str, AxisScreening] = {}
    for n in seams:
        if abs(shift[n]) < cfg.min_displacement_px:
            out[n] = result(
                n,
                "not_measurable",
                f"but the displacement of {shift[n]:+.1f} px is too small to measure the jump "
                f"(needed {cfg.min_displacement_px:g} px)",
                displacement_px=shift[n],
            )
    open_ = [n for n in seams if n not in out]
    if not open_:
        return out

    # step 3: measure the jump in every second band
    places = {
        AXES[n]: seam_positions(pair.shape[AXES[n]], seams[n].phase, seams[n].period_px)
        for n in open_
    }
    gaps = seam_jumps(pair.ref, pair.cur, *base, places, mask=pair.mask)
    jumps: dict[str, tuple[float, float]] = {}
    for n in open_:
        jump, se, count = median_jump(gaps[AXES[n]][::2])
        kw = {"displacement_px": shift[n], "jump_px": jump, "jump_se_px": se}
        if count < 8:
            kw = {"displacement_px": shift[n]}
            out[n] = result(
                n, "not_measurable", f"but the jump is measurable at only {count} places", **kw
            )
        elif abs(jump) < cfg.min_jump_px or abs(jump) < cfg.min_significance * se:
            out[n] = result(
                n,
                "no_jump",
                f"but the content does not jump there ({jump:+.2f} ± {se:.2f} px)",
                **kw,
            )
        elif jump <= -0.9:
            out[n] = result(n, "not_confirmed", f"implausible jump of {jump:+.2f} px", **kw)
        else:
            jumps[n] = (jump, se)
    if not jumps:
        return out

    # step 4: correct tentatively and look at the other bands
    maps = {
        AXES[n]: respaced_positions(
            pair.shape[AXES[n]], seams[n].phase, jumps[n][0], seams[n].period_px
        )
        for n in jumps
    }
    trial = _respace(pair, maps)
    moved = {
        a: np.round(np.interp(places[a], pos, np.arange(pos.size))).astype(int)
        for a, pos in maps.items()
    }
    after = seam_jumps(trial.ref, trial.cur, *_base_field(trial), moved, mask=trial.mask)
    for n, (jump, se) in jumps.items():
        left, _, count = median_jump(after[AXES[n]][1::2])
        kw = {
            "displacement_px": shift[n],
            "jump_px": jump,
            "jump_se_px": se,
            "remaining_px": left,
        }
        text = f"content jumps by {jump:+.2f} ± {se:.2f} px at each"
        if count >= 8 and abs(left) <= cfg.max_remaining_fraction * abs(jump):
            out[n] = result(n, CORRECT, f"{text}; {left:+.2f} px remain after correction", **kw)
        else:
            out[n] = result(
                n,
                "not_confirmed",
                f"{text}, but the correction does not remove it ({left:+.2f} px remain)",
                **kw,
            )
    return out


# --------------------------------------------------------------------------------------------
# Removal
# --------------------------------------------------------------------------------------------


def _respace(pair: ImagePair, maps: dict[int, np.ndarray]) -> ImagePair:
    """Sample both images and the mask at raw positions per axis (0: rows, 1: columns)."""
    rows, cols = pair.shape
    pos = [maps.get(a, np.arange(n, dtype=np.float64)) for a, n in ((0, rows), (1, cols))]
    grid = np.meshgrid(*pos, indexing="ij")
    lo, hi = pair.intensity.nominal_min, pair.intensity.nominal_max

    def sample(img: np.ndarray) -> np.ndarray:
        out = ndi.map_coordinates(img.astype(np.float64), grid, order=3, mode="mirror")
        return np.clip(out, lo, hi).astype(np.float32)

    mask = pair.mask
    if mask is not None:
        m = ndi.map_coordinates(mask.astype(np.float32), grid, order=1, mode="nearest")
        mask = m > 0.999
    # repeated content (negative jump): the corrected image ends before the last pixel
    ends = [np.r_[True, np.diff(p) > 0] for p in pos]
    if not all(e.all() for e in ends):
        inside = np.logical_and.outer(*ends)
        mask = inside if mask is None else mask & inside
    return replace(pair, ref=sample(pair.ref), cur=sample(pair.cur), mask=mask)


def is_corrected(pair: ImagePair) -> bool:
    """``True`` if artefacts were already removed from this pair."""
    return "artefacts" in pair.metadata


def _still_there(pair: ImagePair, screening: ArtefactScreening) -> bool:
    """Seams of an earlier screening are visible in both images (known place: z of 4 is clear)."""
    return all(
        seam_z(img, AXES[n], a.period_px, a.phase) >= 4.0
        for n, a in screening.axes.items()
        if a.status == CORRECT
        for img in (pair.ref, pair.cur)
    )


def remove_artefacts(
    pair: ImagePair,
    screening: ArtefactScreening | None = None,
    cfg: ArtefactConfig | None = None,
) -> ImagePair:
    """Remove the artefacts of a pair if, and only if, the screening calls for it.

    Parameters
    ----------
    pair : ImagePair
        Raw pair (not modified).
    screening : ArtefactScreening, optional
        Decision from :func:`screen_artefacts`; made here if omitted. A decision from another
        pair of the same series may be passed, so that all frames share one coordinate system. It
        is applied only if both images show the same seams.
    cfg : ArtefactConfig, optional
        Settings for the screening.

    Returns
    -------
    ImagePair
        The *same object* if nothing has to be corrected or the pair is corrected already.
        Otherwise a new pair of equal shape with the decision in ``metadata["artefacts"]``.
        Displacements measured on it refer to the corrected images.
    """
    if is_corrected(pair):
        return pair
    if screening is None:
        screening = screen_artefacts(pair, cfg)
    if not screening.needed:
        return pair
    if not _still_there(pair, screening):
        log.warning(
            "artefact removal skipped for %s: the seams of the earlier check are not visible in "
            "both images",
            pair.cur_record.identifier,
        )
        return pair
    maps = {
        AXES[n]: respaced_positions(pair.shape[AXES[n]], a.phase, a.jump_px, a.period_px)
        for n, a in screening.axes.items()
        if a.status == CORRECT
    }
    out = _respace(pair, maps)
    out.metadata = {
        **pair.metadata,
        "artefacts": {
            **screening.to_dict(),
            "raw_shape": list(pair.shape),
            "raw_crop_origin_xy": list(pair.metadata.get("crop_origin_xy", (0, 0))),
        },
    }
    out.warnings = list(pair.warnings)
    return out


def to_raw_points(
    pair: ImagePair, x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Positions of points of a corrected image in the raw image it was made from.

    For locating features only. Do not convert displacements with it: the jumps would return.

    Parameters
    ----------
    pair : ImagePair
        Corrected pair, or a crop of it; an uncorrected pair returns the points unchanged.
    x, y : array-like
        Column and row positions in ``pair``.

    Returns
    -------
    tuple of np.ndarray
        Column and row positions in the pair that was passed to :func:`remove_artefacts`.
    """
    xy = [np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)]
    info = pair.metadata.get("artefacts")
    if info is None:
        return xy[0], xy[1]
    origin = pair.metadata.get("crop_origin_xy", (0, 0))
    for k, name in enumerate(("columns", "rows")):
        xy[k] = xy[k] + (origin[k] - info["raw_crop_origin_xy"][k])  # crop after the correction
        a = info[name]
        if a["status"] == CORRECT:
            n = info["raw_shape"][AXES[name]]
            pos = respaced_positions(n, a["phase"], a["jump_px"], a["period_px"])
            xy[k] = np.interp(xy[k], np.arange(n), pos)
    return xy[0], xy[1]
