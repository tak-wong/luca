"""Coordinate transforms recorded by spatial preprocessing steps.

Intensity operations keep pixel coordinates; spatial operations (rescaling, registration) change
them. Each spatial step records, per image, a :class:`Transform` that maps *original* image
coordinates to *processed* image coordinates and back. A :class:`PairTransform` holds one
transform for the reference and one for the current image.

Composition rule
----------------
Let ``T_r`` and ``T_c`` map original to processed coordinates of the reference and current
image. A displacement ``u'`` measured on the processed images at processed reference position
``X' = T_r(X)`` satisfies ``ref_p(X') ≈ cur_p(X' + u')``. In original coordinates this is

    u(X) = T_c^{-1}(T_r(X) + u'(T_r(X))) - X,

implemented by :meth:`PairTransform.displacement_to_original`. Rigid registration of the current
image is therefore never "lost": the registration displacement is added back exactly, and the
physical motion it represents stays in the final field.

Conventions follow :mod:`rficlib.prep.data` (x = column, y = row, pixel centres at integers).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

Coords = tuple[np.ndarray, np.ndarray]


class Transform(ABC):
    """Map between original and processed pixel coordinates of one image."""

    kind: str = "abstract"

    @abstractmethod
    def to_processed(self, x: np.ndarray, y: np.ndarray) -> Coords:
        """Original (x, y) -> processed (x', y')."""

    @abstractmethod
    def to_original(self, xp: np.ndarray, yp: np.ndarray) -> Coords:
        """Processed (x', y') -> original (x, y)."""

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable description."""

    @property
    def is_identity(self) -> bool:
        """``True`` if coordinates are unchanged."""
        return False

    @property
    def scale_factor(self) -> float:
        """Original px per processed px (1 for transforms that keep the pixel size)."""
        return 1.0


class IdentityTransform(Transform):
    """No change of coordinates (all intensity-only operations)."""

    kind = "identity"

    def to_processed(self, x: np.ndarray, y: np.ndarray) -> Coords:
        return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)

    def to_original(self, xp: np.ndarray, yp: np.ndarray) -> Coords:
        return np.asarray(xp, dtype=np.float64), np.asarray(yp, dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind}

    @property
    def is_identity(self) -> bool:
        return True


@dataclass(frozen=True)
class ScaleTransform(Transform):
    """Resampling by ``factor`` (> 1: downsampling) with pixel areas aligned at the borders.

    ``x' = (x + 0.5) / factor - 0.5`` (the convention of area-aligned resampling, e.g.
    ``align_corners=False`` in PyTorch).
    """

    factor: float
    kind = "scale"

    def to_processed(self, x: np.ndarray, y: np.ndarray) -> Coords:
        f = self.factor
        return (np.asarray(x, float) + 0.5) / f - 0.5, (np.asarray(y, float) + 0.5) / f - 0.5

    def to_original(self, xp: np.ndarray, yp: np.ndarray) -> Coords:
        f = self.factor
        return (np.asarray(xp, float) + 0.5) * f - 0.5, (np.asarray(yp, float) + 0.5) * f - 0.5

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "factor": float(self.factor)}

    @property
    def is_identity(self) -> bool:
        return self.factor == 1.0

    @property
    def scale_factor(self) -> float:
        return float(self.factor)


@dataclass(frozen=True)
class TranslationTransform(Transform):
    """The processed image samples the original at ``x' + d``: ``proc(x') = img(x' + d)``.

    Used by translation registration of the current image (``d`` = estimated global shift).
    """

    dx: float
    dy: float
    kind = "translation"

    def to_processed(self, x: np.ndarray, y: np.ndarray) -> Coords:
        return np.asarray(x, float) - self.dx, np.asarray(y, float) - self.dy

    def to_original(self, xp: np.ndarray, yp: np.ndarray) -> Coords:
        return np.asarray(xp, float) + self.dx, np.asarray(yp, float) + self.dy

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "dx": float(self.dx), "dy": float(self.dy)}

    @property
    def is_identity(self) -> bool:
        return self.dx == 0 and self.dy == 0


@dataclass(frozen=True)
class AffineTransform(Transform):
    """The processed image samples the original at ``A x' + t``: ``proc(x') = img(A x' + t)``.

    Used by affine pre-registration of the current image, where ``A = I + G`` and
    ``t = t_fit - G c`` for an affine displacement ``a(x) = t_fit + G (x - c)``.

    Attributes
    ----------
    matrix : tuple
        2x2 matrix ``A`` as nested tuples ``((a00, a01), (a10, a11))`` acting on (x, y).
    offset : tuple
        ``t`` as (tx, ty).
    """

    matrix: tuple[tuple[float, float], tuple[float, float]]
    offset: tuple[float, float]
    kind = "affine"

    @classmethod
    def from_displacement(
        cls, translation: Sequence[float], gradient: np.ndarray, center: Sequence[float]
    ) -> AffineTransform:
        """Transform with ``to_original(x') = x' + t + G (x' - c)``."""
        g = np.asarray(gradient, dtype=np.float64)
        a = np.eye(2) + g
        t = np.asarray(translation, dtype=np.float64) - g @ np.asarray(center, dtype=np.float64)
        return cls(((a[0, 0], a[0, 1]), (a[1, 0], a[1, 1])), (float(t[0]), float(t[1])))

    def _a(self) -> np.ndarray:
        return np.asarray(self.matrix, dtype=np.float64)

    def to_original(self, xp: np.ndarray, yp: np.ndarray) -> Coords:
        a, t = self._a(), self.offset
        xp, yp = np.asarray(xp, float), np.asarray(yp, float)
        return a[0, 0] * xp + a[0, 1] * yp + t[0], a[1, 0] * xp + a[1, 1] * yp + t[1]

    def to_processed(self, x: np.ndarray, y: np.ndarray) -> Coords:
        inv = np.linalg.inv(self._a())
        dx, dy = np.asarray(x, float) - self.offset[0], np.asarray(y, float) - self.offset[1]
        return inv[0, 0] * dx + inv[0, 1] * dy, inv[1, 0] * dx + inv[1, 1] * dy

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "matrix": [list(map(float, r)) for r in self.matrix],
            "offset": list(map(float, self.offset)),
        }

    @property
    def is_identity(self) -> bool:
        return np.allclose(self._a(), np.eye(2), atol=0) and self.offset == (0.0, 0.0)


@dataclass(frozen=True)
class CompositeTransform(Transform):
    """Sequence of transforms applied in order (first element first)."""

    parts: tuple[Transform, ...]
    kind = "composite"

    def to_processed(self, x: np.ndarray, y: np.ndarray) -> Coords:
        for t in self.parts:
            x, y = t.to_processed(x, y)
        return np.asarray(x, float), np.asarray(y, float)

    def to_original(self, xp: np.ndarray, yp: np.ndarray) -> Coords:
        for t in reversed(self.parts):
            xp, yp = t.to_original(xp, yp)
        return np.asarray(xp, float), np.asarray(yp, float)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "parts": [t.to_dict() for t in self.parts]}

    @property
    def is_identity(self) -> bool:
        return all(t.is_identity for t in self.parts)

    @property
    def scale_factor(self) -> float:
        return float(np.prod([t.scale_factor for t in self.parts]))


def compose(first: Transform, second: Transform) -> Transform:
    """Transform that applies ``first`` and then ``second`` (identities are dropped)."""
    parts = [
        p
        for t in (first, second)
        for p in (t.parts if isinstance(t, CompositeTransform) else (t,))
        if not p.is_identity
    ]
    if not parts:
        return IdentityTransform()
    if len(parts) == 1:
        return parts[0]
    return CompositeTransform(tuple(parts))


def transform_from_dict(d: dict[str, Any]) -> Transform:
    """Inverse of ``Transform.to_dict``."""
    kind = d["kind"]
    if kind == "identity":
        return IdentityTransform()
    if kind == "scale":
        return ScaleTransform(float(d["factor"]))
    if kind == "translation":
        return TranslationTransform(float(d["dx"]), float(d["dy"]))
    if kind == "affine":
        m = d["matrix"]
        return AffineTransform(
            ((float(m[0][0]), float(m[0][1])), (float(m[1][0]), float(m[1][1]))),
            (float(d["offset"][0]), float(d["offset"][1])),
        )
    if kind == "composite":
        return CompositeTransform(tuple(transform_from_dict(p) for p in d["parts"]))
    raise ValueError(f"unknown transform kind {kind!r}.")


@dataclass(frozen=True)
class PairTransform:
    """Coordinate transforms of the reference and the current image of a processed pair."""

    ref: Transform
    cur: Transform

    @classmethod
    def identity(cls) -> PairTransform:
        """Both images keep their coordinates."""
        return cls(IdentityTransform(), IdentityTransform())

    @property
    def is_identity(self) -> bool:
        """``True`` if neither image changed coordinates."""
        return self.ref.is_identity and self.cur.is_identity

    def then(self, other: PairTransform) -> PairTransform:
        """Composition: ``self`` first, then ``other``."""
        return PairTransform(compose(self.ref, other.ref), compose(self.cur, other.cur))

    def points_to_processed(self, x: np.ndarray, y: np.ndarray) -> Coords:
        """Original reference coordinates -> processed reference coordinates."""
        return self.ref.to_processed(x, y)

    def displacement_to_original(
        self, x: np.ndarray, y: np.ndarray, u_proc: np.ndarray, v_proc: np.ndarray
    ) -> Coords:
        """Convert a displacement measured on processed images to original coordinates.

        Parameters
        ----------
        x, y : np.ndarray
            Original reference coordinates of the measurement points.
        u_proc, v_proc : np.ndarray
            Displacement measured on the processed pair at ``points_to_processed(x, y)``.

        Returns
        -------
        tuple of np.ndarray
            ``(u, v)`` in original px with ``ref(x, y) ≈ cur(x + u, y + v)``.
        """
        xp, yp = self.ref.to_processed(x, y)
        xc, yc = self.cur.to_original(xp + np.asarray(u_proc), yp + np.asarray(v_proc))
        return xc - np.asarray(x, float), yc - np.asarray(y, float)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable description."""
        return {"ref": self.ref.to_dict(), "cur": self.cur.to_dict()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PairTransform:
        """Inverse of :meth:`to_dict`."""
        return cls(transform_from_dict(d["ref"]), transform_from_dict(d["cur"]))
