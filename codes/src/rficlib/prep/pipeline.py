"""Pipelines: ordered, serializable sequences of preprocessing operators.

A :class:`Pipeline` is a list of :class:`~rficlib.prep.ops.OpSpec`. Applying it to an
:class:`~rficlib.prep.data.ImagePair` returns a :class:`ProcessedPair` with

- the processed images (the originals are never modified),
- the accumulated coordinate transform, so that displacements measured on the processed pair
  can be mapped back to original coordinates,
- one :class:`StepRecord` per step (requested and resolved parameters, runtime, shapes,
  intensity statistics before and after, transform, notes).

Ordering rules (:meth:`Pipeline.validate`): registration operators must come first and at most
one may be used; at most one rescale; at most ``max_steps`` non-identity steps.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rficlib.prep.data import ImagePair, jsonable
from rficlib.prep.ops import OpContext, OpSpec, get_operator
from rficlib.prep.transforms import PairTransform

REGISTRATION_OPS = ("register_translation", "register_affine")


def _as_spec(step: OpSpec | str | dict[str, Any] | tuple[str, dict[str, Any]]) -> OpSpec:
    if isinstance(step, OpSpec):
        return step
    if isinstance(step, str):
        return OpSpec.create(step)
    if isinstance(step, tuple):
        return OpSpec.create(step[0], **step[1])
    return OpSpec.from_dict(step)


@dataclass
class StepRecord:
    """Provenance of one applied step."""

    index: int
    name: str
    requested: dict[str, Any]
    resolved: dict[str, Any]
    runtime_s: float
    shape_in: tuple[int, int]
    shape_out: tuple[int, int]
    stats_in: dict[str, float]
    stats_out: dict[str, float]
    transform: dict[str, Any]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation."""
        return jsonable(self.__dict__)


@dataclass
class ProcessedPair:
    """Result of applying a pipeline to a pair.

    Attributes
    ----------
    ref, cur : np.ndarray
        Processed float32 images (pass these to the DIC / AI estimator).
    mask : np.ndarray or None
        ROI on the processed reference grid.
    transform : PairTransform
        Original -> processed coordinates of both images.
    records : list of StepRecord
        Provenance per step.
    pipeline : Pipeline
        The pipeline as requested.
    frozen : Pipeline
        The pipeline with data-dependent parameters fixed to the values used (for exact re-use).
    runtime_s : float
        Total processing time.
    source : ImagePair
        The original pair (not copied).
    """

    ref: np.ndarray
    cur: np.ndarray
    mask: np.ndarray | None
    transform: PairTransform
    records: list[StepRecord]
    pipeline: Pipeline
    frozen: Pipeline
    runtime_s: float
    source: ImagePair

    @property
    def shape(self) -> tuple[int, int]:
        """Processed image shape."""
        return (int(self.ref.shape[0]), int(self.ref.shape[1]))

    def to_dict(self) -> dict[str, Any]:
        """Provenance without pixel data."""
        return {
            "pipeline": self.pipeline.to_dict(),
            "frozen_pipeline": self.frozen.to_dict(),
            "transform": self.transform.to_dict(),
            "shape": list(self.shape),
            "runtime_s": self.runtime_s,
            "steps": [r.to_dict() for r in self.records],
            "source": self.source.describe(),
        }


def _stats(ref: np.ndarray, cur: np.ndarray) -> dict[str, float]:
    return {
        "ref_mean": float(ref.mean()),
        "ref_std": float(ref.std()),
        "cur_mean": float(cur.mean()),
        "cur_std": float(cur.std()),
    }


class Pipeline:
    """Ordered sequence of operator specs.

    Parameters
    ----------
    steps : iterable
        :class:`OpSpec` objects, operator names, ``{"name": ..., "params": {...}}`` dicts or
        ``(name, params)`` tuples. Identity steps are dropped; an empty pipeline means
        "no preprocessing".
    """

    def __init__(self, steps: Iterable[Any] = ()):
        specs = [_as_spec(s) for s in steps]
        self.steps: tuple[OpSpec, ...] = tuple(s for s in specs if s.name != "identity")

    # ---- identity, comparison, labels ----------------------------------------------------

    @classmethod
    def identity(cls) -> Pipeline:
        """The empty pipeline (no preprocessing)."""
        return cls(())

    @property
    def is_identity(self) -> bool:
        """``True`` for the empty pipeline."""
        return not self.steps

    @property
    def n_steps(self) -> int:
        """Number of (non-identity) steps."""
        return len(self.steps)

    @property
    def is_spatial(self) -> bool:
        """``True`` if any step changes coordinates."""
        return any(get_operator(s.name).spatial for s in self.steps)

    def key(self) -> str:
        """Canonical string, equal for equal pipelines (used for caching)."""
        return json.dumps([s.to_dict() for s in self.steps], sort_keys=True)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Pipeline) and self.key() == other.key()

    def __hash__(self) -> int:
        return hash(self.key())

    def __repr__(self) -> str:
        return f"Pipeline({self.label()})"

    def label(self) -> str:
        """Readable label, e.g. ``gaussian(sigma_px=1) -> rescale(factor=1.4)``."""
        return " -> ".join(s.label() for s in self.steps) if self.steps else "identity"

    def then(self, *steps: Any) -> Pipeline:
        """New pipeline with ``steps`` appended."""
        return Pipeline([*self.steps, *steps])

    # ---- validation ---------------------------------------------------------------------

    def validate(self, max_steps: int | None = None) -> list[str]:
        """Return a list of rule violations (empty if the pipeline is valid)."""
        problems = []
        names = [s.name for s in self.steps]
        reg = [i for i, n in enumerate(names) if n in REGISTRATION_OPS]
        if len(reg) > 1:
            problems.append("more than one registration step")
        if reg and reg[0] != 0:
            problems.append("registration must be the first step")
        if names.count("rescale") > 1:
            problems.append("more than one rescale step")
        if max_steps is not None and len(names) > max_steps:
            problems.append(f"{len(names)} steps exceed the maximum of {max_steps}")
        return problems

    # ---- application --------------------------------------------------------------------

    def apply(self, pair: ImagePair) -> ProcessedPair:
        """Apply all steps to a pair.

        Parameters
        ----------
        pair : ImagePair
            Original pair (not modified).

        Returns
        -------
        ProcessedPair
            Processed images with transform and provenance.

        Raises
        ------
        ValueError
            If the pipeline violates the ordering rules.
        """
        problems = self.validate()
        if problems:
            raise ValueError(f"invalid pipeline {self.label()}: {'; '.join(problems)}")
        t_start = time.perf_counter()
        ref = pair.ref.astype(np.float32, copy=True)
        cur = pair.cur.astype(np.float32, copy=True)
        mask = None if pair.mask is None else pair.mask.copy()
        transform = PairTransform.identity()
        records: list[StepRecord] = []
        frozen: list[OpSpec] = []
        for i, spec in enumerate(self.steps):
            op = spec.build()
            ctx = OpContext(pair.intensity, mask)
            stats_in = _stats(ref, cur)
            shape_in = (int(ref.shape[0]), int(ref.shape[1]))
            t0 = time.perf_counter()
            res = op.apply(ref, cur, ctx)
            dt = time.perf_counter() - t0
            if not (np.isfinite(res.ref).all() and np.isfinite(res.cur).all()):
                raise FloatingPointError(f"step {i} ({spec.label()}) produced non-finite values.")
            ref, cur, mask = res.ref, res.cur, res.mask
            transform = transform.then(res.transform)
            frozen.append(op.frozen_spec(res.resolved))
            records.append(
                StepRecord(
                    index=i,
                    name=spec.name,
                    requested=spec.kwargs,
                    resolved=res.resolved,
                    runtime_s=dt,
                    shape_in=shape_in,
                    shape_out=(int(ref.shape[0]), int(ref.shape[1])),
                    stats_in=stats_in,
                    stats_out=_stats(ref, cur),
                    transform=res.transform.to_dict(),
                    notes=list(res.notes),
                )
            )
        return ProcessedPair(
            ref=ref,
            cur=cur,
            mask=mask,
            transform=transform,
            records=records,
            pipeline=self,
            frozen=Pipeline(frozen),
            runtime_s=time.perf_counter() - t_start,
            source=pair,
        )

    # ---- serialisation ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """``{"steps": [...], "label": ...}``."""
        return {"steps": [s.to_dict() for s in self.steps], "label": self.label()}

    @classmethod
    def from_dict(cls, d: dict[str, Any] | Sequence[Any]) -> Pipeline:
        """Inverse of :meth:`to_dict`; also accepts a bare list of steps."""
        steps = d["steps"] if isinstance(d, dict) else d
        return cls(steps)

    def save(self, path: str | Path) -> None:
        """Write the pipeline as JSON (``.json``) or YAML (``.yaml``/``.yml``)."""
        path = Path(path)
        if path.suffix.lower() in {".yaml", ".yml"}:
            import yaml

            path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))
        else:
            path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> Pipeline:
        """Read a pipeline written by :meth:`save`."""
        path = Path(path)
        if path.suffix.lower() in {".yaml", ".yml"}:
            import yaml

            return cls.from_dict(yaml.safe_load(path.read_text()))
        return cls.from_dict(json.loads(path.read_text()))
