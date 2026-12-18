"""The final field: the displacement of the most reliable model, its strain and its uncertainty.

The outputs of the ensemble are **not combined**. One model per image pair is chosen, by default
the one whose forward and backward predictions agree best (:func:`rficlib.ai_uq.rank_members`), or
a model named by the user. Its displacement is the result, unchanged.

The other models only say how uncertain that result is. With all realizations ``x_i`` of
:mod:`rficlib.field_uq` (models, and noise draws if there are any) and the chosen field ``c``:

    uncertainty = sqrt(sum_i (x_i - c)^2 / (N - 1)) = sqrt(std^2 + N / (N - 1) * (mean - c)^2)

i.e. the RMS distance of the realizations from the chosen field. It follows exactly from the mean
and the standard deviation that the propagation stores. It is never smaller than that standard
deviation, and it grows where the chosen model stands alone.

Limits: consistency is not accuracy, so the most consistent model need not be the most accurate
one; and an error that all models share stays invisible.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rficlib.ensemble import FieldSet
from rficlib.fields import strain_small

FORMAT = "rficlib.FinalField"
FORMAT_VERSION = 1
RULE = "highest mean consistency score of the round trip, over the pixels where all models have one"

NOTES = (
    "The result is the field of one model. The outputs of the ensemble are not combined.",
    "Consistency is not accuracy. In a check with known displacements the model with the best "
    "round trip was not the one with the smallest true error "
    "(knowledge/notes/ai-prediction-uq.md). Compare with check_field_uq.py; --select takes another "
    "model.",
    "The uncertainty is the RMS distance of all models (and noise draws) from the chosen field. It "
    "is not a confidence interval, and an error that all models share is not contained.",
    "The confidence is the consistency score of the chosen model, not a probability.",
    "A strain window that crosses a crack has no physical meaning. Cracks are not masked "
    "automatically.",
)


@dataclass
class FinalField:
    """Displacement and strain of the chosen model, on the grid of the FieldSet it came from.

    Attributes
    ----------
    model : str
        Chosen model.
    u_px, v_px : np.ndarray
        Displacement along columns and rows in px, exactly as predicted; NaN where unknown.
    strain : np.ndarray
        (exx, eyy, exy), shape (3, rows, columns), without unit; NaN without a complete window of
        valid pixels.
    valid : np.ndarray
        Pixels with a displacement inside the mask of the preprocessing (bool).
    confidence : np.ndarray
        Consistency score of the chosen model, 0 to 1; NaN where unknown.
    metadata : dict
        Rule, ranking, strain window and source of the uncertainty (JSON-compatible).
    displacement_uncertainty_px, strain_uncertainty : np.ndarray or None
        RMS distance of all realizations from the chosen field, shapes (2, rows, columns) and
        (3, rows, columns); ``None`` until :meth:`set_uncertainty` is called.
    """

    model: str
    u_px: np.ndarray
    v_px: np.ndarray
    strain: np.ndarray
    valid: np.ndarray
    confidence: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)
    displacement_uncertainty_px: np.ndarray | None = None
    strain_uncertainty: np.ndarray | None = None

    @property
    def shape(self) -> tuple[int, int]:
        """(rows, columns) of the maps."""
        return self.u_px.shape

    def set_uncertainty(
        self,
        maps: Mapping[str, np.ndarray],
        counts: Sequence[int],
        strain_window_px: int,
        source: str,
    ) -> None:
        """Uncertainty around the chosen field from the maps of a propagation.

        Parameters
        ----------
        maps : mapping
            ``displacement_mean``, ``displacement_std``, ``strain_mean`` and ``strain_std`` of
            :class:`rficlib.field_uq.FieldUQ`, also as an open ``maps.npz``.
        counts : sequence of int
            Number of draws per level (raw, preprocessing, AI).
        strain_window_px : int
            Strain window of the propagation; must be that of this field.
        source : str
            Where the maps come from, stored in the metadata.
        """
        if strain_window_px != self.metadata["strain_window_px"]:
            raise ValueError(
                f"the uncertainty was computed with a strain window of {strain_window_px} px, the "
                f"field with {self.metadata['strain_window_px']} px."
            )
        n = math.prod(counts)
        out = []
        for kind, chosen in (
            ("displacement", np.stack([self.u_px, self.v_px])),
            ("strain", self.strain),
        ):
            mean, std = (np.asarray(maps[f"{kind}_{k}"], np.float64) for k in ("mean", "std"))
            if mean.shape != chosen.shape:
                raise ValueError(f"the maps {mean.shape} do not fit to the field {chosen.shape}.")
            out.append(np.sqrt(std**2 + n / (n - 1) * (mean - chosen) ** 2).astype(np.float32))
        self.displacement_uncertainty_px, self.strain_uncertainty = out
        self.metadata["uncertainty"] = {"source": source, "counts_raw_prep_ai": list(counts)}

    def metrics(self) -> dict[str, Any]:
        """Median value and uncertainty per quantity, over the valid area."""
        out: dict[str, Any] = {}
        groups = (
            (("u", "v"), np.stack([self.u_px, self.v_px]), self.displacement_uncertainty_px, "_px"),
            (("exx", "eyy", "exy"), self.strain, self.strain_uncertainty, ""),
        )
        for names, values, uncertainty, unit in groups:
            for i, name in enumerate(names):
                a = values[i][self.valid]
                a = a[np.isfinite(a)]
                entry = {f"median{unit}": float(np.median(a)) if a.size else None}
                if uncertainty is not None:
                    s = uncertainty[i][self.valid]
                    s = s[np.isfinite(s)]
                    q = np.percentile(s, (50, 95)) if s.size else (None, None)
                    for key, x in zip(("median", "p95"), q, strict=True):
                        entry[f"uncertainty_{key}{unit}"] = None if x is None else float(x)
                out[name] = entry
        return out

    def summary(self) -> dict[str, Any]:
        """The choice without the uncertainty, for ``run.json``."""
        keys = ("rule", "forced", "best_by_rule", "ranking")
        return {"model": self.model, **{k: self.metadata[k] for k in keys}}

    def save(self, path: Path) -> Path:
        """Write a compressed ``.npz`` file that loads without pickle; returns the path."""
        path = Path(path).with_suffix(".npz")
        meta = {
            **self.metadata,
            "model": self.model,
            "format": FORMAT,
            "format_version": FORMAT_VERSION,
        }
        arrays = {
            k: getattr(self, k)
            for k in (
                "u_px",
                "v_px",
                "strain",
                "valid",
                "confidence",
                "displacement_uncertainty_px",
                "strain_uncertainty",
            )
            if getattr(self, k) is not None
        }
        np.savez_compressed(path, **arrays, metadata=np.array(json.dumps(meta)))
        return path

    @classmethod
    def load(cls, path: Path) -> FinalField:
        """Read a file written by :meth:`save`."""
        with np.load(Path(path), allow_pickle=False) as npz:
            meta = json.loads(npz["metadata"].item()) if "metadata" in npz.files else {}
            if meta.get("format") != FORMAT:
                raise ValueError(f"{path} is not a {FORMAT} file.")
            arrays = {k: npz[k] for k in npz.files if k != "metadata"}
        model = meta.pop("model")
        return cls(model=model, metadata=meta, **arrays)


def choose_model(
    names: Sequence[str], ranking: Sequence[Mapping[str, Any]] | None, select: str | None = None
) -> str:
    """Name of the chosen model: ``select`` if given, otherwise the first of ``ranking``."""
    if select is not None:
        if select not in names:
            raise ValueError(f"model {select!r} is not part of the ensemble: {', '.join(names)}.")
        return select
    if not ranking:
        raise ValueError(
            "no model can be chosen without the check of the predictions (ai_uq); name one with "
            "'select'."
        )
    return ranking[0]["name"]


def select_field(
    fields: FieldSet,
    mask: np.ndarray | None = None,
    *,
    ranking: Sequence[Mapping[str, Any]] | None = None,
    confidence: np.ndarray | None = None,
    select: str | None = None,
    strain_window_px: int = 31,
) -> FinalField:
    """Take the displacement of one model as the final field and compute its strain.

    Parameters
    ----------
    fields : FieldSet
        One displacement field per model. Not modified.
    mask : np.ndarray, optional
        Usable pixels on the same grid (``True`` = use), from the preprocessing. It limits
        ``valid`` and the strain, not the displacement.
    ranking : sequence of dict, optional
        Result of :func:`rficlib.ai_uq.rank_members`, best model first.
    confidence : np.ndarray, optional
        Consistency score of the **chosen** model on the grid of ``fields``.
    select : str, optional
        Take this model instead of the best one of ``ranking``.
    strain_window_px : int
        Odd side of the window of :func:`rficlib.fields.strain_small`.

    Returns
    -------
    FinalField
        Field of the chosen model, still without uncertainty.
    """
    name = choose_model(fields.names, ranking, select)
    one = fields.member(name)
    u, v = one["u_px"].copy(), one["v_px"].copy()
    valid = np.isfinite(u) & np.isfinite(v)
    if mask is not None:
        valid &= mask
    if min(u.shape) >= strain_window_px:
        masked = (np.where(valid, a, np.nan) for a in (u, v))
        strain = np.stack(strain_small(*masked, strain_window_px)).astype(np.float32)
    else:
        strain = np.full((3, *u.shape), np.nan, np.float32)
    if confidence is None:
        confidence = np.full(u.shape, np.nan, np.float32)
    elif confidence.shape != u.shape:
        raise ValueError(f"the confidence {confidence.shape} does not fit to {u.shape}.")
    metadata = {
        "rule": RULE,
        "forced": select is not None,
        "best_by_rule": ranking[0]["name"] if ranking else None,
        "ranking": [dict(r) for r in ranking or ()],
        "strain_window_px": strain_window_px,
        "uncertainty": None,
        "notes": list(NOTES),
    }
    return FinalField(name, u, v, strain, valid, confidence, metadata)
