"""Interactive HTML page for one saved run of ``run_rfic.py``.

The page is a single file that opens in any current browser, without a server or network access.
It follows the workflow: raw images, preprocessing, models, reliability, displacement and strain.
It only displays what the run contains. The one quantity computed here is the strain of the shown
field (:func:`rficlib.fields.strain_small`), left out where the prediction is flagged. The shown
field is the final field of the workflow (``final/``: one chosen model, with its uncertainty), or
the plain mean of the models for runs without it.

Images larger than the window of the page are stored completely, so that the window can be moved in
the browser. If the input of the run was made by ``repair_seams.py``, its ``repair.json`` supplies
the raw images and the description of the repair.

The images are embedded in the page. Whoever has the file has the images.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import math
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from rficlib.artefacts import respaced_positions
from rficlib.ensemble import FieldSet
from rficlib.fields import strain_small
from rficlib.io import load_gray
from rficlib.uncertainty import FinalField

#: Values of a layer are stored as integers 1..LEVELS between its limits; 0 is "no value".
LEVELS = 4095
STRAIN_WINDOW_PX = 21
"""Strain window of the mean field; the final field brings its own (``final/``)."""
UNCERTAINTY_LEVELS = 400
WINDOW_PX = 512
"""Side of the movable window; images up to twice this size are shown as a whole."""
_OFFSET_STEP_PX = 64
_PLACEHOLDER = "__RFIC_PAYLOAD__"


def encode_layer(a: np.ndarray, limits: tuple[float, float] | None = None) -> dict[str, Any]:
    """Pack a map with NaN gaps as gzipped 16-bit integers.

    Parameters
    ----------
    a : np.ndarray
        2-D map; non-finite values become gaps.
    limits : tuple of float, optional
        Values outside are clipped. Default: range of the data.

    Returns
    -------
    dict
        ``data`` (base64), ``lo`` and ``hi``. The step size is ``(hi - lo) / (LEVELS - 1)``.
    """
    a = np.asarray(a, dtype=np.float64)
    ok = np.isfinite(a)
    if limits is None:
        limits = (a[ok].min(), a[ok].max()) if ok.any() else (0.0, 1.0)
    lo, hi = float(limits[0]), float(limits[1])
    if hi <= lo:
        hi = lo + 1.0
    q = np.zeros(a.shape, dtype="<u2")
    q[ok] = np.round((np.clip(a[ok], lo, hi) - lo) / (hi - lo) * (LEVELS - 1)) + 1
    return {"data": base64.b64encode(gzip.compress(q.tobytes(), 9)).decode(), "lo": lo, "hi": hi}


def decode_layer(layer: dict[str, Any], shape: tuple[int, int]) -> np.ndarray:
    """Inverse of :func:`encode_layer`, as the page does it."""
    q = np.frombuffer(gzip.decompress(base64.b64decode(layer["data"])), "<u2").reshape(shape)
    values = layer["lo"] + (q.astype(np.float64) - 1) * (layer["hi"] - layer["lo"]) / (LEVELS - 1)
    return np.where(q == 0, np.nan, values)


def _block_mean(img: np.ndarray, step: int) -> np.ndarray:
    """Average of ``step`` x ``step`` blocks; incomplete blocks at the end are dropped."""
    if step == 1:
        return img
    h, w = (n // step * step for n in img.shape)
    return img[:h, :w].reshape(h // step, step, w // step, step).mean(axis=(1, 3))


def _image_uri(img: np.ndarray, kind: str = "PNG") -> str:
    buffer = io.BytesIO()
    options = {"quality": 88} if kind == "JPEG" else {"optimize": True}
    Image.fromarray(np.clip(np.round(img), 0, 255).astype(np.uint8)).save(buffer, kind, **options)
    return f"data:image/{kind.lower()};base64,{base64.b64encode(buffer.getvalue()).decode()}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _find_repair(info: dict[str, Any]) -> tuple[dict[str, Any], Path] | None:
    """Record of ``repair_seams.py`` next to the input images, if it belongs to them."""
    if not info["inputs"]["ref"]:
        return None
    path = Path(info["inputs"]["ref"]).parent / "repair.json"
    if not path.is_file():
        return None
    repair = json.loads(path.read_text(encoding="utf-8"))
    same = all(
        repair["repaired_sha256"][r] == info["inputs"][f"{r}_sha256"] for r in ("ref", "cur")
    )
    return (repair, path.parent) if same else None


_SHOWN_NOTE = (
    "The page shows the processed images with the image artefacts (seams) repaired. The "
    "predictions were made earlier on the raw images with the image artefacts repaired, on the "
    "same pixel grid."
)


def _processed_images(
    folder: Path, info: dict[str, Any], shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, tuple[dict[str, Any], Path]]:
    """Images of ``repair_seams.py`` cut to the crop of the run, with their record."""
    import tifffile

    path = folder / "repair.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; a folder of repair_seams.py is needed.")
    repair = json.loads(path.read_text(encoding="utf-8"))
    for role in ("ref", "cur"):
        if repair["raw"][role]["sha256"] != info["inputs"][f"{role}_sha256"]:
            raise ValueError(f"{folder} was made from other raw images than the run.")
    images = [tifffile.imread(folder / f"{role}.tif") for role in ("ref", "cur")]
    full = list(info["inputs"]["shape_without_data_bar"])
    if any(list(a.shape) != full for a in images):
        raise ValueError(
            f"the processed images are not {full[0]} x {full[1]} px like the raw ones."
        )
    row, col, *_ = info["options"].get("crop_row_col_rows_cols") or (0, 0)
    images = [a[row : row + shape[0], col : col + shape[1]] for a in images]
    if images[0].shape != tuple(shape):
        raise ValueError("the crop of the run does not fit into the processed images.")
    return images[0], images[1], (repair, folder)


def _raw_offsets(seams: dict[str, Any] | None, shape: list[int]) -> dict[str, list[float]]:
    """Raw minus repaired pixel position, every 64 px along columns and rows."""
    out = {}
    for name, n in (("rows", shape[0]), ("columns", shape[1])):
        a = (seams or {}).get(name)
        offset = np.zeros(n)
        if a and a["status"] == "correct":
            offset = respaced_positions(n, a["phase"], a["jump_px"], a["period_px"]) - np.arange(n)
        out[name] = np.round(offset[::_OFFSET_STEP_PX], 2).tolist()
    return out


def _raw_images(
    sources: dict[str, dict[str, str]], shape: list[int], uq_dir: Path, step: int
) -> dict[str, Any] | None:
    """Whole raw images with the low-texture blocks; ``None`` if the originals are not there."""
    out: dict[str, Any] = {"shape": shape, "step": step, "images": {}, "low_texture": {}}
    for role, source in sources.items():
        path = Path(source["path"]) if source["path"] else None
        if path is None or not path.is_file() or _sha256(path) != source["sha256"]:
            return None
        img = load_gray(path)[: shape[0], : shape[1]].astype(np.float64)
        if img.max() > 255:
            img *= 255 / img.max()
        out["images"][role] = _image_uri(_block_mean(img, step), "JPEG")
        if (uq_dir / f"{role}_maps.npz").is_file():
            with np.load(uq_dir / f"{role}_maps.npz") as z:
                out["low_texture"][role] = z["low_texture"].astype(int).tolist()
                out["x_edges"], out["y_edges"] = z["x_edges"].tolist(), z["y_edges"].tolist()
    return out


def _load_final(run: Path, fields: FieldSet, shape: tuple[int, ...]) -> FinalField | None:
    """Final field of the workflow (``final/final.npz``), if the run has one."""
    path = run / "final" / "final.npz"
    if not path.is_file():
        return None
    final = FinalField.load(path)
    if final.shape != tuple(shape) or final.model not in fields.names:
        raise ValueError(f"{path} does not belong to the fields of this run.")
    return final


def _final_round_trip(
    final: FinalField, fields: FieldSet, maps: dict[str, np.ndarray], tau_px: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Checked pixels, review flag and round-trip error (px) of the chosen model."""
    if "member_fb_px" in maps:
        fb = maps["member_fb_px"][list(fields.names).index(final.model)]
    elif len(fields.names) == 1:
        fb = maps["fb_px"]
    else:  # inverse of the consistency score 2 ** -(fb / tau) ** 2
        with np.errstate(divide="ignore"):
            fb = tau_px * np.sqrt(-np.log2(final.confidence))
    fb = np.asarray(fb, dtype=np.float64)
    valid = final.valid & np.isfinite(fb)
    return valid, valid & (fb > tau_px), fb


def _uncertainty_layer(a: np.ndarray) -> dict[str, Any]:
    """Layer of an uncertainty map, from 0 up to nearly its largest value.

    The values are rounded to 1/``UNCERTAINTY_LEVELS`` of that range: an uncertainty needs no
    finer steps, and the rounded map compresses about 40 % better.
    """
    finite = a[np.isfinite(a)]
    hi = float(np.percentile(finite, 99.95)) if finite.size else 0.0
    if not hi > 0:
        return encode_layer(a)
    return encode_layer(np.round(a / hi * UNCERTAINTY_LEVELS) * hi / UNCERTAINTY_LEVELS, (0.0, hi))


def _final_summary(
    final: FinalField, valid: np.ndarray, review: np.ndarray, fb: np.ndarray
) -> dict[str, Any]:
    """What the page says about the final field; ``round_trip`` belongs to the chosen model."""
    checked = fb[valid]
    meta = final.metadata
    return {
        "model": final.model,
        "forced": meta.get("forced", False),
        "best_by_rule": meta.get("best_by_rule"),
        "ranking": meta.get("ranking", []),
        "metrics": final.metrics(),
        "strain_window_px": meta["strain_window_px"],
        "uncertainty": meta.get("uncertainty") if final.strain_uncertainty is not None else None,
        "round_trip": {
            "review_pct_valid": 100 * float(review.sum()) / checked.size if checked.size else None,
            "fb_median_px": float(np.median(checked)) if checked.size else None,
            "fb_p95_px": float(np.percentile(checked, 95)) if checked.size else None,
        },
    }


def _prep_apply_seconds(run: Path) -> float | None:
    """Time to apply the chosen filters to the whole pair, without the search for them."""
    path = run / "preprocessing" / "result.json"
    if not path.is_file():
        return None
    processed = json.loads(path.read_text(encoding="utf-8")).get("processed") or {}
    seconds = processed.get("runtime_s")
    return float(seconds) if seconds is not None else None


BACKDROPS = ("reference", "deformed")
"""Image under the maps: the reference, or the deformed image moved back by the common shift."""


def build_payload(
    run: str | Path,
    *,
    pixel_size_nm: float | None = None,
    max_side_px: int = 1600,
    zone_name: str = "flagged zone",
    window: tuple[int, int] | None = None,
    window_px: int | None = None,
    processed: str | Path | None = None,
    backdrop: str = "reference",
) -> dict[str, Any]:
    """Collect everything the page shows from a run folder.

    Parameters
    ----------
    run : path
        Folder written by ``run_rfic.py`` with the reliability analysis (``ai_uq/``). If it has
        the final field (``final/``), the page shows that field, its strain and its uncertainty,
        and the round trip of the chosen model; otherwise the plain mean of the models.
    pixel_size_nm : float, optional
        Size of one image pixel in nm, to show displacements also in µm.
    max_side_px : int
        Maps larger than this keep every n-th pixel; images may be twice as large and are averaged.
        Smaller values make a smaller file. Values keep the unit px of the full image.
    zone_name : str
        What the flagged area is called in the texts, for example ``"crack"``. The software does
        not know what it is; only name it if you have looked at the images.
    window : tuple of int, optional
        (row, column) of the upper left corner of the window at the start. Default: the place with
        the largest flagged area.
    window_px : int, optional
        Side of the movable window in px of the image. Default: 512 px for images larger than
        1024 px, otherwise the whole image.
    processed : path, optional
        Folder of ``repair_seams.py`` made from the same raw images. Its images are shown instead
        of the images of the run, cut to the crop of the run; the predictions stay those of the
        run. The page says so.
    backdrop : {"reference", "deformed"}
        Image under the maps of steps 3 to 5. ``"deformed"`` shows the image under load, moved
        back by the common shift of the window, so that a crack that only opens under load is
        visible; the maps stay at the positions of the reference image.

    Returns
    -------
    dict
        JSON-compatible content of the page.
    """
    import tifffile

    run = Path(run)
    for name in ("run.json", "fields.npz", "ref.tif", "cur.tif"):
        if not (run / name).is_file():
            raise FileNotFoundError(f"{run / name} not found; a folder of run_rfic.py is needed.")
    if not (run / "ai_uq" / "maps.npz").is_file():
        raise FileNotFoundError(
            f"{run} has no ai_uq/maps.npz; repeat run_rfic.py without --no-ai-uq."
        )
    if pixel_size_nm is not None and not pixel_size_nm > 0:
        raise ValueError(f"pixel_size_nm must be positive, got {pixel_size_nm}.")
    if backdrop not in BACKDROPS:
        raise ValueError(f"backdrop must be one of {', '.join(BACKDROPS)}, got {backdrop!r}.")
    if max_side_px < 64:
        raise ValueError(f"max_side_px must be at least 64, got {max_side_px}.")
    info = json.loads((run / "run.json").read_text(encoding="utf-8"))
    uq = json.loads((run / "ai_uq" / "ai_uq.json").read_text(encoding="utf-8"))
    fields = FieldSet.load(run / "fields.npz")
    ref, cur = (tifffile.imread(run / f"{role}.tif") for role in ("ref", "cur"))
    with np.load(run / "ai_uq" / "maps.npz") as z:
        maps = {k: z[k] for k in z.files}
    if not ref.shape == cur.shape == maps["fb_px"].shape == fields.u_px.shape[1:]:
        raise ValueError("runs whose preprocessing changed the pixel grid are not supported.")
    shown_images = None
    if processed is not None:
        shown_images = _processed_images(Path(processed), info, ref.shape)

    dx, dy = uq["registration_offset_xy_px"]
    tau = uq["settings"]["tau_px"]
    final = _load_final(run, fields, ref.shape)
    if final is None:
        valid, review, fb = maps["valid"].astype(bool), maps["review"].astype(bool), maps["fb_px"]
        shown = {"u": maps["u_px"] + dx, "v": maps["v_px"] + dy}
        strain_px = STRAIN_WINDOW_PX
    else:
        valid, review, fb = _final_round_trip(final, fields, maps, tau)
        shown = {"u": final.u_px, "v": final.v_px}
        strain_px = final.metadata["strain_window_px"]
    trusted = [np.where(valid & ~review, shown[c], np.nan) for c in "uv"]
    if min(ref.shape) >= strain_px:
        exx, eyy, exy = (100 * e for e in strain_small(*trusted, strain_px))
    else:
        exx = eyy = exy = np.full(ref.shape, np.nan)

    longest = max(ref.shape)
    image_step = max(1, math.ceil(longest / (2 * max_side_px)))
    step = image_step * max(1, math.ceil(longest / image_step / max_side_px))
    rows, cols = (n // step for n in ref.shape)

    def thin(a: np.ndarray) -> np.ndarray:
        return a[step // 2 :: step, step // 2 :: step][:rows, :cols]

    layers = {}
    for c, members in (("u", fields.u_px), ("v", fields.v_px)):
        for i in range(len(members)):
            layers[f"{c}{i}"] = encode_layer(thin(members[i]))
    for key, e in {"exx": exx, "eyy": eyy, "exy": exy}.items():
        finite = e[np.isfinite(e)]
        limits = tuple(np.percentile(finite, [0.05, 99.95])) if finite.size else None
        layers[key] = encode_layer(thin(e), limits)
    layers["fb"] = encode_layer(thin(np.where(valid, fb, np.nan)), (0, 10 * tau))
    layers["review"] = encode_layer(thin(np.where(valid, review, np.nan)), (0, 1))
    final_info = None
    if final is not None:  # u and v of the chosen model are its own layers u<i>, v<i>
        if final.displacement_uncertainty_px is not None:
            for c, s in zip("uv", final.displacement_uncertainty_px, strict=True):
                layers["s" + c] = _uncertainty_layer(thin(np.where(final.valid, s, np.nan)))
        if final.strain_uncertainty is not None:
            strains = {"exx": exx, "eyy": eyy, "exy": exy}
            for (key, e), s in zip(strains.items(), final.strain_uncertainty, strict=True):
                s = np.where(np.isfinite(e), 100 * s, np.nan)
                layers["s" + key] = _uncertainty_layer(thin(s))
        final_info = _final_summary(final, valid, review, fb)

    size = [n // image_step for n in ref.shape]
    if window_px is not None:
        if not 32 <= window_px:
            raise ValueError(f"window_px must be at least 32, got {window_px}.")
        size = [min(n, window_px // image_step) for n in size]
    elif max(size) > 2 * WINDOW_PX:
        size = [min(n, WINDOW_PX) for n in size]
    if window is not None:
        if not all(
            0 <= w <= n - s * image_step for w, n, s in zip(window, ref.shape, size, strict=True)
        ):
            raise ValueError(f"window {tuple(window)} does not fit into the image {ref.shape}.")
        window = [int(w) // image_step for w in window]

    numbers = {m["name"]: m for m in uq["members"]}
    members = [
        {
            "name": m["name"],
            "parameters": m["num_parameters"],
            "runtime_s": m["runtime_ms"] / 1000,
            "fb_median_px": numbers[m["name"]]["fb_median_px"],
            "review_pct": numbers[m["name"]]["review_pct_valid"],
        }
        for m in info["members"]
    ]
    prep = info["preprocessing"]
    found = shown_images[2] if shown_images else _find_repair(info)
    if shown_images:
        ref, cur = shown_images[:2]
    shape, raw_summary = info["inputs"]["shape_without_data_bar"], info.get("raw_images")
    if found:
        repair, folder = found
        sources, uq_dir, raw_summary = repair["raw"], folder / "raw_uq", repair["raw_images"]
        seams = repair["decision_on_raw_pair"]
        shown = {
            k: {**a, "jump_px": repair["jump_before_px"][k][0]}
            | {"remaining_px": repair["jump_after_px"][k][0]}
            for k, a in seams.items()
            if k in repair["jump_before_px"]
        }
        files_shown = [Path(sources[r]["path"]).name for r in ("ref", "cur")]
    else:
        sources = {
            r: {"path": info["inputs"][r], "sha256": info["inputs"][f"{r}_sha256"]}
            for r in ("ref", "cur")
        }
        seams = shown = prep["artefacts"]
        uq_dir = run / "raw_uq"
        files_shown = [Path(info["inputs"][r] or "array").name for r in ("ref", "cur")]
    kind = "JPEG" if max(ref.shape) > 2 * WINDOW_PX else "PNG"
    raw_step = max(1, math.ceil(max(shape) / (2 * max_side_px)))
    removed = bool(found) or prep["artefacts_removed"]
    return {
        "run": run.resolve().name,
        "files": files_shown,
        "device": info["options"]["device"],
        "map_shape": [rows, cols],
        "map_step": step,
        "image_step": image_step,
        "window_size": size,
        "window": window,
        "full_shape": list(ref.shape),
        "crop": info["options"].get("crop_row_col_rows_cols"),
        "pixel_size_nm": pixel_size_nm,
        "zone_name": zone_name,
        "levels": LEVELS,
        "images": {
            "ref": _image_uri(_block_mean(ref, image_step), kind),
            "cur": _image_uri(_block_mean(cur, image_step), kind),
        },
        "raw_images": _raw_images(sources, shape, uq_dir, raw_step),
        "raw_offset": {
            "every_px": _OFFSET_STEP_PX,
            **_raw_offsets(seams if removed else None, shape),
        },
        "layers": layers,
        "strain_window_px": strain_px,
        "members": members,
        "raw": raw_summary,
        "prep": {
            "mode": "repaired" if found else info["options"]["prep_mode"],
            "seams": shown,
            "seams_removed": removed,
            "filters": prep["filters"]["label"],
            "accepted": prep["agent_accepted"],
            "caveats": prep["caveats"] + ([_SHOWN_NOTE] if shown_images else []),
        },
        "uq": {**uq["metrics"], **(final_info or {}).get("round_trip", {}), "tau_px": tau},
        "final": final_info,
        "runtime_s": info["runtime_s"],
        "prep_apply_s": _prep_apply_seconds(run),
        "backdrop": backdrop,
        "common_shift_px": [dx, dy],
    }


def render_html(payload: dict[str, Any]) -> str:
    """Insert the content into the page template."""
    template = files("rficlib").joinpath("viewer_template.html").read_text(encoding="utf-8")
    if template.count(_PLACEHOLDER) != 1:
        raise RuntimeError("viewer_template.html must contain the placeholder exactly once.")
    text = json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    return template.replace(_PLACEHOLDER, text)


def save_viewer(
    run: str | Path,
    out: str | Path | None = None,
    *,
    pixel_size_nm: float | None = None,
    max_side_px: int = 1600,
    zone_name: str = "flagged zone",
    window: tuple[int, int] | None = None,
    window_px: int | None = None,
    processed: str | Path | None = None,
    backdrop: str = "reference",
) -> Path:
    """Write the page of a run (default ``<run>/viewer.html``) and return its path."""
    out = Path(out) if out is not None else Path(run) / "viewer.html"
    payload = build_payload(
        run,
        pixel_size_nm=pixel_size_nm,
        max_side_px=max_side_px,
        zone_name=zone_name,
        window=window,
        window_px=window_px,
        processed=processed,
        backdrop=backdrop,
    )
    html = render_html(payload)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
