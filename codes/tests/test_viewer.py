"""Tests for the interactive page of a run (rficlib.viewer, view_run.py)."""

import base64
import hashlib
import importlib.util
import io
import json
import re

import numpy as np
import pytest
import tifffile
from PIL import Image

from rficlib.ensemble import FieldSet, MemberInfo, Prealign
from rficlib.paths import REPO_ROOT
from rficlib.uncertainty import select_field
from rficlib.viewer import build_payload, decode_layer, encode_layer, render_html, save_viewer

SHAPE = (80, 96)
OFFSET = (3, -2)


def _page_data(html):
    text = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)[1]
    return json.loads(text)


def _member(name):
    values = dict.fromkeys(MemberInfo.__dataclass_fields__)
    values.update(name=name, num_parameters=1_500_000, runtime_ms=1200.0, channels=["u_px", "v_px"])
    return MemberInfo(**values)


@pytest.fixture
def run(tmp_path):
    """Run folder with a linear field (exx = 1 %) and a flagged band with a jump of 10 px in v."""
    folder = tmp_path / "run"
    (folder / "ai_uq").mkdir(parents=True)
    yy, xx = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]].astype(np.float32)
    u, v = 0.01 * xx, np.where(yy > 40, 10.0, 0.0).astype(np.float32)
    review = (yy >= 38) & (yy <= 43)
    valid = np.ones(SHAPE, bool)
    valid[:, -4:] = False
    names = ["model-a", "model-b"]
    stack = np.stack([u + OFFSET[0]] * 2), np.stack([v + OFFSET[1]] * 2)
    blank = np.full_like(stack[0], np.nan)
    members = [_member(n) for n in names]
    prealign = Prealign(OFFSET, None, (0, 0), SHAPE, None, 1.0)
    form = {"format": "rficlib.FieldSet", "format_version": 1}
    FieldSet(*stack, blank, blank, members, prealign, form).save(folder / "fields.npz")
    for role, value in (("ref", 90), ("cur", 120)):
        tifffile.imwrite(folder / f"{role}.tif", np.full(SHAPE, value, np.float32))
    fb = np.where(review, 5.0, 0.1).astype(np.float32)
    np.savez(
        folder / "ai_uq" / "maps.npz",
        u_px=u,
        v_px=v,
        fb_px=fb,
        confidence=2.0 ** -((fb / 0.5) ** 2),
        review=review,
        valid=valid,
        roi=np.ones(SHAPE, bool),
        spread_px=np.zeros(SHAPE, np.float32),
    )
    numbers = {"fb_median_px": 0.1, "fb_p95_px": 5.0, "review_pct_valid": 7.5}
    uq = {
        "settings": {"enabled": True, "tau_px": 0.5},
        "registration_offset_xy_px": OFFSET,
        "metrics": {**numbers, "valid_pct_roi": 95.8, "spread_median_px": 0.0},
        "members": [{"name": n, **numbers} for n in names],
    }
    (folder / "ai_uq" / "ai_uq.json").write_text(json.dumps(uq))
    info = {
        "inputs": {
            "ref": "/secret/folder/a<script>.tif",
            "cur": None,
            "ref_sha256": "0",
            "cur_sha256": "0",
            "shape_without_data_bar": SHAPE,
        },
        "options": {"prep_mode": "none", "device": "cpu", "crop_row_col_rows_cols": None},
        "raw_images": None,
        "preprocessing": {
            "artefacts": None,
            "artefacts_removed": False,
            "filters": {"steps": [], "label": "identity"},
            "agent_accepted": None,
            "caveats": [],
        },
        "fusion": "not implemented yet",
        "runtime_s": {"preprocess": 1.0, "ensemble": 2.0, "ai_uq": 2.0, "total": 5.0},
        "members": [{"name": n, "num_parameters": 1_500_000, "runtime_ms": 1200.0} for n in names],
    }
    (folder / "run.json").write_text(json.dumps(info))
    return folder


def test_layers_keep_values_and_gaps():
    a = np.random.default_rng(0).normal(size=(20, 30))
    a[3, 4:9] = np.nan
    layer = encode_layer(a)
    b = decode_layer(layer, a.shape)
    assert np.array_equal(np.isnan(a), np.isnan(b))
    assert np.nanmax(np.abs(a - b)) <= 0.51 * (layer["hi"] - layer["lo"]) / 4094


def test_layers_without_values_or_contrast():
    assert np.isnan(decode_layer(encode_layer(np.full((4, 5), np.nan)), (4, 5))).all()
    assert np.allclose(decode_layer(encode_layer(np.full((4, 5), 2.0)), (4, 5)), 2.0)
    clipped = decode_layer(encode_layer(np.array([[-9.0, 0.5, 9.0]]), (0, 1)), (1, 3))
    assert np.allclose(clipped, [[0, 0.5, 1]], atol=1e-3)


def test_displacement_contains_the_registration_offset(run):
    p = build_payload(run)
    for key in ("v0", "v1"):
        v = decode_layer(p["layers"][key], SHAPE)
        assert np.allclose([v[5, 5], v[70, 5]], [OFFSET[1], 10 + OFFSET[1]], atol=0.01)


def test_strain_is_left_out_near_flagged_and_invalid_pixels(run):
    p = build_payload(run)
    exx, eyy = (decode_layer(p["layers"][k], SHAPE) for k in ("exx", "eyy"))
    assert np.isnan(exx[28:54]).all()  # flagged rows 38 to 43 plus half a window
    assert np.isfinite(exx[12:27, 12:80]).all()
    assert np.nanmax(np.abs(exx - 1.0)) < 0.01  # percent
    assert np.nanmax(np.abs(eyy)) < 0.01  # the jump does not appear as strain


def test_large_images_are_reduced_but_keep_their_units(run):
    p = build_payload(run, max_side_px=64)
    assert (p["map_step"], p["map_shape"], p["full_shape"]) == (2, [40, 48], list(SHAPE))
    assert (p["image_step"], p["window_size"]) == (1, list(SHAPE))  # images stay sharper
    v = decode_layer(p["layers"]["v0"], (40, 48))
    assert np.isclose(v[35, 5] - v[2, 5], 10, atol=0.01)


def test_window_is_smaller_than_a_large_image(run, monkeypatch):
    monkeypatch.setattr("rficlib.viewer.WINDOW_PX", 32)
    p = build_payload(run, window=(40, 60))
    assert (p["window_size"], p["window"]) == ([32, 32], [40, 60])
    assert build_payload(run)["window"] is None  # the page starts at the largest flagged area
    with pytest.raises(ValueError, match="does not fit"):
        build_payload(run, window=(60, 60))


def test_repaired_pair_is_compared_with_its_raw_images(run, tmp_path):
    """Images of repair_seams.py: the page finds the originals, the jumps and the offsets."""
    folder = tmp_path / "repaired"
    folder.mkdir()
    sources, repaired = {}, {}
    for role, value in (("ref", 80), ("cur", 110)):
        tifffile.imwrite(folder / f"raw_{role}.tif", np.full(SHAPE, value, np.uint8))
        tifffile.imwrite(folder / f"{role}.tif", np.full(SHAPE, value, np.float32))
        raw = folder / f"raw_{role}.tif"
        sources[role] = {"path": str(raw), "sha256": hashlib.sha256(raw.read_bytes()).hexdigest()}
        repaired[role] = hashlib.sha256((folder / f"{role}.tif").read_bytes()).hexdigest()
    axis = {"status": "correct", "period_px": 32, "phase": 0, "jump_px": 0.5}
    repair = {
        "raw": sources,
        "repaired_sha256": repaired,
        "raw_images": None,
        "decision_on_raw_pair": {"needed": True, "columns": axis, "rows": {"status": "no_jump"}},
        "jump_before_px": {"columns": [0.4, 0.01]},
        "jump_after_px": {"columns": [-0.02, 0.01]},
    }
    (folder / "repair.json").write_text(json.dumps(repair))
    info = json.loads((run / "run.json").read_text())
    for role in ("ref", "cur"):
        info["inputs"][role] = str(folder / f"{role}.tif")
        info["inputs"][f"{role}_sha256"] = repaired[role]
    (run / "run.json").write_text(json.dumps(info))
    p = build_payload(run)
    assert p["prep"]["mode"] == "repaired" and p["prep"]["seams_removed"]
    assert p["files"] == ["raw_ref.tif", "raw_cur.tif"]
    assert p["raw_images"]["shape"] == list(SHAPE) and set(p["raw_images"]["images"]) == {
        "ref",
        "cur",
    }
    assert list(p["prep"]["seams"]) == ["columns"]
    seam = p["prep"]["seams"]["columns"]
    assert (seam["jump_px"], seam["remaining_px"]) == (0.4, -0.02)
    assert p["raw_offset"]["rows"] == [0, 0] and p["raw_offset"]["columns"][1] != 0
    # a record that belongs to other images is not used
    repair["repaired_sha256"]["ref"] = "0"
    (folder / "repair.json").write_text(json.dumps(repair))
    assert build_payload(run)["prep"]["mode"] == "none"


def test_missing_originals_are_left_out(run):
    assert build_payload(run)["raw_images"] is None


def test_page_is_self_contained_and_hides_folders(run):
    html = save_viewer(run, zone_name="crack").read_text(encoding="utf-8")
    data = _page_data(html)
    assert data["files"] == ["a<script>.tif", "array"]
    assert "a<script>" not in html  # escaped, so that a file name cannot become markup
    assert data["zone_name"] == "crack"
    assert "/secret/folder" not in html
    links = set(re.findall(r"https?://[^\s\"'<)]+", html))
    assert links == {"http://www.w3.org/2000/svg"}  # a name, not a download
    assert not re.search(r"<(link|img|iframe)\b|\bsrc=|@import", html)


def test_missing_or_unsuitable_runs_are_refused(run):
    with pytest.raises(ValueError, match="pixel_size_nm"):
        build_payload(run, pixel_size_nm=0)
    with pytest.raises(ValueError, match="max_side_px"):
        build_payload(run, max_side_px=1)
    tifffile.imwrite(run / "cur.tif", np.zeros((10, 10), np.float32))
    with pytest.raises(ValueError, match="pixel grid"):
        build_payload(run)
    (run / "ai_uq" / "maps.npz").unlink()
    with pytest.raises(FileNotFoundError, match="no-ai-uq"):
        build_payload(run)
    with pytest.raises(FileNotFoundError, match=r"run\.json"):
        build_payload(run / "ai_uq")


def test_not_a_number_never_reaches_the_page():
    with pytest.raises(ValueError):
        render_html({"x": float("nan")})


def test_command(run, tmp_path, capsys):
    path = REPO_ROOT / "codes" / "scripts" / "view_run.py"
    spec = importlib.util.spec_from_file_location("view_run", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    out = tmp_path / "new" / "page.html"
    assert script.main([str(run), "--out", str(out), "--pixel-size-nm", "37.22"]) == 0
    assert _page_data(out.read_text(encoding="utf-8"))["pixel_size_nm"] == 37.22
    assert "microscope images" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        script.main([str(tmp_path)])


def test_processed_images_replace_those_of_the_run(run, tmp_path):
    """Results of an earlier run, shown on the images of repair_seams.py from the same raw pair."""
    folder = tmp_path / "processed"
    folder.mkdir()
    for role, value in (("ref", 40), ("cur", 200)):
        tifffile.imwrite(folder / f"{role}.tif", np.full(SHAPE, value, np.float32))
    axis = {"status": "correct", "period_px": 32, "phase": 0, "jump_px": 0.5}
    repair = {
        "raw": {r: {"path": f"/nowhere/raw_{r}.tif", "sha256": "0"} for r in ("ref", "cur")},
        "repaired_sha256": {"ref": "1", "cur": "1"},
        "raw_images": None,
        "decision_on_raw_pair": {"needed": True, "columns": axis},
        "jump_before_px": {"columns": [0.4, 0.01]},
        "jump_after_px": {"columns": [-0.02, 0.01]},
    }
    (folder / "repair.json").write_text(json.dumps(repair))
    p = build_payload(run, processed=folder, window_px=32)
    assert p["prep"]["mode"] == "repaired" and "predictions were made" in p["prep"]["caveats"][-1]
    assert p["window_size"] == [32, 32] and p["full_shape"] == list(SHAPE)
    shown = np.array(Image.open(io.BytesIO(base64.b64decode(p["images"]["ref"].split(",")[1]))))
    assert (shown == 40).all()  # the processed image, not the one of the run (90)
    plain = build_payload(run)
    assert plain["layers"]["v0"] == p["layers"]["v0"]  # the predictions stay the same
    repair["raw"]["cur"]["sha256"] = "other"
    (folder / "repair.json").write_text(json.dumps(repair))
    with pytest.raises(ValueError, match="other raw images"):
        build_payload(run, processed=folder)
    with pytest.raises(ValueError, match="window_px"):
        build_payload(run, window_px=8)


def _add_final(run, *, uncertainty=True):
    """Final field of model-b, whose v is 2 px larger than that of model-a.

    The round trip of model-b also fails in a block at rows 5 to 9, columns 60 to 69, which the
    ensemble does not flag.
    """
    fields = FieldSet.load(run / "fields.npz")
    fields.v_px[1] += 2
    fields.save(run / "fields.npz")
    with np.load(run / "ai_uq" / "maps.npz") as z:
        maps = {k: z[k] for k in z.files}
    fb_b = maps["fb_px"].copy()
    fb_b[5:10, 60:70] = 3.0
    maps["member_fb_px"] = np.stack([maps["fb_px"], fb_b])
    np.savez(run / "ai_uq" / "maps.npz", **maps)
    ranking = [
        {"name": "model-b", "consistency_mean": 0.9, "fb_median_px": 0.1, "fb_p95_px": 0.2},
        {"name": "model-a", "consistency_mean": 0.8, "fb_median_px": 0.2, "fb_p95_px": 0.3},
    ]
    final = select_field(
        fields, maps["valid"], ranking=ranking, confidence=2.0 ** -((fb_b / 0.5) ** 2)
    )
    if uncertainty:
        chosen = np.stack([final.u_px, final.v_px])
        final.set_uncertainty(
            {
                "displacement_mean": chosen,
                "displacement_std": np.full_like(chosen, 0.3),
                "strain_mean": final.strain,
                "strain_std": np.full_like(final.strain, 0.002),
            },
            (2, 1, 2),
            31,
            "field_uq_joint",
        )
    (run / "final").mkdir()
    final.save(run / "final" / "final.npz")
    return final


def test_without_final_field_the_page_shows_the_mean(run):
    p = build_payload(run)
    assert p["final"] is None
    assert p["strain_window_px"] == 21
    assert not {"su", "sv", "sexx"} & set(p["layers"])


def test_final_field_replaces_the_mean(run):
    final = _add_final(run)
    p = build_payload(run)
    f = p["final"]
    assert (f["model"], f["forced"], f["best_by_rule"]) == ("model-b", False, "model-b")
    assert [r["name"] for r in f["ranking"]] == ["model-b", "model-a"]
    assert f["uncertainty"] == {"source": "field_uq_joint", "counts_raw_prep_ai": [2, 1, 2]}
    assert p["strain_window_px"] == 31
    # the page takes u and v of the chosen model from its own layers
    v = decode_layer(p["layers"]["v1"], SHAPE)
    assert np.allclose(v[5, 5], final.v_px[5, 5], atol=0.01)
    # flag and round trip are those of the chosen model, not of the ensemble
    review = decode_layer(p["layers"]["review"], SHAPE)
    assert (review[5:10, 60:70] == 1).all() and (review[5:10, 10:20] == 0).all()
    checked = final.valid & np.isfinite(final.confidence)
    flagged = checked & (final.confidence < 0.5)
    assert np.isclose(p["uq"]["review_pct_valid"], 100 * flagged.sum() / checked.sum())
    # strain of the final field, left out near its flagged pixels
    exx = decode_layer(p["layers"]["exx"], SHAPE)
    assert np.nanmax(np.abs(exx - 1.0)) < 0.01  # percent
    assert np.isnan(exx[5:10, 60:70]).all() and np.isnan(exx[24:58]).all()
    finite = np.isfinite(exx)
    assert finite.any()
    assert np.allclose(exx[finite], 100 * final.strain[0][finite], atol=0.01)
    # uncertainty: 0.3 px and 0.2 %, strain uncertainty only where the strain is shown
    su = decode_layer(p["layers"]["su"], SHAPE)
    assert np.allclose(su[final.valid], 0.3, atol=0.01)
    assert np.isnan(su[~final.valid]).all()
    sexx = decode_layer(p["layers"]["sexx"], SHAPE)
    assert np.array_equal(np.isfinite(sexx), finite)
    assert np.allclose(sexx[finite], 0.2, atol=0.01)


def test_final_field_without_uncertainty(run):
    _add_final(run, uncertainty=False)
    p = build_payload(run)
    assert p["final"]["model"] == "model-b"
    assert p["final"]["uncertainty"] is None
    assert not {"su", "sv", "sexx", "seyy", "sexy"} & set(p["layers"])


def test_final_field_of_another_run_is_refused(run):
    final = _add_final(run)
    final.u_px = final.u_px[:-1]
    final.save(run / "final" / "final.npz")
    with pytest.raises(ValueError, match="does not belong"):
        build_payload(run)


def test_preprocessing_time_is_that_of_applying_the_filters(run):
    assert build_payload(run)["prep_apply_s"] is None  # no record of the preprocessing
    (run / "preprocessing").mkdir()
    record = {"optimization": {"seconds": 118.0}, "processed": {"runtime_s": 2.4}}
    (run / "preprocessing" / "result.json").write_text(json.dumps(record))
    assert build_payload(run)["prep_apply_s"] == 2.4


def test_maps_can_lie_over_the_deformed_image(run):
    p = build_payload(run)
    assert (p["backdrop"], p["common_shift_px"]) == ("reference", list(OFFSET))
    assert build_payload(run, backdrop="deformed")["backdrop"] == "deformed"
    with pytest.raises(ValueError, match="backdrop"):
        build_payload(run, backdrop="cur")
