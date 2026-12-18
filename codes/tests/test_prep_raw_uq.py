"""Tests for the raw image stage (rficlib.prep.raw_uq, raw_uq_report, raw_uq.py)."""

import importlib.util
import json
from dataclasses import replace

import numpy as np
import pytest
import tifffile

from rficlib import prep
from rficlib.paths import REPO_ROOT
from rficlib.prep.config import AgentConfig
from rficlib.prep.data import pair_from_arrays, sha256_file
from rficlib.prep.raw_uq import SEM_TAG, RawUQConfig, assess
from rficlib.prep.raw_uq_report import raw_uq_markdown, save_raw_uq


def _noise(sigma, shape=(256, 256), seed=42):
    return 100 + np.random.default_rng(seed).normal(0, sigma, shape)


def _assess(ref, cur=None, **settings):
    pair = pair_from_arrays(ref, ref if cur is None else cur, bit_depth=None)
    return assess(pair, RawUQConfig(**settings))


def _u8(a):
    return np.clip(np.round(a), 0, 255).astype(np.uint8)


# ---- measurements ----------------------------------------------------------------------------


def test_flat_image_is_not_observable():
    raw = _assess(np.full((64, 64), 100, np.uint8))
    m = raw.maps["ref"]
    for k in ("lambda_min", "gradient_rms", "haar_noise", "contrast"):
        assert (m[k] == 0).all()
    assert m["low_texture"].all()  # although the threshold itself is 0
    assert raw.images["ref"]["observability"]["low_texture_area_pct"] == 100


def test_texture_in_one_direction_only_is_not_observable():
    """Vertical stripes: strong gradients, but motion along the stripes cannot be seen."""
    x = np.arange(96)
    stripes = _u8(np.tile(120 + 60 * np.sin(2 * np.pi * x / 8), (96, 1)))
    m = _assess(_u8(_noise(20, (96, 96))), stripes).maps["cur"]
    assert (m["gradient_rms"] > 20).all()
    assert np.allclose(m["lambda_min"], 0, atol=1e-3) and (m["direction_ratio"] < 1e-5).all()
    assert m["low_texture"].all()


def test_proxies_find_white_noise_and_its_part_of_lambda_min():
    im = _assess(_u8(_noise(8))).images["ref"]
    noise = im["quality"]["noise_gl"]
    for value in (noise["haar"]["median"], noise["pca"]["estimate"]):
        assert value == pytest.approx(8, abs=1)
    assert noise["plane_residual"]["median"] == pytest.approx(8, abs=1)
    o = im["observability"]
    assert o["lambda_min_from_noise"] == pytest.approx(o["median_lambda_min"], rel=0.25)


def test_less_noise_alone_counts_as_low_texture():
    """The reason for the noise row in the report."""
    raw = _assess(_u8(_noise(16)), _u8(_noise(8)))
    assert raw.images["ref"]["observability"]["low_texture_area_pct"] < 15
    assert raw.images["cur"]["observability"]["low_texture_area_pct"] == 100
    assert "only less noise" in raw_uq_markdown(raw)


def test_blocks_cover_the_image_once():
    raw = _assess(_u8(_noise(8, (65, 70))))
    m = raw.maps["ref"]
    assert m["n"].sum() == 65 * 70
    assert m["x_edges"].tolist() == [0, 32, 64, 70] and m["y_edges"].tolist() == [0, 32, 64, 65]
    assert np.isnan(m["haar_noise"][-1]).all()  # one row only
    assert np.isnan(m["plane_residual"][-1]).all()


def test_flags():
    img = _u8(_noise(10, (160, 160)))
    img[64:70, 64:70] = 0  # 3.5 % of one block
    img[100, 100] = 255  # 0.1 %
    raw = _assess(img)
    m = raw.maps["ref"]
    assert np.argwhere(m["near_limit"]).tolist() == [[2, 2]]
    assert m["border"].sum() == 25 - 9
    assert (m["flag_any"] == (m["low_texture"] | m["near_limit"] | m["border"])).all()
    assert raw.images["ref"]["quality"]["at_minimum_pct"] == pytest.approx(100 * 36 / 160**2)


def test_limits_follow_the_bit_depth():
    """A 12-bit image with the same relative gray levels gets the same flags."""
    img = _u8(_noise(10, (96, 96)))
    img[40:50, 40:50] = 10
    low = _assess(img)
    pair = pair_from_arrays(*[img.astype(np.uint16) * 16] * 2, bit_depth=12)
    high = assess(pair)
    assert low.maps["ref"]["near_limit"].sum() == 1
    for k in ("near_limit", "low_texture"):
        np.testing.assert_array_equal(low.maps["ref"][k], high.maps["ref"][k])


def test_images_are_only_read_and_must_be_raw():
    pair = pair_from_arrays(_u8(_noise(8)), _u8(_noise(8, seed=1)))
    before = pair.ref.copy(), pair.cur.copy()
    a, b = assess(pair), assess(pair)
    assert a.to_dict() == b.to_dict()
    np.testing.assert_array_equal(pair.ref, before[0])
    np.testing.assert_array_equal(pair.cur, before[1])
    with pytest.raises(ValueError, match="raw pair"):
        assess(replace(pair, metadata={"artefacts": {}}))


def test_settings():
    for bad in (
        {"block_px": 2},
        {"dark_gl8": 251},
        {"texture_quantile": 0},
        {"pca_max_patches": 10},
        {"border_px": -1},
    ):
        with pytest.raises(ValueError):
            RawUQConfig(**bad)
        with pytest.raises(ValueError):
            AgentConfig.from_dict({"raw_uq": bad})
    cfg = AgentConfig.load(REPO_ROOT / "codes" / "configs" / "prep_default.yaml")
    assert cfg.raw_uq == RawUQConfig()


# ---- files -----------------------------------------------------------------------------------


@pytest.fixture
def files(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    paths = [folder / "ref image.tif", folder / "cur.tif"]
    for seed, path in enumerate(paths):
        tifffile.imwrite(path, _u8(_noise(12, (128, 160), seed)))
    return paths


def test_saved_files(files, tmp_path):
    raw = prep.assess_raw(prep.load_pair(*files))
    out = save_raw_uq(raw, tmp_path / "out")
    assert {p.name for p in out.iterdir()} == {
        "raw_uq.json",
        "report.md",
        "ref_maps.npz",
        "cur_maps.npz",
        "ref_blocks.csv",
        "cur_blocks.csv",
        "quality.png",
        "observability.png",
    }
    d = json.loads((out / "raw_uq.json").read_text(), parse_constant=pytest.fail)  # no NaN
    assert d["images"]["ref"]["file"]["name"] == "ref image.tif"
    assert d["images"]["ref"]["file"]["sha256"] == sha256_file(files[0])
    assert d["images"]["ref"]["file"]["sem"] == {}
    with np.load(out / "cur_maps.npz", allow_pickle=False) as npz:
        np.testing.assert_array_equal(npz["lambda_min"], raw.maps["cur"]["lambda_min"])
    assert len((out / "ref_blocks.csv").read_text().splitlines()) == 1 + 4 * 5


def test_sem_settings_are_read_from_the_file(files, monkeypatch):
    class Tag:
        value = {"ap_image_pixel_size": ("Image Pixel Size", 37.22, "nm"), "other": (1,)}

    real = tifffile.TiffTags.get
    monkeypatch.setattr(
        tifffile.TiffTags,
        "get",
        lambda self, code, *a, **k: Tag() if code == SEM_TAG else real(self, code, *a, **k),
    )
    raw = assess(prep.load_pair(*files))
    sem = raw.images["ref"]["file"]["sem"]
    assert sem == {"ap_image_pixel_size": ["Image Pixel Size", 37.22, "nm"]}


def test_command_line(files, tmp_path, capsys):
    spec = importlib.util.spec_from_file_location(
        "raw_uq_script", REPO_ROOT / "codes" / "scripts" / "raw_uq.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    before = [sha256_file(p) for p in files]
    out = tmp_path / "out"
    assert script.main([*map(str, files), "--out", str(out)]) == 0
    assert "## Observability" in capsys.readouterr().out and (out / "raw_uq.json").is_file()
    for bad in (out, files[0].parent / "new"):  # not empty, beside the images
        with pytest.raises(SystemExit):
            script.main([*map(str, files), "--out", str(bad)])
    assert before == [sha256_file(p) for p in files]
    assert len(list(files[0].parent.iterdir())) == 2
