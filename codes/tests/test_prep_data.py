"""Tests for rficlib.prep: data loading (Module A) and coordinate transforms."""

import json

import numpy as np
import pytest
import tifffile
from scipy import ndimage as ndi

from rficlib.prep.data import (
    ImageFormatError,
    infer_intensity,
    load_pair,
    load_sequence,
    pair_from_arrays,
)
from rficlib.prep.transforms import (
    AffineTransform,
    IdentityTransform,
    PairTransform,
    ScaleTransform,
    TranslationTransform,
)


def _speckle(shape=(64, 80), seed=0):
    rng = np.random.default_rng(seed)
    img = ndi.gaussian_filter(rng.standard_normal(shape), 1.5)
    return (img - img.min()) / np.ptp(img)


def test_intensity_inference_8_and_16_bit():
    a8 = (_speckle() * 200).astype(np.uint8)
    im = infer_intensity([a8, a8])
    assert (im.nominal_min, im.nominal_max, im.bit_depth) == (0.0, 255.0, 8)
    a16 = (_speckle() * 3000).astype(np.uint16)
    im16 = infer_intensity([a16, a16 + 10])
    assert im16.bit_depth == 12 and im16.nominal_max == 4095.0 and im16.source == "inferred"
    assert infer_intensity([a16], bit_depth=16).nominal_max == 65535.0


def test_no_per_image_autoscaling():
    dark = (_speckle(seed=1) * 100).astype(np.uint8)
    bright = (_speckle(seed=2) * 250).astype(np.uint8)
    pair = pair_from_arrays(dark, bright)
    np.testing.assert_array_equal(pair.ref, dark.astype(np.float32))
    np.testing.assert_array_equal(pair.cur, bright.astype(np.float32))
    n = pair.intensity.normalized(pair.cur)
    assert n.max() <= 1.0
    np.testing.assert_allclose(pair.intensity.from_normalized(n), pair.cur, atol=1e-4)


def test_load_pair_from_tiff_files(tmp_path):
    ref = (_speckle(seed=3) * 250).astype(np.uint8)
    cur = np.roll(ref, 2, axis=1)
    tifffile.imwrite(tmp_path / "ref.tif", ref)
    tifffile.imwrite(tmp_path / "cur.tif", cur)
    pair = load_pair(tmp_path / "ref.tif", tmp_path / "cur.tif", pixel_size_um=0.5)
    assert pair.shape == ref.shape and pair.ref.dtype == np.float32
    np.testing.assert_array_equal(pair.ref, ref)
    assert pair.ref_record.sha256 and pair.ref_record.stored_dtype == "uint8"
    json.dumps(pair.describe())


def test_multipage_rgb_npy_and_row_exclusion(tmp_path):
    a = (_speckle(seed=4) * 250).astype(np.uint8)
    b = (_speckle(seed=5) * 250).astype(np.uint8)
    tifffile.imwrite(tmp_path / "stack.tif", np.stack([a, b]))
    np.save(tmp_path / "b.npy", b)
    tifffile.imwrite(tmp_path / "rgb.tif", np.repeat(a[..., None], 3, axis=2), photometric="rgb")
    p = load_pair(tmp_path / "stack.tif", tmp_path / "stack.tif", ref_page=0, cur_page=1)
    np.testing.assert_array_equal(p.cur, b)
    p2 = load_pair(tmp_path / "rgb.tif", tmp_path / "b.npy", exclude_rows_from=50)
    np.testing.assert_array_equal(p2.ref, a[:50])
    assert p2.shape == (50, a.shape[1])


def test_incompatible_pairs_are_rejected():
    with pytest.raises(ImageFormatError):
        pair_from_arrays(np.zeros((10, 12), np.uint8), np.zeros((12, 10), np.uint8))
    with pytest.raises(ImageFormatError):
        pair_from_arrays(np.zeros((10, 12), np.uint8), np.zeros((10, 12), np.uint16))


def test_nonfinite_pixels_are_replaced_and_masked():
    ref = _speckle().astype(np.float32)
    ref[5, 7] = np.nan
    p = pair_from_arrays(ref, _speckle(seed=9).astype(np.float32))
    assert np.isfinite(p.ref).all()
    assert p.mask is not None and not p.mask[5, 7] and p.mask[0, 0]


def test_crop_records_origin_and_copies():
    ref = (_speckle(seed=6) * 250).astype(np.uint8)
    p = pair_from_arrays(ref, ref)
    c = p.crop(slice(10, 40), slice(5, 45)).crop(slice(2, 12), slice(1, 11))
    assert c.shape == (10, 10)
    assert tuple(c.metadata["crop_origin_xy"]) == (6, 12)
    c.ref[:] = 0
    assert p.ref.max() > 0


def test_sequence_pair_modes():
    frames = [(_speckle(seed=s) * 250).astype(np.uint8) for s in range(3)]
    seq = load_sequence(frames)
    assert len(seq) == 3
    p = seq.pair(2)
    np.testing.assert_array_equal(p.ref, frames[0])
    np.testing.assert_array_equal(p.cur, frames[2])
    np.testing.assert_array_equal(seq.pair(2, mode="incremental").ref, frames[1])
    with pytest.raises(ValueError):
        seq.pair(0, mode="incremental")


def test_scale_transform_uses_pixel_centres():
    t = ScaleTransform(2.0)
    xp, _ = t.to_processed(np.array([-0.5, 0.5, 1.5]), np.zeros(3))
    np.testing.assert_allclose(xp, [-0.5, 0.0, 0.5])
    x, _ = t.to_original(xp, np.zeros(3))
    np.testing.assert_allclose(x, [-0.5, 0.5, 1.5])
    assert t.scale_factor == 2.0


def test_registration_shift_is_added_back():
    # registration: cur_p(x) = cur(x + d); u measured on the processed pair is u - d
    pt = PairTransform(IdentityTransform(), TranslationTransform(5.0, -3.0))
    u, v = pt.displacement_to_original(
        np.array([10.0]), np.array([20.0]), np.array([0.25]), np.array([-0.5])
    )
    np.testing.assert_allclose([u[0], v[0]], [5.25, -3.5])


def test_scale_and_translation_compose_and_serialise():
    pt = PairTransform(ScaleTransform(2.0), ScaleTransform(2.0)).then(
        PairTransform(IdentityTransform(), TranslationTransform(1.0, 0.0))
    )
    x, y = np.array([40.0]), np.array([30.0])
    u, v = pt.displacement_to_original(x, y, np.array([0.5]), np.array([0.0]))
    # 0.5 measured + 1.0 registered = 1.5 processed px = 3 original px
    np.testing.assert_allclose(u, [3.0])
    np.testing.assert_allclose(v, [0.0], atol=1e-12)
    rt = PairTransform.from_dict(json.loads(json.dumps(pt.to_dict())))
    np.testing.assert_allclose(
        rt.displacement_to_original(x, y, np.array([0.5]), np.array([0.0]))[0], [3.0]
    )
    assert pt.ref.scale_factor == 2.0


def test_affine_transform_from_displacement_round_trip():
    g = np.array([[1e-2, 2e-3], [-1e-3, 5e-3]])
    t, c = (2.0, -1.0), (50.0, 40.0)
    a = AffineTransform.from_displacement(t, g, c)
    xp, yp = np.array([10.0, 90.0]), np.array([5.0, 70.0])
    x, y = a.to_original(xp, yp)
    np.testing.assert_allclose(x, xp + t[0] + g[0, 0] * (xp - c[0]) + g[0, 1] * (yp - c[1]))
    np.testing.assert_allclose(y, yp + t[1] + g[1, 0] * (xp - c[0]) + g[1, 1] * (yp - c[1]))
    xb, yb = a.to_processed(x, y)
    np.testing.assert_allclose(np.stack([xb, yb]), np.stack([xp, yp]), atol=1e-10)
