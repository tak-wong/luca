"""Tests for rficlib.prep: quality characterisation (B), operators (C) and pipelines."""

import json

import numpy as np
import pytest
from scipy import ndimage as ndi

from rficlib.prep.data import pair_from_arrays
from rficlib.prep.estimators import SubsetDIC
from rficlib.prep.evaluation import EvaluationGrid, measure
from rficlib.prep.ops import REGISTRY, OpSpec, get_operator
from rficlib.prep.pipeline import Pipeline
from rficlib.prep.quality import (
    characterize_pair,
    fingerprint,
    fingerprint_change,
    noise_sigma,
    relative_blur_sigma,
    speckle_size_px,
)
from rficlib.prep.synthetic import make_dot_case
from rficlib.synthetic import fourier_shift, gaussian_dots


@pytest.fixture(scope="module")
def case():
    return make_dot_case("t", "test", 0, shape=(160, 160), noise_sigma=4.0, supersample=1)


def test_noise_estimate_on_known_noise():
    rng = np.random.default_rng(1)
    _, xx = np.mgrid[0:256, 0:256]
    smooth = 100 + 20 * np.sin(xx / 40.0)
    for s in (2.0, 8.0):
        est = noise_sigma(smooth + s * rng.standard_normal(smooth.shape))
        assert abs(est - s) / s < 0.1


def test_speckle_size_and_blur_sign(case):
    size = speckle_size_px(case.ref, noise_sigma(case.ref))
    assert 2.5 < size < 5.0  # dots of 3.5 px diameter
    blurred = ndi.gaussian_filter(case.ref, 1.5)
    assert relative_blur_sigma(case.ref, blurred) > 0.7  # current blurrier: positive
    assert relative_blur_sigma(blurred, case.ref) < -0.7


def test_characterize_pair_reports_origin_and_motion(case):
    rep = characterize_pair(case.as_pair())
    ut, vt = case.truth.image_motion(np.array([79.5]), np.array([79.5]))
    assert abs(rep.pair["translation"]["dx_px"] - ut[0]) < 0.5
    assert abs(rep.pair["translation"]["dy_px"] - vt[0]) < 0.5
    for sec in ("noise", "speckle", "contrast", "sharpness"):
        assert rep.ref[sec]["kind"] in ("measured", "estimated")
    json.dumps(rep.to_dict())


def test_fingerprint_change_detects_new_noise_level(case):
    rng = np.random.default_rng(2)
    a = fingerprint(case.ref)
    b = fingerprint(case.ref + 12 * rng.standard_normal(case.ref.shape))
    assert not fingerprint_change(a, a)["changed"]
    ch = fingerprint_change(a, b)
    assert ch["changed"] and any("noise_sigma" in r for r in ch["reasons"])


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_operator_contract(name, case):
    pair = case.as_pair()
    ref0, cur0 = pair.ref.copy(), pair.cur.copy()
    spec = OpSpec.create(name)
    p1 = Pipeline([spec]).apply(pair)
    p2 = Pipeline([spec]).apply(pair)
    np.testing.assert_array_equal(pair.ref, ref0)  # originals untouched
    np.testing.assert_array_equal(pair.cur, cur0)
    np.testing.assert_array_equal(p1.ref, p2.ref)  # deterministic
    np.testing.assert_array_equal(p1.cur, p2.cur)
    assert np.isfinite(p1.ref).all() and np.isfinite(p1.cur).all()
    if name == "rescale":
        assert p1.ref.shape != pair.ref.shape and p1.transform.ref.scale_factor > 1
    else:
        assert p1.ref.shape == pair.ref.shape
    if not get_operator(name).spatial:
        assert p1.transform.is_identity
    assert OpSpec.from_dict(spec.to_dict()) == spec
    json.dumps(p1.to_dict())


def test_parameter_validation():
    with pytest.raises(ValueError):
        OpSpec.create("gaussian", sigma_px=50.0)
    with pytest.raises(ValueError):
        OpSpec.create("gaussian", radius=1)
    with pytest.raises(KeyError):
        get_operator("does_not_exist")


def test_registration_is_composed_back_into_the_field():
    ref = gaussian_dots((160, 160), 1.2, density=0.4, seed=3) * 0.7 + 30
    cur = fourier_shift(ref, 9.3, -7.6)
    pair = pair_from_arrays(ref.astype(np.float32), cur.astype(np.float32))
    est = SubsetDIC(subset_px=21, search_px=3)  # capture range far below the shift
    grid = EvaluationGrid.regular(pair.shape, 16, 40)
    m = measure(Pipeline(["register_translation"]).apply(pair), est, grid)
    ok = m.valid
    assert ok.mean() > 0.9
    np.testing.assert_allclose(np.median(m.u[ok]), 9.3, atol=0.02)
    np.testing.assert_allclose(np.median(m.v[ok]), -7.6, atol=0.02)


def test_rescale_reports_original_pixels():
    ref = gaussian_dots((192, 192), 2.0, density=0.4, seed=4) * 0.7 + 30
    cur = fourier_shift(ref, 1.6, -0.8)
    pair = pair_from_arrays(ref.astype(np.float32), cur.astype(np.float32))
    grid = EvaluationGrid.regular(pair.shape, 16, 40)
    m = measure(Pipeline([("rescale", {"factor": 2.0})]).apply(pair), SubsetDIC(31, 4), grid)
    np.testing.assert_allclose(np.median(m.u[m.valid]), 1.6, atol=0.05)
    np.testing.assert_allclose(np.median(m.v[m.valid]), -0.8, atol=0.05)


def test_mask_artifacts_changes_only_the_roi(case):
    ref = case.ref.copy()
    ref[20:30, 20:30] = 255.0
    pair = pair_from_arrays(ref, case.cur, intensity=case.intensity)
    p = Pipeline([OpSpec.create("mask_artifacts", dilate_px=1)]).apply(pair)
    assert not p.mask[25, 25] and not p.mask[19, 25] and p.mask[80, 80]
    np.testing.assert_array_equal(p.ref, pair.ref)
    np.testing.assert_array_equal(p.cur, pair.cur)


def test_pipeline_rules_and_serialisation(tmp_path, case):
    p = Pipeline(["identity", ("gaussian", {"sigma_px": 0.8}), "unsharp"])
    assert p.n_steps == 2 and p.label().startswith("gaussian")
    assert Pipeline(["gaussian", "register_translation"]).validate()
    assert Pipeline(["rescale", "rescale"]).validate()
    assert not p.validate()
    for suffix in (".json", ".yaml"):
        f = tmp_path / f"p{suffix}"
        p.save(f)
        assert Pipeline.load(f) == p
    with pytest.raises(ValueError):
        Pipeline(["gaussian", "register_translation"]).apply(case.as_pair())


def test_frozen_spec_fixes_noise_relative_parameters(case):
    pp = Pipeline([OpSpec.create("nl_means")]).apply(case.as_pair())
    frozen = pp.frozen.steps[0]
    assert frozen.kwargs["noise_sigma"] is not None and frozen.kwargs["noise_sigma"] > 0
    again = pp.frozen.apply(case.as_pair())
    np.testing.assert_allclose(again.ref, pp.ref, atol=1e-4)
    assert len(pp.records) == 1 and pp.records[0].name == "nl_means"
