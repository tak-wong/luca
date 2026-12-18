"""Tests for the conditional artefact removal: corrected only if needed, untouched otherwise."""

import json

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, map_coordinates

from rficlib import prep
from rficlib.artefacts import find_seams, respaced_positions
from rficlib.prep.agent import CalibratedPipeline, PreprocessingAgent
from rficlib.prep.artefacts import is_corrected
from rficlib.prep.config import AgentConfig
from rficlib.prep.data import load_sequence, pair_from_arrays
from rficlib.prep.pipeline import Pipeline

SHAPE = (640, 768)
PERIOD = 128
PHASE_COL, PHASE_ROW = 123, 0
SHIFT = (14.0, -12.0)


def _images(
    gap=(0.5, 0.3),
    shift=SHIFT,
    period=PERIOD,
    phase_cur=(PHASE_COL, PHASE_ROW),
    brightness=0.0,
    crack_px=0.0,
    seed=0,
):
    """Speckle pair whose sensor skips ``gap`` (columns, rows) px of the scene at every seam.

    The scene moves by ``shift``; below the middle row by ``crack_px`` more in y.
    """
    rng = np.random.default_rng(seed)
    pad = 40
    scene = gaussian_filter(rng.normal(size=(SHAPE[0] + 2 * pad, SHAPE[1] + 2 * pad)), 1.6)
    scene = 120 + 30 * scene / scene.std()

    def sample(d, phases, crack):
        out_xy = []
        seam = np.zeros(SHAPE)
        for k, n in ((0, SHAPE[1]), (1, SHAPE[0])):
            x = np.arange(n, dtype=float)
            ph = phases[k] % period
            out_xy.append(x + gap[k] * np.floor((x - ph) / period + 1) - d[k] + pad)
            line = np.where(x % period == ph, brightness, 0.0)
            seam += line if k == 0 else line[:, None]
        yy, xx = np.meshgrid(out_xy[1], out_xy[0], indexing="ij")
        yy = np.where(np.arange(SHAPE[0])[:, None] > SHAPE[0] // 2, yy - crack, yy)
        return map_coordinates(scene, [yy, xx], order=3) + seam + rng.normal(0, 2.0, SHAPE)

    ref = sample((0, 0), (PHASE_COL, PHASE_ROW), 0.0)
    cur = sample(shift, phase_cur, crack_px)
    return [np.clip(a, 0, 255).round().astype(np.uint8) for a in (ref, cur)]


def _pair(**kwargs):
    return pair_from_arrays(*_images(**kwargs))


@pytest.fixture(scope="module")
def seamed():
    pair = _pair()
    screening = prep.screen_artefacts(pair)
    return pair, screening, prep.remove_artefacts(pair, screening)


def _field(pair, step=16):
    return prep.evaluate(
        Pipeline(["register_translation"]).apply(pair),
        "subset_dic",
        grid_step_px=step,
        margin_px=32,
        subset_px=21,
        search_px=4,
    )


def _statuses(screening):
    return screening.columns.status, screening.rows.status


def test_jump_is_found_and_removed(seamed):
    pair, s, fixed = seamed
    assert _statuses(s) == ("correct", "correct")
    assert (s.columns.period_px, s.columns.phase, s.rows.phase) == (PERIOD, PHASE_COL, PHASE_ROW)
    assert s.columns.jump_px == pytest.approx(0.5, abs=0.08)
    assert s.rows.jump_px == pytest.approx(0.3, abs=0.08)
    assert is_corrected(fixed) and not is_corrected(pair)
    assert fixed.shape == pair.shape and fixed.ref.dtype == np.float32


def test_known_field_is_recovered_better(seamed):
    pair, _, fixed = seamed
    err = []
    for p in (pair, fixed):
        m = _field(p)
        assert m.valid.mean() > 0.9
        err.append([np.sqrt(np.nanmean((m.u - 14) ** 2)), np.sqrt(np.nanmean((m.v + 12) ** 2))])
    assert err[1][0] < 0.4 * err[0][0]
    assert err[1][1] < 0.5 * err[0][1]


def test_clean_pair_is_returned_unchanged():
    pair = _pair(gap=(0.0, 0.0))
    s = prep.screen_artefacts(pair)
    assert _statuses(s) == ("not_needed", "not_needed")
    assert s.conclusive and not s.needed and not s.warnings()
    assert prep.remove_artefacts(pair) is pair


@pytest.mark.parametrize("seed", range(1, 6))
def test_no_false_alarm_on_clean_speckle(seed):
    s = prep.screen_artefacts(_pair(gap=(0.0, 0.0), seed=seed))
    assert _statuses(s) == ("not_needed", "not_needed")


def test_brightness_seams_are_not_corrected():
    pair = _pair(gap=(0.0, 0.0), brightness=12.0)
    s = prep.screen_artefacts(pair)
    assert _statuses(s) == ("no_jump", "no_jump")
    assert prep.remove_artefacts(pair, s) is pair


def test_small_displacement_is_not_measurable():
    pair = _pair(shift=(3.0, -2.0))
    s = prep.screen_artefacts(pair)
    assert _statuses(s) == ("not_measurable", "not_measurable")
    assert not s.conclusive and len(s.warnings()) == 2
    assert prep.remove_artefacts(pair, s) is pair


def test_seams_at_different_positions_are_not_corrected():
    pair = _pair(phase_cur=(PHASE_COL - 14, PHASE_ROW + 12))  # one image was shifted before
    s = prep.screen_artefacts(pair)
    assert _statuses(s) == ("inconsistent", "inconsistent")
    assert prep.remove_artefacts(pair, s) is pair


@pytest.mark.parametrize("gap", [0.0, 0.5])
def test_one_strong_edge_neither_hides_nor_fakes_seams(gap):
    """As in the example TIFFs: a dark margin is left above the removed data bar."""
    ref, cur = _images(gap=(gap, gap))
    for img in (ref, cur):
        img[-8:] = 0
    s = prep.screen_artefacts(pair_from_arrays(ref, cur))
    assert _statuses(s) == (("correct", "correct") if gap else ("not_needed", "not_needed"))


def test_only_the_affected_direction_is_corrected():
    pair = _pair(gap=(0.5, 0.0))
    s = prep.screen_artefacts(pair)
    assert _statuses(s) == ("correct", "not_needed")
    fixed = prep.remove_artefacts(pair, s)
    x, y = prep.to_raw_points(fixed, [700.0], [600.0])
    assert x[0] < 699 and y[0] == 600.0


def test_weak_seams_are_reported_but_not_corrected(seamed):
    """Below the threshold, but at the same place in both images: as in small crops."""
    pair = seamed[0]
    s = prep.screen_artefacts(pair, prep.ArtefactConfig(min_z=1000.0))
    assert _statuses(s) == ("unclear", "unclear")
    assert len(s.warnings()) == 2 and not s.conclusive
    assert prep.remove_artefacts(pair, s) is pair


def test_other_period():
    s = prep.screen_artefacts(_pair(period=64))
    assert _statuses(s) == ("correct", "correct")
    assert s.columns.period_px == s.rows.period_px == 64
    assert s.columns.phase == PHASE_COL % 64


def test_crack_jump_is_preserved():
    pair = _pair(crack_px=2.0)
    fixed = prep.remove_artefacts(pair)
    assert is_corrected(fixed)
    m = _field(fixed)
    rows = m.grid.mesh()[1][:, 0]
    upper, lower = (np.nanmedian(m.v[sel]) for sel in (rows < 280, rows > 360))
    assert lower - upper == pytest.approx(2.0, abs=0.05)


def test_points_mask_and_crop(seamed):
    pair, s, fixed = seamed
    # the last seam before column 700 is the fifth: five jumps are passed
    x, y = prep.to_raw_points(fixed, [0.0, 700.0], [0.0, 0.0])
    assert x[0] == 0 and x[1] == pytest.approx(700 - 5 * s.columns.jump_px, abs=1e-6)
    sub = fixed.crop(slice(100, 400), slice(200, 600))
    np.testing.assert_allclose(prep.to_raw_points(sub, [500.0], [10.0])[0], x[1])
    np.testing.assert_array_equal(prep.to_raw_points(pair, [5.0], [6.0]), [[5.0], [6.0]])
    masked = pair_from_arrays(pair.ref, pair.cur)
    masked.mask = np.ones(SHAPE, bool)
    masked.mask[:, 650:] = False
    out = prep.remove_artefacts(masked, s)
    edge = int(np.flatnonzero(~out.mask[300])[0])
    assert edge == pytest.approx(650 + 5 * s.columns.jump_px, abs=1.5)


def test_not_corrected_twice_and_serialisable(seamed):
    pair, s, fixed = seamed
    assert prep.remove_artefacts(fixed, s) is fixed
    back = prep.ArtefactScreening.from_dict(json.loads(json.dumps(s.to_dict())))
    np.testing.assert_array_equal(prep.remove_artefacts(pair, back).ref, fixed.ref)
    json.dumps(fixed.describe())


def test_earlier_decision_needs_the_same_seams(seamed):
    clean = _pair(gap=(0.0, 0.0))
    assert prep.remove_artefacts(clean, seamed[1]) is clean


def test_respaced_positions_and_small_images():
    pos = respaced_positions(300, 100, 0.5, 128)
    assert pos[0] == 0 and pos[99] == 99
    assert pos[110] == pytest.approx(109.5) and pos[299] == pytest.approx(298.0)
    with pytest.raises(ValueError, match="above -1"):
        respaced_positions(300, 100, -1.0)
    assert find_seams(np.zeros((100, 100)), 1, [64, 128]) is None
    assert find_seams(np.full((300, 300), 7.0), 1, [64]).z == 0  # no texture


def _agent(enabled=True):
    return PreprocessingAgent(
        AgentConfig.from_dict(
            {
                "artefacts": {"enabled": enabled},
                "calibration": {"n_calibration": 1, "n_validation": 2, "crop_px": 112},
                "search": {"operators": ["gaussian"], "max_steps": 1, "top_k": 1},
                "budget": {"max_evaluations": 3, "refine_trials": 0},
                "proxy_max_side_px": 256,
            }
        )
    )


def test_agent_corrects_first_and_records_it(seamed, tmp_path):
    pair, s, fixed = seamed
    r = _agent().run(pair)
    assert r.artefacts_removed and r.artefacts == s
    assert r.diagnosis.findings[0].code == "artefacts"
    assert r.diagnosis.findings[0].severity == "action"
    np.testing.assert_array_equal(r.processed.source.ref, fixed.ref)
    out = r.save(tmp_path / "run")
    assert "removed from both images" in (out / "report.md").read_text()
    assert json.loads((out / "transform.json").read_text())["artefacts"]["needed"]
    # the saved calibration repeats the correction on the raw pair
    again = prep.apply(pair, out / "calibrated.json")
    np.testing.assert_array_equal(again.ref, r.processed.ref)
    # files written before this step existed still load
    old = json.loads((out / "calibrated.json").read_text())
    del old["artefacts"]
    assert not is_corrected(CalibratedPipeline.from_dict(old).apply(pair).source)


def test_agent_leaves_clean_pair_alone():
    pair = _pair(gap=(0.0, 0.0))
    auto, off = _agent().run(pair), _agent(enabled=False).run(pair)
    assert not auto.artefacts_removed and auto.diagnosis.findings[0].severity == "info"
    assert off.artefacts is None
    assert auto.final == off.final
    np.testing.assert_array_equal(auto.processed.cur, off.processed.cur)


def test_sequence_uses_one_correction_for_all_frames():
    """Frame 1 moves too little to measure the jump; frame 2 decides for both."""
    ref, small = _images(shift=(3.0, -2.0))
    _, large = _images()
    out = _agent().process_sequence(load_sequence([ref, small, large]))
    assert [f["artefacts_removed"] for f in out.frames] == [True, True]
    used = {json.dumps(c.calibrated.artefacts) for c in out.calibrations}
    assert len(used) == 1
