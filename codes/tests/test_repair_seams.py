"""Tests for the seam repair of a pair that was filtered and registered earlier."""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, map_coordinates

from rficlib.prep.data import pair_from_arrays
from rficlib.prep.repair import repair_processed_pair, undo_shift

SHAPE = (640, 768)
PERIOD = 128
PHASES = (123, 0)  # columns, rows
SHIFT = (14, -12)  # dx, dy of the second image


def _recorded(gap, seed=0):
    """Speckle pair moved by SHIFT; the sensor skips ``gap`` (columns, rows) px at every seam."""
    rng = np.random.default_rng(seed)
    pad = 40
    scene = gaussian_filter(rng.normal(size=(SHAPE[0] + 2 * pad, SHAPE[1] + 2 * pad)), 1.6)
    scene = 120 + 30 * scene / scene.std()

    def sample(d):
        x, y = (
            np.arange(n) + gap[k] * np.floor((np.arange(n) - PHASES[k]) / PERIOD + 1) - d[k] + pad
            for k, n in ((0, SHAPE[1]), (1, SHAPE[0]))
        )
        img = map_coordinates(scene, np.meshgrid(y, x, indexing="ij"), order=3)
        return np.clip(img + rng.normal(0, 2.0, SHAPE), 0, 255).round().astype(np.uint8)

    return sample((0, 0)), sample(SHIFT)


def _processed(ref, cur):
    """Light filter, then registration of the second image, as it was done before saving."""
    ref, cur = (gaussian_filter(a.astype(np.float32), 0.6) for a in (ref, cur))
    dx, dy = SHIFT
    return ref, np.roll(cur, (-dy, -dx), axis=(0, 1))


@pytest.fixture(scope="module")
def images():
    raw = _recorded((0.5, 0.3))
    return raw, _processed(*raw)


def test_undo_shift_is_the_inverse_of_the_registration(images):
    (_, cur), (_, registered) = images
    expected = gaussian_filter(cur.astype(np.float32), 0.6)
    np.testing.assert_array_equal(undo_shift(registered, SHIFT), expected)
    with pytest.raises(ValueError, match="integer"):
        undo_shift(registered, (0.5, 0))


def test_seams_of_a_registered_pair_are_removed(images):
    raw, processed = images
    copies = [a.copy() for a in (*raw, *processed)]
    result = repair_processed_pair(pair_from_arrays(*processed), pair_from_arrays(*raw), SHIFT)
    assert result.before_px["columns"][0] == pytest.approx(0.5, abs=0.1)
    assert result.before_px["rows"][0] == pytest.approx(0.3, abs=0.1)
    for value, _ in result.after_px.values():
        assert abs(value) < 0.1
    assert result.pair.shape == SHAPE
    for before, after in zip(copies, (*raw, *processed), strict=True):
        np.testing.assert_array_equal(before, after)  # inputs are only read
    summary = result.to_dict()
    assert set(summary["jump_after_px"]) == {"columns", "rows"}


def test_wrong_shift_is_refused(images):
    raw, processed = images
    with pytest.raises(ValueError, match="shift"):
        repair_processed_pair(pair_from_arrays(*processed), pair_from_arrays(*raw), (0, 0))


def test_nothing_to_repair_and_different_sizes_are_refused(images):
    raw, processed = images
    clean = _recorded((0.0, 0.0))
    with pytest.raises(ValueError, match="needs no repair"):
        repair_processed_pair(
            pair_from_arrays(*_processed(*clean)), pair_from_arrays(*clean), SHIFT
        )
    small = pair_from_arrays(*(a[:-8] for a in processed))
    with pytest.raises(ValueError, match="differ in size"):
        repair_processed_pair(small, pair_from_arrays(*raw), SHIFT)
