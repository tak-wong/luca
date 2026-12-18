"""Tests for the choice of the final field and its uncertainty."""

import importlib.util
import json
from types import SimpleNamespace

import numpy as np
import pytest

from rficlib.ai_uq import consistency, rank_members
from rficlib.field_uq import FieldUQConfig, propagate
from rficlib.fields import strain_small
from rficlib.final_report import final_markdown, save_final
from rficlib.paths import REPO_ROOT
from rficlib.uncertainty import FinalField, choose_model, select_field

NAMES = ["a", "b", "c"]
SHAPE = (48, 56)
WINDOW = 11


class _Fields(SimpleNamespace):
    """The part of a FieldSet that select_field uses."""

    def member(self, name):
        i = self.names.index(name)
        return {"u_px": self.u_px[i], "v_px": self.v_px[i]}


def _fields(samples):
    """Models of the first draw of (R, 1, M, rows, columns, 2)."""
    return _Fields(names=NAMES, u_px=samples[0, 0, ..., 0], v_px=samples[0, 0, ..., 1])


def _samples(draws, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 0.1, (draws, 1, 3, *SHAPE, 2)).astype(np.float32) + 5


def _ranking(*order):
    return [
        {
            "name": n,
            "consistency_mean": 0.9 - 0.1 * i,
            "fb_median_px": 0.1 + i,
            "fb_p95_px": 0.2 + i,
        }
        for i, n in enumerate(order)
    ]


def test_ranking_uses_the_mean_consistency_on_common_pixels():
    error = np.full((3, 10, 10), 0.1, np.float32)
    error[1] = 0.05
    error[2] = 0.04
    error[2, :2] = 5.0  # best median, but fails completely in a fifth of the area
    error[0, 9] = np.nan  # not counted for any model
    error[1, 9] = 9.0
    rows = rank_members(error, NAMES, 0.5)
    assert [r["name"] for r in rows] == ["b", "a", "c"]
    assert rows[0]["consistency_mean"] == pytest.approx(2**-0.01, rel=1e-6)
    expected = consistency(error[2, :9], 0.5).mean()
    assert rows[2]["consistency_mean"] == pytest.approx(expected, rel=1e-6)
    assert min(rows, key=lambda r: r["fb_median_px"])["name"] == "c"
    assert rank_members(np.full((3, 4, 4), np.nan), NAMES, 0.5) == []
    with pytest.raises(ValueError, match="one round-trip map"):
        rank_members(error, ["a"], 0.5)


def test_choice():
    assert choose_model(NAMES, _ranking("b", "a", "c")) == "b"
    assert choose_model(NAMES, _ranking("b", "a", "c"), "c") == "c"
    assert choose_model(NAMES, None, "a") == "a"
    for ranking in (None, []):
        with pytest.raises(ValueError, match="cannot|no model can be chosen"):
            choose_model(NAMES, ranking)
    with pytest.raises(ValueError, match="not part"):
        choose_model(NAMES, _ranking("b"), "x")


@pytest.mark.parametrize("draws", [1, 4])
def test_uncertainty_is_the_distance_of_all_fields_from_the_chosen_one(draws):
    samples = _samples(draws)
    samples[:, :, 1] += 0.7  # the chosen model stands apart
    mask = np.ones(SHAPE, bool)
    mask[:5, :7] = False
    uq = propagate(samples, mask, FieldUQConfig(strain_window_px=WINDOW), members=NAMES)
    fields = _fields(samples)
    before = fields.u_px.copy()
    final = select_field(fields, mask, ranking=_ranking("b", "a", "c"), strain_window_px=WINDOW)
    final.set_uncertainty(uq.maps, uq.counts, WINDOW, "test")

    np.testing.assert_array_equal(final.u_px, samples[0, 0, 1, ..., 0])
    np.testing.assert_array_equal(fields.u_px, before)
    flat = samples.reshape(-1, *SHAPE, 2).astype(np.float64)
    chosen = np.stack([final.u_px, final.v_px], axis=-1)
    direct = np.sqrt(((flat - chosen) ** 2).sum(axis=0) / (len(flat) - 1))
    got = np.moveaxis(final.displacement_uncertainty_px, 0, -1)
    np.testing.assert_allclose(got[mask], direct[mask], rtol=1e-4)
    assert np.isnan(got[~mask]).all()

    hidden = np.where(mask[..., None], flat, np.nan)
    strain = np.stack([np.stack(strain_small(f[..., 0], f[..., 1], WINDOW)) for f in hidden])
    own = np.stack(
        strain_small(*np.moveaxis(np.where(mask[..., None], chosen, np.nan), -1, 0), WINDOW)
    )
    np.testing.assert_allclose(final.strain, own, atol=1e-7)
    direct = np.sqrt(((strain - own) ** 2).sum(axis=0) / (len(flat) - 1))
    np.testing.assert_allclose(final.strain_uncertainty, direct, rtol=1e-3, atol=1e-7)
    assert (got[mask] >= np.moveaxis(uq.maps["displacement_std"], 0, -1)[mask] - 1e-6).all()


def test_wrong_window_and_shape_are_refused():
    samples = _samples(1)
    uq = propagate(samples, None, FieldUQConfig(strain_window_px=WINDOW))
    final = select_field(_fields(samples), select="a", strain_window_px=13)
    with pytest.raises(ValueError, match="strain window"):
        final.set_uncertainty(uq.maps, uq.counts, WINDOW, "test")
    small = select_field(_fields(samples[..., :40, :, :]), select="a", strain_window_px=WINDOW)
    with pytest.raises(ValueError, match="do not fit"):
        small.set_uncertainty(uq.maps, uq.counts, WINDOW, "test")
    with pytest.raises(ValueError, match="confidence"):
        select_field(_fields(samples), select="a", confidence=np.ones((3, 3)))


def test_report_and_files(tmp_path):
    samples = _samples(2)
    samples[:, :, :, :3] = np.nan
    uq = propagate(samples, None, FieldUQConfig(strain_window_px=WINDOW), members=NAMES)
    ranking = _ranking("b", "a", "c")
    ranking[1]["fb_median_px"] = 0.0  # another criterion, another model
    final = select_field(_fields(samples), ranking=ranking, select="c", strain_window_px=WINDOW)
    assert "No uncertainty" in final_markdown(final)
    final.set_uncertainty(uq.maps, uq.counts, WINDOW, "field_uq_joint")
    out = save_final(final, tmp_path / "final")
    text = (out / "report.md").read_text()
    for part in (
        "Chosen model: c",
        "The rule would choose b",
        "the median would choose a",
        "6 fields",
        "not combined",
        "not accuracy",
    ):
        assert part in text
    record = json.loads((out / "final.json").read_text())
    assert record["model"] == "c" and record["metrics"]["u"]["uncertainty_median_px"] > 0
    back = FinalField.load(out / "final.npz")
    np.testing.assert_array_equal(back.strain_uncertainty, final.strain_uncertainty)
    assert back.metadata["uncertainty"] == {
        "source": "field_uq_joint",
        "counts_raw_prep_ai": [2, 1, 3],
    }


def test_nothing_valid_still_gives_a_report(tmp_path):
    samples = np.full((1, 1, 3, *SHAPE, 2), np.nan, np.float32)
    final = select_field(_fields(samples), select="a", strain_window_px=WINDOW)
    save_final(final, tmp_path / "final")
    assert final.metrics()["u"]["median_px"] is None


def test_script_repeats_the_choice_of_the_workflow(tmp_path):
    """Saved run of the workflow with mock models -> same final field, other files untouched."""

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    w = load("workflow_mocks", REPO_ROOT / "codes" / "tests" / "test_workflow.py")
    script = load("select_field_script", REPO_ROOT / "codes" / "scripts" / "select_field.py")
    with pytest.MonkeyPatch.context() as patch:
        models = {"a": w._Constant(*w.RESIDUAL), "b": w._Constant(0.0, 0.0)}
        patch.setitem(w.ensemble.LOADERS, "mock", lambda key, device: models[key])
        result = w._run(*w._images())
    run = result.save(tmp_path / "run")
    before = {p: p.stat().st_mtime_ns for p in run.rglob("*") if p.is_file()}
    assert script.main(["--run", str(run), "--out", str(tmp_path / "again")]) == 0
    assert {p: p.stat().st_mtime_ns for p in run.rglob("*") if p.is_file()} == before
    again = FinalField.load(tmp_path / "again" / "final.npz")
    assert again.model == result.final.model
    for key in ("u_px", "strain", "confidence", "displacement_uncertainty_px"):
        np.testing.assert_array_equal(getattr(again, key), getattr(result.final, key))
    with pytest.raises(SystemExit):  # the folder exists already
        script.main(["--run", str(run)])
    with pytest.raises(SystemExit):
        script.main(["--run", str(run), "--select", "x", "--out", str(tmp_path / "x")])
