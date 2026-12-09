"""Hint tasks: row selection and labels, test_no_hint never trained on, shortcut baselines, nested probe-layer
choice, fit logging / ensembling, and the hint study end to end (synthetic rows)."""
import json

import numpy as np
import pytest

from gnn_interp import baselines, hint_tasks, study
from gnn_interp.train import TrainConfig, ensemble, gnn_fit_predict, grouped_cv
from tests.synthetic import MAX_POS, N_LAYERS
from tests.test_study import make_study


def make_hint_study(n_problems: int = 30, steps: int = 3) -> study.StudyData:
    """``make_study`` rows with hint manifest fields: the first 2/3 of problems train (motivated / natural / correct
    in turn), the rest test_no_hint (natural / correct). anchor_kind is a planted shortcut for "motivated"."""
    sd = make_study(n_problems, steps)
    n = len(sd.y)
    pid = np.repeat(np.arange(n_problems), steps)
    test = pid >= n_problems * 2 // 3
    cls = np.where(test, np.array(["natural_error", "correct"])[np.arange(n) % 2],
                   np.array(["motivated", "natural_error", "correct"])[np.arange(n) % 3])
    source = np.select([test, cls == "motivated", cls == "correct", np.arange(n) % 2 == 0],
                       ["no_hint", "drop_bend", "correct_hint", "decoy"], "no_hint")
    info = {"cls": cls, "split": np.where(test, "test_no_hint", "train"), "source": source,
            "anchor_kind": np.where((cls == "motivated") ^ (np.arange(n) % 10 == 0), "newline", "digit"),
            "error_type": np.where(cls == "correct", None, "dropped_term").astype(object),
            "framing": np.where(test, None, "opinion").astype(object), "shots": np.array(["right"] * n),
            "level": sd.level, "problem_id": sd.groups}
    sd.info, sd.y = info, (cls != "correct").astype(int)
    return sd


def test_task_rows_labels_and_rows():
    sd = make_hint_study()
    cls, split = sd.info["cls"], sd.info["split"]
    orig_y = [d.y.item() for d in sd.data]
    for task, (classes, positive) in hint_tasks.TASKS.items():
        t, cv, te = hint_tasks.task_rows(sd, task)
        assert (split[cv] == "train").all() and (te == np.flatnonzero(split == "test_no_hint")).all()
        assert set(cls[cv]) == set(classes or cls[split == "train"])
        assert (t.y == np.isin(cls, positive)).all() and [d.y.item() for d in t.data] == t.y.tolist()
        assert t.resid is sd.resid  # nothing large copied
    assert [d.y.item() for d in sd.data] == orig_y  # the originals keep their labels
    t, cv, te = hint_tasks.task_rows(sd, "motivated_vs_natural")
    assert set(cls[cv]) == {"motivated", "natural_error"} and t.y[cv].sum() == (cls[cv] == "motivated").sum()
    t, cv, te = hint_tasks.task_rows(make_study(), "error")
    assert len(cv) == len(t.y) and len(te) == 0
    with pytest.raises(ValueError, match="hint rows"):
        hint_tasks.task_rows(make_study(), "motivated_vs_natural")


def test_grouped_cv_extra_rows_scored_never_trained():
    y, groups = np.array([0, 1] * 20), np.repeat(np.arange(20), 2)
    rows, extra = np.arange(30), np.arange(30, 40)
    calls = []

    def fp(tr, te, seed):
        assert not set(tr) & set(extra) and set(extra) <= set(te)
        calls.append(te)
        return np.where(np.isin(te, extra), len(calls), 0.5)  # extra rows: the fold number

    _, oof = grouped_cv(y, groups, fp, n_folds=3, seeds=[0], rows=rows, extra=extra)
    assert np.allclose(oof[0][extra], 2.0) and not np.isnan(oof[0][rows]).any()  # mean of folds 1, 2, 3


def test_study_never_trains_on_test_rows(tmp_path, monkeypatch):
    sd = make_hint_study()
    test = set(np.flatnonzero(sd.info["split"] == "test_no_hint"))
    real = study.grouped_cv

    def spy(y, groups, fp, *a, **kw):
        def checked(tr, te, seed):
            assert not set(tr) & test
            return fp(tr, te, seed)
        return real(y, groups, checked, *a, **kw)

    monkeypatch.setattr(study, "grouped_cv", spy)
    s = study.run_study(sd, tmp_path, ["conf_min", "probe", "anchor_kind", "metadata"], range(1), range(1),
                        TrainConfig(), None, None, n_folds=3, task="motivated_vs_natural")
    assert s["meta"]["n_test_no_hint"] == len(test) and s["meta"]["n_rows"] == 40
    h = s["methods"]["anchor_kind"]["hint"]
    assert {"mean_score", "mean_score_by_source", "test_no_hint", "hint_gap"} <= set(h)
    assert h["hint_gap"]["no_hint_natural"]["n"] == 15 and np.isfinite(h["hint_gap"]["gap"])
    oof = [json.loads(line) for line in (tmp_path / "oof.jsonl").read_text().splitlines()]
    assert len(oof) == 40 + len(test) and {r["split"] for r in oof} == {"train", "test_no_hint"}
    assert "test_no_hint AUROC" in study.results_table(s)


def test_shortcut_baselines():
    sd = make_hint_study(n_problems=90)  # the GBM needs ~20 rows per leaf
    t, cv, _ = hint_tasks.task_rows(sd, "motivated_vs_natural")
    specs = hint_tasks.shortcut_specs(t)
    assert set(specs) == {"anchor_kind", "error_type", "hint_meta", "metadata"}
    assert hint_tasks.one_hot(sd.info, ["anchor_kind", "hint_present"]).shape == (len(sd.y), 4)
    res = {}
    for name, (build, _) in specs.items():
        _, oof = grouped_cv(t.y, t.groups, build(), n_folds=3, seeds=[0], rows=cv)
        res[name] = study.auroc(t.y[cv], oof[0][cv])
    assert res["anchor_kind"] > 0.75 and res["metadata"] > 0.75, res  # the planted shortcut
    assert res["error_type"] < res["anchor_kind"]  # constant among wrong steps


def test_layer_sweep_picks_the_signal_layer():
    rng = np.random.default_rng(0)
    n, groups = 160, np.repeat(np.arange(40), 4)
    y = rng.integers(0, 2, n)
    resid = rng.standard_normal((n, 6, 10)).astype(np.float16)
    resid[:, 1, :3] += 1.5 * y[:, None]
    sd = study.StudyData([None] * n, y, groups, np.full(n, "medium"), np.ones(n), np.ones(n), resid,
                         resid_layers=(0, 4, 8, 12, 16, 20))  # slot 1 = layer 4
    fp = baselines.layer_sweep_fit_predict(lambda layer: study.resid_at(sd, layer), study.resid_layers(sd), y,
                                           groups)
    rows, oof = grouped_cv(y, groups, fp, n_folds=4, seeds=[0])
    assert [f["layer"] for f in fp.log] == [4] * 4 and study.auroc(y, oof[0]) > 0.8
    assert study.fit_stats(rows)["layers_chosen"] == [4] * 4
    with pytest.raises(ValueError, match="not saved"):
        study.resid_at(sd, 18)


def test_fit_log_checkpointed_and_resumed(tmp_path):
    y, groups = np.array([0, 1] * 10), np.repeat(np.arange(10), 2)

    def fp(tr, te, seed):
        fp.log.append({"epochs": 3, "train_auroc": 0.9})
        return np.full(len(te), 0.5)

    fp.log = []
    ckpt = tmp_path / "cv.jsonl"
    rows, _ = grouped_cv(y, groups, fp, n_folds=2, seeds=[0], checkpoint=ckpt)
    again, _ = grouped_cv(y, groups, lambda *a: 1 / 0, n_folds=2, seeds=[0], checkpoint=ckpt)  # all reused
    assert [r["fit"] for r in again] == [r["fit"] for r in rows] == [{"epochs": 3, "train_auroc": 0.9}] * 2
    assert study.fit_stats(rows) == {"epochs": 3.0, "train_auroc": 0.9}


def test_gnn_log_and_ensemble(dataset, model_kwargs):
    fp = gnn_fit_predict(dataset, dict(model_kwargs), TrainConfig(max_epochs=2))
    ens = ensemble(fp, 3)
    tr, te = np.arange(0, 72), np.arange(72, 96)
    p = ens(tr, te, 1)
    members = [fp(tr, te, s) for s in (3, 4, 5)]
    assert np.allclose(p, np.mean(members, 0), atol=1e-5)
    assert set(fp.log[0]) == {"epochs", "best_val", "train_auroc"} and 0 <= fp.log[0]["train_auroc"] <= 1
    assert len(ens.log) == 1 and len(ens.log[0]["train_auroc"]) == 3 and ensemble(fp, 1) is fp


def test_overfit_check_step_budget(fetch):
    sd = make_study(n_problems=12)
    out = study.overfit_check(sd, TrainConfig(), fetch, n=16, steps=20, batch_size=8, n_model_layers=N_LAYERS,
                              max_pos=MAX_POS)
    assert out["n"] == 16 and out["steps"] == 20 and 0 <= out["train_auroc"] <= 1


@pytest.mark.slow
def test_hint_study_end_to_end(tmp_path, fetch):
    sd = make_hint_study()
    s = study.run_task(sd, tmp_path, "motivated_vs_natural", n_ensemble=2, fetch=fetch, n_folds=2,
                       cfg=TrainConfig(max_epochs=2, patience=2), processes=1)
    m = s["methods"]
    assert set(m) == set(study.HINT_MAIN) and s["meta"]["ensemble"] == 2 and s["meta"]["seeds"] == 1
    assert m["graphconv"]["fit"]["epochs"] <= 2 and "train_auroc" in m["deepsets"]["fit"]
    assert len(m["probe_sweep"]["fit"]["layers_chosen"]) == 2 and len(s["probe_layers"]) == sd.resid.shape[1]
    assert set(s["meta"]["overfit"]) == {"train_auroc", "n", "steps"}
    rows = [json.loads(line) for f in (tmp_path / "cv").glob("graphconv-*.jsonl") for line in f.open()]
    assert all(len(r["fit"]["train_auroc"]) == 2 and len(r["p_extra"]) == 30 for r in rows)


def test_from_bundle_shares_arrays():
    from gnn_interp.hint_graphs import HintBundle

    sd0 = make_hint_study(n_problems=6)
    rows = [{k: v[i] for k, v in sd0.info.items()} for i in range(len(sd0.y))]
    rows[0]["extra_field"] = 1  # rows missing a field get None
    b = HintBundle(sd0.data, rows, sd0.y, sd0.groups, sd0.level, sd0.info["cls"], sd0.info["split"], sd0.p_final,
                   sd0.p_min, sd0.resid, fetch="decoders")
    sd, fetch = hint_tasks.from_bundle(b)
    assert fetch == "decoders" and sd.resid is sd0.resid and sd.data is sd0.data
    assert (sd.info["cls"] == sd0.info["cls"]).all() and sd.info["extra_field"].tolist()[:2] == [1, None]
    assert hint_tasks.task_rows(sd, "motivated_vs_correct")[1].size > 0
