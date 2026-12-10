"""The main-study runner on synthetic data (and its loader on a fake-model dataset directory)."""
import json

import numpy as np
import pytest
import torch

from gnn_interp import graph_data, study
from gnn_interp.train import TrainConfig
from tests.synthetic import MAX_POS, N_LAYERS, TOKEN_CLASSES, make_graph

LEVELS = ("medium", "hard", "xhard")


def make_study(n_problems: int = 30, steps: int = 3, seed: int = 0) -> study.StudyData:
    """Synthetic rows with a planted signal: incorrect steps have higher activations, lower confidence and a
    shifted residual at the probe layer."""
    rng = np.random.default_rng(seed)
    data, y, groups, level = [], [], [], []
    for pid in range(n_problems):
        for s in range(steps):
            label = int(rng.random() < 0.4) if s else pid % 2
            d = graph_data.graph_to_data(make_graph(rng, shift=2.0 * label), label,
                                         torch.from_numpy(rng.random((N_LAYERS, 4))).float(), TOKEN_CLASSES,
                                         study.N_PCA, max_pos=MAX_POS)
            d.problem_id, d.step_idx = f"op{3 + pid % 3}_x_s0_{pid:05d}", s
            d.line, d.prev_line = f"= {10 + pid} + {s}", f"{10 + pid} + {s} + 1"
            data.append(d)
            y.append(label), groups.append(d.problem_id), level.append(LEVELS[pid % 3])
    y = np.array(y)
    p_min = np.clip(0.9 - 0.5 * y + 0.1 * rng.standard_normal(len(y)), 0.01, 0.99)
    resid = rng.standard_normal((len(y), study.PROBE_LAYER + 1, 8)).astype(np.float16)
    resid[:, study.PROBE_LAYER, 0] += 3 * y
    return study.StudyData(data, y, np.array(groups), np.array(level), np.clip(p_min + 0.05, 0, 1), p_min, resid)


def test_balanced_rows_split_every_level_evenly():
    sd = make_study(n_problems=60)
    sd.crv = np.arange(len(sd.y))[:, None]
    rows = study.balanced_rows(sd)
    b = study.subset(sd, rows)
    for lv in LEVELS:
        n_wrong, n_right = (sum((sd.level == lv) & (sd.y == v)) for v in (1, 0))
        assert sum((b.level == lv) & (b.y == 1)) == sum((b.level == lv) & (b.y == 0)) == min(n_wrong, n_right)
    assert len(set(rows)) == len(rows) and (b.crv[:, 0] == rows).all()  # aligned: every field indexed alike
    assert [d.problem_id for d in b.data] == list(b.groups) and (b.y == [int(d.y.item()) for d in b.data]).all()
    assert (study.balanced_rows(sd) == rows).all()  # deterministic


@pytest.mark.slow
def test_crv_matrix_workers_get_no_tensors():
    """Tensors sent to worker processes use one open file each, so ~900 graphs failed on the VM."""
    data = make_study(n_problems=3, steps=2).data
    assert not any(torch.is_tensor(v) for part in study._plain(data[0]) for v in part.values())
    np.testing.assert_allclose(study.crv_matrix(data, processes=2), study.crv_matrix(data), equal_nan=True)


@pytest.mark.slow
def test_run_study_end_to_end_and_resume(tmp_path, fetch):
    sd = make_study()
    cfg = TrainConfig(max_epochs=3, patience=2)
    crv_X = study.crv_matrix(sd.data, tmp_path / "crv.npy")
    methods = list(study.MAIN + study.ABLATED + study.VARIANTS)
    run = lambda: study.run_study(sd, tmp_path / "out", methods, range(1), range(1), cfg, fetch, crv_X,  # noqa: E731
                                  n_folds=2, do_transfer=True, n_model_layers=N_LAYERS, max_pos=MAX_POS)
    s = run()
    assert set(s["methods"]) == set(methods) and s["meta"]["n_rows"] == len(sd.y)
    m = s["methods"]
    assert m["conf_min"]["auroc"] > 0.9 and m["probe"]["auroc"] > 0.8  # the planted signals
    assert set(m["graphconv"]["by_level"]) == set(LEVELS) and len(m["crv"]["auroc_ci95"]) == 2
    assert set(s["transfer_medium_hard_to_xhard"]) == set(study.TRANSFER)
    oof = [json.loads(line) for line in (tmp_path / "out" / "oof.jsonl").read_text().splitlines()]
    assert len(oof) == len(sd.y) and all(0 <= r["graphconv"] <= 1 for r in oof)
    assert len(list((tmp_path / "out" / "cv").glob("*.jsonl"))) == len(methods)
    # a rerun reuses every checkpointed fold: same scores
    again = run()
    assert all(again["methods"][k]["auroc"] == m[k]["auroc"] for k in methods)


def test_stacked_and_fixed_scores():
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    conf = np.array([.1, .9, .2, .8, .3, .7, .2, .9])
    tr, te = np.arange(6), np.arange(6, 8)
    assert study.fixed_scores(conf)(tr, te, 0).tolist() == [.2, .9]
    p = study.stacked(y, [conf, {0: conf[::-1]}])(tr, te, 0)
    assert p.shape == (2,) and p[1] > p[0]


def test_cached_fetch_fetches_each_vector_once(fetch):
    calls = []
    cached = study.CachedFetch(lambda layer, ids: calls.append(ids.tolist()) or fetch(layer, ids))
    a, b = cached(1, torch.tensor([3, 5])), cached(1, torch.tensor([5, 7]))
    assert calls == [[3, 5], [7]] and torch.equal(a[1], b[0])


def test_bootstrap_interval_contains_the_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = y + rng.standard_normal(200)
    groups = np.repeat(np.arange(50), 4)
    lo, hi = study.bootstrap_auroc(y, p, groups, n_boot=200)
    assert lo < study.auroc(y, p) < hi


@pytest.mark.needs_circuit_tracer
def test_load_study_from_a_dataset_directory(tmp_path, monkeypatch):
    """A fake-model `experiments dataset` run loads into study rows with probabilities and residuals."""
    pytest.importorskip("circuit_tracer")
    from gnn_interp import attribution, experiments, gemma
    from tests.synthetic import FakeLM, fake_build_graph, make_calibration_dir

    spec = {"op3_t_s0_00000": ("medium", "wrong"), "op3_t_s0_00001": ("medium", "right"),
            "op4_t_s0_00000": ("hard", "restate")}
    calib = make_calibration_dir(tmp_path / "bal", spec)
    monkeypatch.setattr(attribution, "build_graph", fake_build_graph())
    monkeypatch.setattr(gemma, "residual_stream", lambda m, tokens, pos: torch.rand(len(pos), 5, 3).half())
    experiments.build_graph_dataset(FakeLM(), calib, tmp_path / "ds", None, anchors=("final",))
    sd = study.load_study(tmp_path / "ds", TOKEN_CLASSES)
    assert len(sd.y) == 5 and sd.y.sum() == 1  # 6 labelled steps minus the restatement
    assert (sd.p_min <= sd.p_final).all() and sd.resid.shape == (5, 5, 3)
    assert sorted(set(sd.level)) == ["hard", "medium"] and sd.groups[0].startswith("op3")
