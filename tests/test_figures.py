"""Write-up figures on fake ``study`` output directories (the same files ``study.run_study`` writes)."""
import json

import numpy as np

from gnn_interp import figures

LEVELS = ("medium", "hard", "xhard")


def fake_study(path, n=120, methods=("graphconv", "crv", "probe", "operands", "conf_min"),
               ablations={"graphconv_no_pca": 2, "deepsets": 3}, seeds=3, n_test=0, oof=True):
    """A study directory: labels with a planted signal, per-seed fold checkpoints, summary and (optionally) oof.
    Hint-style studies hold ``n_test`` extra rows after the cross-validated ones (dataset indices interleaved)."""
    rng = np.random.default_rng(0)
    idx = np.arange(n + n_test)
    test = rng.choice(idx, n_test, replace=False) if n_test else np.zeros(0, int)
    cv = np.setdiff1d(idx, test)
    y = (rng.random(n) < 0.4).astype(int)
    level = np.array([LEVELS[i % 3] for i in range(n)])
    groups = np.array([f"p{i // 2}" for i in range(n)])
    (path / "cv").mkdir(parents=True)
    summary = {"meta": {"n_rows": n}, "methods": {}}
    avg = {}
    for name, k in [*((m, seeds) for m in methods), *ablations.items()]:
        per_seed = []
        with open(path / "cv" / f"{name}-abcd1234.jsonl", "w") as f:
            for s in range(k):
                p = 1 / (1 + np.exp(-(y * 1.5 + rng.standard_normal(n))))
                per_seed.append(p)
                for fold in range(3):
                    te = np.flatnonzero(np.arange(n) % 3 == fold)
                    f.write(json.dumps({"seed": s, "fold": fold, "te": cv[te].tolist(), "p": p[te].tolist()}) + "\n")
        avg[name] = np.mean(per_seed, 0)
        summary["methods"][name] = {"auroc": figures.auroc(y, avg[name]), "auroc_ci95": [0.5, 0.9],
                                    "by_level": {lv: figures.auroc(y[level == lv], avg[name][level == lv])
                                                 for lv in LEVELS}}
    (path / "summary.json").write_text(json.dumps(summary))
    rows = [{"problem_id": g, "level": lv, "y": int(v), **{m: float(a[i]) for m, a in avg.items()}}
            for i, (g, lv, v) in enumerate(zip(groups, level, y))]
    rows += [{"problem_id": "test", "level": "medium", "y": 0} for _ in range(n_test)]
    if oof:
        (path / "oof.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def test_seed_scores_rebuild_the_averaged_scores(tmp_path):
    fake_study(tmp_path / "s", n_test=15)  # cv rows are not 0..n-1: the checkpoint indices must be remapped
    s = figures.Study.load("s", tmp_path / "s")
    per_seed = s.seed_scores("graphconv")
    assert sorted(per_seed) == [0, 1, 2]
    np.testing.assert_allclose(np.mean(list(per_seed.values()), 0), s.scores("graphconv"))


def test_ablations_are_seed_matched(tmp_path):
    fake_study(tmp_path / "s")
    s = figures.Study.load("s", tmp_path / "s")
    d = {r["method"]: r for r in figures.ablation_deltas(s)}
    assert d["graphconv_no_pca"]["seeds"] == [0, 1] and d["deepsets"]["seeds"] == [0, 1, 2]
    ref = np.mean([s.seed_scores("graphconv")[k] for k in (0, 1)], 0)
    assert np.isclose(d["graphconv_no_pca"]["reference_auroc"], figures.auroc(s.y, ref))
    assert d["deepsets"]["lo"] <= d["deepsets"]["delta"] <= d["deepsets"]["hi"]


def test_unfinished_study_takes_its_rows(tmp_path):
    rows = fake_study(tmp_path / "s", oof=False)
    s = figures.Study.load("s", tmp_path / "s", rows=rows)
    assert not s.complete
    assert np.isclose(figures.auroc(s.y, s.scores("crv")), s.methods["crv"]["auroc"])


def test_balanced_subset_matches_the_study(tmp_path):
    from types import SimpleNamespace

    from gnn_interp.study import balanced_rows

    rows = fake_study(tmp_path / "s")
    sd = SimpleNamespace(level=np.array([r["level"] for r in rows]), y=np.array([r["y"] for r in rows]))
    assert figures.balanced_subset(rows) == [rows[i] for i in balanced_rows(sd)]


def test_every_figure_renders(tmp_path):
    figures.style()
    fake_study(tmp_path / "a")
    fake_study(tmp_path / "b", ablations={}, n_test=10)
    a, b = figures.Study.load("A", tmp_path / "a"), figures.Study.load("B", tmp_path / "b")
    for fig in (figures.methods([a, b]), figures.methods([a]), figures.ablations([a]), figures.roc([a, b]),
                figures.by_level([a, b])):
        fig.savefig(tmp_path / "f.png")
        figures.plt.close(fig)


def test_hint_results_reads_every_panel(tmp_path):
    est = lambda v: {"value": v, "lo": v - 0.05, "hi": v + 0.05}  # noqa: E731
    conc = lambda v: {"concordance": v, "ci": [v - 0.05, v + 0.05]}  # noqa: E731
    block = {"graphconv/train": est(0.92), "probe/train": est(0.88), "text_gbm/train": est(0.93), "eq": est(0.72),
             "graphconv/train - text_gbm/train": est(-0.01)}
    r = {"phase2_pooled_auroc": {"graphconv": 0.84, "probe": 0.84},
         "phase2_trained_on_matched": {"graphconv/test/same_problem": conc(0.5), "probe/test/same_prompt": conc(0.6)},
         "matched_within_problem": block, "matched_same_prompt": block,
         "written_line_baseline": {"same_problem": {"line_gbm/train": est(0.78)},
                                   "same_prompt": {"line_gbm/train": est(0.94)}},
         "no_decoder_pca": {"same_problem": {"graphconv_no_pca/train - graphconv/train": est(-0.02)}},
         "restored_vs_other_natural_errors": {"other": {"graphconv/train": {"conc": est(0.93)}}},
         "restored_term_reappears": {"problem": {"graphconv/train": est(0.95), "graphconv - text": est(0.01)},
                                     "problem x framing": {"graphconv/train": est(0.83), "graphconv - text": est(0.2)}},
         "excluding_problems_reached_without_hint": {"clean": {"same_problem": {"graphconv - text": est(0.0)}}}}
    (tmp_path / "results.json").write_text(json.dumps(r))
    h = figures.hint_results(tmp_path / "results.json")
    assert set(h["matched"].methods) == {"graphconv", "probe", "text_gbm", "eq", "line_gbm"}
    assert h["phase2_within"].methods == {"graphconv": {"auroc": 0.5, "auroc_ci95": [0.45, 0.55]}}
    assert h["phase2_pooled"].methods["graphconv"]["auroc_ci95"] is None
    assert h["strict_framing"].methods["graphconv"]["auroc"] == 0.83 and h["other"].has("graphconv")
    assert [d["method"] for d in h["matched"].deltas()] == ["graphconv_no_pca"] and len(h["differences"]) == 5
    figures.style()
    for fig in (figures.methods([h["phase2_pooled"], h["phase2_within"], h["matched"]], ("graphconv", "probe")),
                figures.ablations([h["matched"]]), figures.differences(h["differences"], "x")):
        fig.savefig(tmp_path / "f.png")
        figures.plt.close(fig)
