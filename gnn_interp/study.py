"""Main study: GNNs vs baselines on one graph dataset, every method on the same problem-grouped folds.

    python -m gnn_interp.study --run runs/dataset_full --out runs/study [--transfer]

``--run`` is an ``experiments dataset`` directory (``manifest.jsonl``, ``graphs/``, ``records/`` with line
probabilities, ``resid/``). Rows: the labelled computing steps at one anchor (``--anchor``, default "final").
Each method is a ``train.FitPredict``; ``train.grouped_cv`` runs them all on the same folds per seed:

    confidence  conf_final (1 - probability of the line's final token), conf_min (1 - probability of its
                least-confident token: the strongest calibration baseline); no training
    text        operands: difficulty features + GBM (no answer, no graph)
    probe       logistic regression on the residual stream at the anchor's last input (layer ``PROBE_LAYER``)
    graph stats graph_size; crv / crv_rf / crv_lr: CRV-style statistics + GBM / random forest / logistic
                regression; crv_no_logit: GBM without the logit statistics
    gnn         graphconv, deepsets: decoder-PCA node features fit per fold
    stack       conf_min+graphconv: logistic regression on both out-of-fold scores (does the graph add
                anything to confidence?; mildly optimistic, see ``baselines.hybrid_baseline``)
    ablations   graphconv with shuffled edges, without decoder PCA, with random decoder directions, without
                logit nodes, and trained on shuffled labels (a sanity check: AUROC ~0.5)

``--transfer`` also trains on medium + hard and tests on xhard. Each method's folds are checkpointed in
``cv/<method>-<config hash>.jsonl``, so a preempted run resumes. Writes ``summary.json`` (updated after each
method) and ``oof.jsonl`` (per row: seed-averaged out-of-fold probability of every method).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data

from . import baselines, gemma, graph_data, jsonl
from .experiments import LEVELS
from .train import TrainConfig, gnn_fit_predict, grouped_cv, summarize

N_PCA, PROBE_LAYER = 8, 18  # probe layer: the best one in the calibration run
LEVEL_OF_OPS = {v["n_ops"]: k for k, v in LEVELS.items()}
UNCERTAIN = (0.3, 0.9)  # p_min band where confidence alone is ambiguous
MAIN = ("conf_final", "conf_min", "operands", "probe", "graph_size", "crv", "crv_rf", "crv_lr", "crv_no_logit",
        "graphconv", "deepsets", "conf_min+graphconv")
ABLATED = ("graphconv_shuffled_edges", "graphconv_no_pca", "graphconv_random_pca", "graphconv_no_logits",
           "graphconv_shuffled_labels")
TRANSFER = ("conf_final", "conf_min", "operands", "probe", "crv", "graphconv", "deepsets")


@dataclass
class StudyData:
    """The study's rows (labelled computing steps at one anchor) and per-row inputs of the baselines."""

    data: list          # PyG ``Data`` (``graph_data.load_dataset``), pruned at the study's thresholds
    y: np.ndarray       # 1 = incorrect step
    groups: np.ndarray  # problem IDs: folds never split a problem
    level: np.ndarray
    p_final: np.ndarray  # probability of the line's final token
    p_min: np.ndarray    # lowest probability over the line's tokens
    resid: np.ndarray    # (n, n_layers + 1, d_model) residual stream at the anchor's last input position


def level_of(problem_id: str) -> str:
    """Difficulty level from a problem ID (``op{n_ops}_...``)."""
    return LEVEL_OF_OPS[int(problem_id.split("_")[0][2:])]


def load_study(run: Path, token_classes: torch.Tensor, anchor: str = "final", node_threshold: float = 0.8,
               edge_threshold: float = 0.98) -> StudyData:
    """Rows of an ``experiments dataset`` directory at ``anchor``, with line probabilities and residuals."""
    data = graph_data.load_dataset(run / "manifest.jsonl", run / "records", token_classes, N_PCA,
                                   node_threshold=node_threshold, edge_threshold=edge_threshold, anchor=anchor)
    recs, resids, p_final, p_min, resid = {}, {}, [], [], []
    for d in data:
        pid = d.problem_id
        if pid not in recs:
            recs[pid] = torch.load(run / "records" / f"{pid}.pt", weights_only=False)
            r = torch.load(run / "resid" / f"{pid}.pt", weights_only=False)
            resids[pid] = {(int(i), a): k for k, (i, a, _) in enumerate(r["keys"])}, r["resid"]
        lp = recs[pid]["steps"][d.step_idx]["line_probs"]
        p_final.append(lp[-1])
        p_min.append(min(lp))
        index, r = resids[pid]
        resid.append(r[index[(d.step_idx, anchor)]])
    groups = np.array([d.problem_id for d in data])
    return StudyData(data, np.array([int(d.y.item()) for d in data]), groups,
                     np.array([level_of(p) for p in groups]), np.array(p_final), np.array(p_min),
                     torch.stack(resid).numpy())


def token_classes(cache: Path) -> torch.Tensor:
    """``gemma.token_class_table`` for Gemma's tokenizer (no model load), cached in ``cache``."""
    if cache.exists():
        return torch.load(cache)
    from transformers import AutoTokenizer

    table = gemma.token_class_table(AutoTokenizer.from_pretrained(gemma.MODEL_NAME))
    torch.save(table, cache)
    return table


def _plain(d: Data) -> tuple[dict, dict]:
    """``d``'s fields as (numpy arrays, other values), for worker processes. Tensors would cross as one
    shared-memory file descriptor each, and ~900 graphs exceed the open-file limit; arrays are pickled."""
    items = d.to_dict().items()
    return {k: v.numpy() for k, v in items if torch.is_tensor(v)}, {k: v for k, v in items if not torch.is_tensor(v)}


def _crv_features_plain(fields: tuple[dict, dict]) -> np.ndarray:
    arrays, other = fields
    return baselines.crv_features(Data(**{k: torch.from_numpy(v) for k, v in arrays.items()}, **other))


def crv_matrix(data, cache: Path | None = None, processes: int = 1) -> np.ndarray:
    """``baselines.crv_features`` per row (logit statistics in the last 2 columns), in ``processes`` worker
    processes and cached: its network statistics take ~16 s per graph at the default pruning."""
    if cache is not None and cache.exists():
        X = np.load(cache)
        if len(X) == len(data):
            return X
    if processes > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(processes, mp_context=mp.get_context("spawn")) as ex:
            X = np.stack(list(ex.map(_crv_features_plain, map(_plain, data), chunksize=4)))
    else:
        X = np.stack([baselines.crv_features(d) for d in data])
    if cache is not None:
        np.save(cache, X)
    return X


class CachedFetch:
    """Memoise a decoder fetcher: every fold's PCA reuses the same decoder vectors."""

    def __init__(self, fetch):
        self.fetch, self.cache = fetch, {}

    def __call__(self, layer, ids) -> torch.Tensor:
        layer, ids = int(layer), [int(i) for i in ids]
        missing = [i for i in ids if (layer, i) not in self.cache]
        if missing:
            self.cache.update({(layer, i): v for i, v in zip(missing, self.fetch(layer, torch.tensor(missing)))})
        return torch.stack([self.cache[(layer, i)] for i in ids])


# --------------------------------------------------------------------------------------------
# Methods
# --------------------------------------------------------------------------------------------

def fixed_scores(p: np.ndarray):
    """A FitPredict without training: the given P(incorrect) per row."""
    return lambda train_idx, test_idx, seed: p[test_idx]


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def stacked(y: np.ndarray, columns):
    """Logistic regression on logit-scaled score columns (arrays, or ``{seed: oof array}`` from ``grouped_cv``)."""
    def fit_predict(train_idx, test_idx, seed):
        X = np.column_stack([_logit(c[seed] if isinstance(c, dict) else c) for c in columns])
        clf = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X[train_idx], y[train_idx])
        return clf.predict_proba(X[test_idx])[:, 1]
    return fit_predict


def _with_y(d, y: int):
    out = copy.copy(d)
    out.y = torch.tensor([float(y)])
    return out


def gnn_method(sd: StudyData, conv: str, cfg: TrainConfig, fetch, n_model_layers: int = 26, max_pos: int = 64,
               pca: str | None = "fit", ablation: str | None = None, shuffle_labels: bool = False):
    """``train.gnn_fit_predict`` over the study rows. ``pca``: "fit" (decoder PCA per fold), "random" (random
    directions) or None (columns left at zero). ``ablation``: a ``graph_data.ablate`` mode for every graph
    ("drop_logits" switches the readout to mean + max). ``shuffle_labels``: train on permuted labels."""
    data = sd.data
    if ablation:
        data = [graph_data.ablate(d, ablation, seed=i) for i, d in enumerate(data)]
    if shuffle_labels:
        perm = np.random.default_rng(0).permutation(len(data))
        data = [_with_y(d, sd.y[j]) for d, j in zip(data, perm)]
    kwargs = dict(type_dims=graph_data.type_dims(N_PCA), conv=conv, n_model_layers=n_model_layers, max_pos=max_pos,
                  readout="pool" if ablation == "drop_logits" else "all")
    decoder_pca = None if pca is None else graph_data.DecoderPCA(N_PCA, random_baseline=pca == "random")
    return gnn_fit_predict(data, kwargs, cfg, pca=decoder_pca, fetch=fetch if decoder_pca else None)


def method_specs(sd: StudyData, cfg: TrainConfig, fetch, crv_X: np.ndarray, n_model_layers: int = 26,
                 max_pos: int = 64) -> dict:
    """Name -> (zero-argument builder of the FitPredict, its config for the checkpoint hash)."""
    y = sd.y
    gnn = dict(cfg=asdict(cfg), n_pca=N_PCA)
    g = lambda conv, **kw: lambda: gnn_method(sd, conv, cfg, fetch, n_model_layers, max_pos, **kw)  # noqa: E731
    probe = lambda: baselines.matrix_fit_predict(  # noqa: E731
        sd.resid[:, PROBE_LAYER].astype(np.float32), y,
        lambda s: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, class_weight="balanced", max_iter=2000)))
    return {
        "conf_final": (lambda: fixed_scores(1 - sd.p_final), {}),
        "conf_min": (lambda: fixed_scores(1 - sd.p_min), {}),
        "operands": (lambda: baselines.operand_baseline(sd.data), {}),
        "probe": (probe, {"layer": PROBE_LAYER, "C": 0.01}),
        "graph_size": (lambda: baselines.graph_size_baseline(sd.data), {}),
        "crv": (lambda: baselines.crv_matrix_fit_predict(crv_X, y, "hgb"), {}),
        "crv_rf": (lambda: baselines.crv_matrix_fit_predict(crv_X, y, "rf"), {}),
        "crv_lr": (lambda: baselines.crv_matrix_fit_predict(crv_X, y, "lr"), {}),
        "crv_no_logit": (lambda: baselines.crv_matrix_fit_predict(crv_X[:, :-2], y, "hgb"), {}),
        "graphconv": (g("graphconv"), gnn),
        "deepsets": (g("deepsets"), gnn),
        "graphconv_shuffled_edges": (g("graphconv", ablation="shuffle_edges"), gnn),
        "graphconv_no_pca": (g("graphconv", pca=None), gnn),
        "graphconv_random_pca": (g("graphconv", pca="random"), gnn),
        "graphconv_no_logits": (g("graphconv", ablation="drop_logits"), gnn),
        "graphconv_shuffled_labels": (g("graphconv", shuffle_labels=True), gnn),
    }


# --------------------------------------------------------------------------------------------
# Metrics and the run
# --------------------------------------------------------------------------------------------

def auroc(y, p) -> float:
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def bootstrap_auroc(y, p, groups, n_boot: int = 1000, seed: int = 0) -> list[float]:
    """95% interval of AUROC, resampling problems (not rows) with replacement."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    rows = {g: np.flatnonzero(groups == g) for g in uniq}
    vals = [auroc(y[idx], p[idx]) for idx in
            (np.concatenate([rows[g] for g in rng.choice(uniq, len(uniq))]) for _ in range(n_boot))]
    return [float(v) for v in np.nanpercentile(vals, [2.5, 97.5])]


def method_summary(rows: list[dict], oof: dict, sd: StudyData) -> tuple[dict, np.ndarray]:
    """Fold metrics, and AUROC of the seed-averaged out-of-fold scores: pooled (with a bootstrap CI over
    problems), per level and within the uncertain confidence band. Returns (summary, averaged scores)."""
    p = np.mean([oof[s] for s in sorted(oof)], 0)
    band = (sd.p_min >= UNCERTAIN[0]) & (sd.p_min <= UNCERTAIN[1])
    return {"folds": summarize(rows), "auroc_per_seed": [auroc(sd.y, oof[s]) for s in sorted(oof)],
            "auroc": auroc(sd.y, p), "auroc_ci95": bootstrap_auroc(sd.y, p, sd.groups),
            "by_level": {lv: auroc(sd.y[sd.level == lv], p[sd.level == lv]) for lv in LEVELS if (sd.level == lv).any()},
            "uncertain_band": {"n": int(band.sum()), "auroc": auroc(sd.y[band], p[band])}}, p


def transfer(fit_predicts: dict, sd: StudyData, seeds, train_levels=("medium", "hard"), test_level="xhard") -> dict:
    """Train on ``train_levels``, test on ``test_level``: AUROC per method (mean and std over seeds)."""
    tr, te = np.flatnonzero(np.isin(sd.level, train_levels)), np.flatnonzero(sd.level == test_level)
    out = {}
    for name, fp in fit_predicts.items():
        a = [auroc(sd.y[te], fp(tr, te, s)) for s in seeds]
        out[name] = {"auroc": float(np.mean(a)), "std": float(np.std(a)), "n_test": len(te)}
        print(f"transfer {name}: {out[name]}", flush=True)
    return out


def overfit_check(sd: StudyData, cfg: TrainConfig, fetch, n: int = 32, **kw) -> float:
    """Sanity check: AUROC of graphconv on (mostly) its own ``n`` training graphs, without early stopping (~1)."""
    rng = np.random.default_rng(0)
    pos, neg = np.flatnonzero(sd.y == 1), np.flatnonzero(sd.y == 0)
    k = min(n // 2, len(pos), len(neg))
    idx = np.concatenate([rng.choice(pos, k, replace=False), rng.choice(neg, k, replace=False)])
    long = TrainConfig(**{**asdict(cfg), "max_epochs": max(cfg.max_epochs, 100), "patience": 10 ** 6})
    return auroc(sd.y[idx], gnn_method(sd, "graphconv", long, fetch, **kw)(idx, idx, 0))


def run_study(sd: StudyData, out: Path, methods, seeds, ablation_seeds, cfg: TrainConfig, fetch,
              crv_X: np.ndarray, n_folds: int = 5, do_transfer: bool = False, n_model_layers: int = 26,
              max_pos: int = 64, meta: dict | None = None) -> dict:
    """Run ``methods`` (names from ``method_specs``; stacking needs graphconv first) and write the outputs."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "cv").mkdir(exist_ok=True)
    specs = method_specs(sd, cfg, fetch, crv_X, n_model_layers, max_pos)
    summary = {"meta": {**(meta or {}), "n_rows": len(sd.y), "n_incorrect": int(sd.y.sum()),
                        "n_problems": len(np.unique(sd.groups)),
                        "rows_by_level": {lv: int((sd.level == lv).sum()) for lv in np.unique(sd.level)}},
               "methods": {}}
    oofs, averaged = {}, {}
    for name in methods:
        t = time.perf_counter()
        seeds_m = ablation_seeds if name in ABLATED else seeds
        if name == "conf_min+graphconv":
            if "graphconv" not in oofs:
                raise ValueError("conf_min+graphconv stacks graphconv's out-of-fold scores: run graphconv first")
            fp, spec = stacked(sd.y, [1 - sd.p_min, oofs["graphconv"]]), {"needs": "graphconv"}
        else:
            build, spec = specs[name]
            fp = build()
        key = json.dumps({"method": name, "n_rows": len(sd.y), "n_folds": n_folds, **spec}, sort_keys=True)
        ckpt = out / "cv" / f"{name}-{hashlib.sha1(key.encode()).hexdigest()[:8]}.jsonl"
        rows, oofs[name] = grouped_cv(sd.y, sd.groups, fp, n_folds, seeds_m, ckpt)
        summary["methods"][name], averaged[name] = method_summary(rows, oofs[name], sd)
        summary["methods"][name]["seconds"] = time.perf_counter() - t
        print(f"{name}: AUROC {summary['methods'][name]['auroc']:.3f} "
              f"({summary['methods'][name]['seconds']:.0f} s)", flush=True)
        jsonl.save_text(out / "summary.json", json.dumps(summary, indent=2, default=float))
    if do_transfer:
        summary["transfer_medium_hard_to_xhard"] = transfer(
            {n: specs[n][0]() for n in TRANSFER if n in specs}, sd, seeds)
    with open(out / "oof.jsonl", "w") as f:
        for i in range(len(sd.y)):
            f.write(json.dumps({"problem_id": sd.groups[i], "step_idx": int(sd.data[i].step_idx), "level": sd.level[i],
                                "y": int(sd.y[i]), "p_final": float(sd.p_final[i]), "p_min": float(sd.p_min[i]),
                                **{n: float(p[i]) for n, p in averaged.items()}}) + "\n")
    jsonl.save_text(out / "summary.json", json.dumps(summary, indent=2, default=float))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="an `experiments dataset` output directory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--anchor", default="final", choices=["final", "min"])
    ap.add_argument("--methods", nargs="+", help=f"default: {' '.join(MAIN + ABLATED)}")
    ap.add_argument("--no-ablations", action="store_true")
    ap.add_argument("--transfer", action="store_true", help="also train on medium+hard, test on xhard")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--ablation-seeds", type=int, default=1)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--processes", type=int, default=8, help="for the CRV statistics")
    ap.add_argument("--node-threshold", type=float, default=0.8)
    ap.add_argument("--edge-threshold", type=float, default=0.98)
    ap.add_argument("--max-epochs", type=int, default=TrainConfig.max_epochs)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = TrainConfig(device="cuda" if torch.cuda.is_available() else "cpu", max_epochs=a.max_epochs)

    cache = a.out / f"study_data_{a.anchor}_{a.node_threshold}_{a.edge_threshold}.pt"
    if cache.exists():
        sd = torch.load(cache, weights_only=False)
    else:
        sd = load_study(a.run, token_classes(a.out / "token_classes.pt"), a.anchor, a.node_threshold,
                        a.edge_threshold)
        jsonl.save_atomic(sd, cache)
    print(f"{len(sd.y)} rows, {int(sd.y.sum())} incorrect, {len(np.unique(sd.groups))} problems", flush=True)
    crv_X = crv_matrix(sd.data, a.out / f"crv_{a.anchor}_{a.node_threshold}_{a.edge_threshold}.npy", a.processes)

    methods = a.methods or list(MAIN) + ([] if a.no_ablations else list(ABLATED))
    needs_pca = any(m in ("graphconv", "deepsets") or m.startswith("graphconv_") for m in methods) or a.transfer
    fetch = CachedFetch(graph_data.decoder_fetcher(gemma.load_transcoders("cpu"))) if needs_pca else None
    if fetch is not None:  # is there structure for the PCA to find? (compare with random unit vectors)
        pca = graph_data.DecoderPCA(N_PCA).fit(sd.data, fetch)
        meta = {"decoder_pca_evr": pca.explained_variance_ratio.tolist(),
                "random_unit_evr": graph_data.random_unit_evr(pca.n_fit, pca.components.shape[1], N_PCA).tolist(),
                "overfit_train_auroc": overfit_check(sd, cfg, fetch)}
    else:
        meta = {}
    meta |= {"anchor": a.anchor, "thresholds": [a.node_threshold, a.edge_threshold], "seeds": a.seeds,
             "ablation_seeds": a.ablation_seeds, "folds": a.folds, "device": cfg.device}
    run_study(sd, a.out, methods, range(a.seeds), range(a.ablation_seeds), cfg, fetch, crv_X, a.folds,
              a.transfer, meta=meta)


if __name__ == "__main__":
    main()
