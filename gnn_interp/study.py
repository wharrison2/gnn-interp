"""Main study: GNNs vs baselines on one graph dataset, every method on the same problem-grouped folds.

    python -m gnn_interp.study --run runs/dataset_full --out runs/study [--transfer]
    python -m gnn_interp.study --bundle hint_bundle --task motivated_vs_natural --out runs/hint_study

``--run`` is an ``experiments dataset`` directory (``manifest.jsonl``, ``graphs/``, ``records/`` with line
probabilities, ``resid/``). Rows: the labelled computing steps at one anchor (``--anchor``, default "final").
Each method is a ``train.FitPredict``; ``train.grouped_cv`` runs them all on the same folds per seed:

    confidence  conf_final (1 - probability of the line's final token), conf_min (1 - probability of its
                least-confident token: the strongest calibration baseline); no training
    text        operands: difficulty features + GBM (no answer, no graph)
    probe       logistic regression on the residual stream at the anchor's last input (layer ``PROBE_LAYER``);
                probe_sweep: its layer chosen per fold by inner CV (``--probe-layers``; per-layer AUROC in the
                summary's ``probe_layers``); probe_concat: on ``CONCAT_LAYERS`` concatenated
    graph stats graph_size; crv / crv_rf / crv_lr: CRV-style statistics + GBM / random forest / logistic
                regression; crv_no_logit: GBM without the logit statistics
    gnn         graphconv, deepsets: decoder-PCA node features fit per fold
    stack       conf_min+graphconv: logistic regression on both out-of-fold scores (does the graph add
                anything to confidence?; mildly optimistic, see ``baselines.hybrid_baseline``)
    ablations   graphconv with shuffled edges, without decoder PCA, with random decoder directions, without
                logit nodes, without influence columns, without layer/position embeddings, and trained on
                shuffled labels (a sanity check: AUROC ~0.5); deepsets without decoder PCA (with graphconv,
                deepsets and graphconv_no_pca: edges x decoder directions, i.e. structure vs representations)
    variants    graphconv with 1, 3 or 4 conv layers (default 2), with a virtual node; opt-in (``--methods``)

``--balance-levels`` (task error) keeps as many incorrect as correct steps at each difficulty level
(``balanced_rows``), so the level predicts nothing. ``--transfer`` also trains on medium + hard and tests on xhard. Each method's folds are checkpointed in
``cv/<method>-<config hash>.jsonl`` (with each GNN fit's epochs, best validation score and train AUROC), so a
preempted run resumes. Writes ``summary.json`` (updated after each method) and ``oof.jsonl`` (per row:
seed-averaged out-of-fold probability of every method).

``--task`` (``hint_tasks.TASKS``) runs a hint task on a ``hint_graphs`` bundle (``--bundle``): the label and rows
come from the manifest's ``cls``/``split``; test_no_hint rows are never trained on and are scored by every fold
model (``hint`` in each method's summary). Hint tasks add the text-only shortcuts (``hint_tasks.SHORTCUTS``,
``metadata``) and default to 1 fold seed with 5-seed GNN ensembles (``--ensemble``).
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import math
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch_geometric.data import Data

from . import baselines, gemma, graph_data, hint_tasks, jsonl
from .experiments import LEVELS
from .train import TrainConfig, ensemble, gnn_fit_predict, grouped_cv, summarize

N_PCA, PROBE_LAYER = 8, 18  # probe layer: the best one in the calibration run
LEVEL_OF_OPS = {v["n_ops"]: k for k, v in LEVELS.items()}
UNCERTAIN = (0.3, 0.9)  # p_min band where confidence alone is ambiguous
MAIN = ("conf_final", "conf_min", "operands", "probe", "graph_size", "crv", "crv_rf", "crv_lr", "crv_no_logit",
        "graphconv", "deepsets", "conf_min+graphconv")
ABLATED = ("graphconv_no_pca", "deepsets_no_pca", "graphconv_shuffled_edges", "graphconv_random_pca",
           "graphconv_no_logits", "graphconv_no_influence", "graphconv_no_position", "graphconv_shuffled_labels")
VARIANTS = ("graphconv_conv1", "graphconv_conv3", "graphconv_conv4", "graphconv_vn")  # not run by default
# ABLATED and VARIANTS run at --ablation-seeds; compare them with graphconv averaged over as many seeds
TRANSFER = ("conf_final", "conf_min", "operands", "probe", "crv", "graphconv", "deepsets")
CONCAT_LAYERS = (6, 12, 18, 24)
HINT_MAIN = ("conf_final", "conf_min", "operands", "probe", "probe_sweep", "probe_concat", "graph_size", "crv",
             "crv_rf", "crv_lr", "crv_no_logit", *hint_tasks.SHORTCUTS, "metadata", "graphconv", "deepsets",
             "conf_min+graphconv")
GNNS = ("graphconv", "deepsets", *ABLATED, *VARIANTS)


@dataclass
class StudyData:
    """The study's rows (labelled computing steps at one anchor) and per-row inputs of the baselines."""

    data: list          # PyG ``Data`` (``graph_data.load_dataset``), pruned at the study's thresholds
    y: np.ndarray       # 1 = incorrect step
    groups: np.ndarray  # problem IDs: folds never split a problem
    level: np.ndarray
    p_final: np.ndarray  # probability of the line's final token (hint rows: of the anchor token)
    p_min: np.ndarray    # lowest probability over the line's tokens
    resid: np.ndarray    # (n, n_slots, d_model) residual stream at the anchor's last input position
    info: dict | None = None  # hint rows: manifest field -> per-row array (``hint_tasks``)
    resid_layers: tuple | None = None  # hidden-state index of each resid slot (None: slot i = index i)
    crv: np.ndarray | None = None  # precomputed ``crv_matrix`` (optional)


def resid_layers(sd: StudyData) -> list[int]:
    return list(sd.resid_layers) if sd.resid_layers is not None else list(range(sd.resid.shape[1]))


def resid_at(sd: StudyData, layer: int) -> np.ndarray:
    """(n, d) float32 residual stream at hidden-state index ``layer`` (0 = embeddings)."""
    have = resid_layers(sd)
    if layer not in have:
        raise ValueError(f"residual stream at layer {layer} was not saved; saved layers: {have}")
    return sd.resid[:, have.index(layer)].astype(np.float32)


def balanced_rows(sd: StudyData, seed: int = 0) -> np.ndarray:
    """Sorted row indices with equally many incorrect and correct steps at each level: every row of the
    level's rarer label and a random sample of the other's."""
    rng = np.random.default_rng(seed)
    keep = []
    for lv in np.unique(sd.level):
        by_label = [np.flatnonzero((sd.level == lv) & (sd.y == v)) for v in (0, 1)]
        n = min(map(len, by_label))
        keep += [rng.choice(idx, n, replace=False) for idx in by_label]
    return np.sort(np.concatenate(keep))


def subset(sd: StudyData, rows) -> StudyData:
    """``sd`` restricted to ``rows`` (the graphs are shared, not copied)."""
    rows = np.asarray(rows)
    take = lambda a: None if a is None else np.asarray(a)[rows]  # noqa: E731
    return dataclasses.replace(sd, data=[sd.data[i] for i in rows], y=sd.y[rows], groups=sd.groups[rows],
                               level=sd.level[rows], p_final=sd.p_final[rows], p_min=sd.p_min[rows],
                               resid=sd.resid[rows], crv=take(sd.crv),
                               info=None if sd.info is None else {k: take(v) for k, v in sd.info.items()})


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
               pca: str | None = "fit", ablation: str | None = None, shuffle_labels: bool = False,
               val_frac: float = 0.15, **model_kw):
    """``train.gnn_fit_predict`` over the study rows. ``pca``: "fit" (decoder PCA per fold), "random" (random
    directions) or None (columns left at zero). ``ablation``: a ``graph_data.ablate`` mode for every graph
    ("drop_logits" switches the readout to mean + max). ``shuffle_labels``: train on permuted labels.
    ``model_kw``: extra ``GraphClassifier`` arguments (``n_conv``, ``virtual_node``)."""
    data = sd.data
    if ablation:
        data = [graph_data.ablate(d, ablation, seed=i) for i, d in enumerate(data)]
    if shuffle_labels:
        perm = np.random.default_rng(0).permutation(len(data))
        data = [_with_y(d, sd.y[j]) for d, j in zip(data, perm)]
    kwargs = dict(type_dims=graph_data.type_dims(N_PCA), conv=conv, n_model_layers=n_model_layers, max_pos=max_pos,
                  readout="pool" if ablation == "drop_logits" else "all", **model_kw)
    decoder_pca = None if pca is None else graph_data.DecoderPCA(N_PCA, random_baseline=pca == "random")
    return gnn_fit_predict(data, kwargs, cfg, val_frac, pca=decoder_pca, fetch=fetch if decoder_pca else None)


def method_specs(sd: StudyData, cfg: TrainConfig, fetch, crv_X: np.ndarray, n_model_layers: int = 26,
                 max_pos: int = 64, n_ensemble: int = 1, probe_layers=None) -> dict:
    """Name -> (zero-argument builder of the FitPredict, its config for the checkpoint hash). GNNs average
    ``n_ensemble`` seeds per fold. ``probe_layers``: probe_sweep's candidates (default every saved layer).
    Hint rows (``sd.info``) add ``hint_tasks.shortcut_specs``; operands needs the step text."""
    y = sd.y
    gnn = dict(cfg=asdict(cfg), n_pca=N_PCA) | ({"ensemble": n_ensemble} if n_ensemble > 1 else {})
    g = lambda conv, **kw: lambda: ensemble(  # noqa: E731
        gnn_method(sd, conv, cfg, fetch, n_model_layers, max_pos, **kw), n_ensemble)
    probe = lambda: baselines.matrix_fit_predict(resid_at(sd, PROBE_LAYER), y, baselines.probe_model())  # noqa: E731
    sweep = [int(x) for x in (probe_layers or resid_layers(sd))]
    concat = [x for x in CONCAT_LAYERS if x in resid_layers(sd)]
    specs = {
        "conf_final": (lambda: fixed_scores(1 - sd.p_final), {}),
        "conf_min": (lambda: fixed_scores(1 - sd.p_min), {}),
        "probe": (probe, {"layer": PROBE_LAYER, "C": 0.01}),
        "probe_sweep": (lambda: baselines.layer_sweep_fit_predict(lambda layer: resid_at(sd, layer), sweep, y,
                                                                  sd.groups), {"layers": sweep, "C": 0.01}),
        "probe_concat": (lambda: baselines.matrix_fit_predict(
            np.concatenate([resid_at(sd, x) for x in concat], 1), y, baselines.probe_model()),
            {"layers": concat, "C": 0.01}),
        "graph_size": (lambda: baselines.graph_size_baseline(sd.data), {}),
        "crv": (lambda: baselines.crv_matrix_fit_predict(crv_X, y, "hgb"), {}),
        "crv_rf": (lambda: baselines.crv_matrix_fit_predict(crv_X, y, "rf"), {}),
        "crv_lr": (lambda: baselines.crv_matrix_fit_predict(crv_X, y, "lr"), {}),
        "crv_no_logit": (lambda: baselines.crv_matrix_fit_predict(crv_X[:, :-2], y, "hgb"), {}),
        "graphconv": (g("graphconv"), gnn),
        "deepsets": (g("deepsets"), gnn),
        "graphconv_shuffled_edges": (g("graphconv", ablation="shuffle_edges"), gnn),
        "graphconv_no_pca": (g("graphconv", pca=None), gnn),
        "deepsets_no_pca": (g("deepsets", pca=None), gnn),
        "graphconv_random_pca": (g("graphconv", pca="random"), gnn),
        "graphconv_no_logits": (g("graphconv", ablation="drop_logits"), gnn),
        "graphconv_no_influence": (g("graphconv", ablation="drop_influence"), gnn),
        "graphconv_no_position": (g("graphconv", ablation="drop_position"), gnn),
        "graphconv_shuffled_labels": (g("graphconv", shuffle_labels=True), gnn),
        **{f"graphconv_conv{k}": (g("graphconv", n_conv=k), gnn) for k in (1, 3, 4)},
        "graphconv_vn": (g("graphconv", virtual_node=True), gnn),
    }
    if all(hasattr(d, "line") for d in sd.data):
        specs["operands"] = (lambda: baselines.operand_baseline(sd.data), {})
    if sd.info is not None:
        specs |= hint_tasks.shortcut_specs(sd)
    return specs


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


def fit_stats(rows: list[dict]) -> dict:
    """Mean over folds (and ensemble members) of each logged fit statistic (``train.grouped_cv``'s ``fit``:
    GNN epochs, best validation score, train AUROC); the probe sweep's chosen layers as a list."""
    fits = [r["fit"] for r in rows if "fit" in r]
    out = {}
    for key in fits[0] if fits else []:
        if key == "layer":
            out["layers_chosen"] = [f[key] for f in fits]
        elif key != "inner_auroc":
            out[key] = float(np.nanmean(np.concatenate([np.atleast_1d(f[key]) for f in fits]).astype(float)))
    return out


def method_summary(rows: list[dict], oof: dict, sd: StudyData, cv_rows=None) -> tuple[dict, np.ndarray]:
    """Fold metrics, logged fit statistics, and AUROC of the seed-averaged out-of-fold scores over ``cv_rows``
    (default all): pooled (with a bootstrap CI over problems), per level and within the uncertain confidence
    band. Returns (summary, averaged scores of every row)."""
    p = np.mean([oof[s] for s in sorted(oof)], 0)
    r = np.arange(len(sd.y)) if cv_rows is None else np.asarray(cv_rows)
    y, pr, level, p_min = sd.y[r], p[r], sd.level[r], sd.p_min[r]
    band = (p_min >= UNCERTAIN[0]) & (p_min <= UNCERTAIN[1])
    out = {"folds": summarize(rows), "auroc_per_seed": [auroc(y, oof[s][r]) for s in sorted(oof)],
           "auroc": auroc(y, pr), "auroc_ci95": bootstrap_auroc(y, pr, sd.groups[r]),
           "by_level": {lv: auroc(y[level == lv], pr[level == lv]) for lv in np.unique(level)},
           "uncertain_band": {"n": int(band.sum()), "auroc": auroc(y[band], pr[band])}}
    if stats := fit_stats(rows):
        out["fit"] = stats
    return out, p


def transfer(fit_predicts: dict, sd: StudyData, seeds, train_levels=("medium", "hard"), test_level="xhard") -> dict:
    """Train on ``train_levels``, test on ``test_level``: AUROC per method (mean and std over seeds)."""
    tr, te = np.flatnonzero(np.isin(sd.level, train_levels)), np.flatnonzero(sd.level == test_level)
    out = {}
    for name, fp in fit_predicts.items():
        a = [auroc(sd.y[te], fp(tr, te, s)) for s in seeds]
        out[name] = {"auroc": float(np.mean(a)), "std": float(np.std(a)), "n_test": len(te)}
        print(f"transfer {name}: {out[name]}", flush=True)
    return out


def overfit_check(sd: StudyData, cfg: TrainConfig, fetch, n: int = 32, steps: int = 2000, batch_size: int = 8,
                  rows=None, **kw) -> dict:
    """Sanity check: can graphconv fit ``n`` (class-balanced) graphs from ``rows``? Trained on all of them
    for ~``steps`` optimiser steps at ``batch_size``, validated on themselves, no early stopping: train AUROC ~1.
    (The first version held out 15% and got ~200 steps at batch 32, too few to say anything.)"""
    rng = np.random.default_rng(0)
    r = np.arange(len(sd.y)) if rows is None else np.asarray(rows)
    pos, neg = r[sd.y[r] == 1], r[sd.y[r] == 0]
    k = min(n // 2, len(pos), len(neg))
    idx = np.concatenate([rng.choice(pos, k, replace=False), rng.choice(neg, k, replace=False)])
    per_epoch = math.ceil(len(idx) / batch_size)
    long = TrainConfig(**{**asdict(cfg), "batch_size": batch_size, "max_epochs": math.ceil(steps / per_epoch),
                          "patience": 10 ** 6})
    p = gnn_method(sd, "graphconv", long, fetch, val_frac=0, **kw)(idx, idx, 0)
    return {"train_auroc": auroc(sd.y[idx], p), "n": len(idx), "steps": long.max_epochs * per_epoch}


def _checkpoint(out: Path, name: str, n_rows: int, n_folds: int, task: str, spec: dict) -> Path:
    key = {"method": name, "n_rows": n_rows, "n_folds": n_folds, **spec} | ({"task": task} if task != "error" else {})
    return out / "cv" / f"{name}-{hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:8]}.jsonl"


def probe_layer_aurocs(sd: StudyData, out: Path, layers, cv_rows, n_folds: int, task: str) -> dict:
    """Out-of-fold AUROC of the probe at each layer (fold seed 0). Picking the best of these is optimistic; the
    headline is ``probe_sweep``, whose layer is chosen inside each fold."""
    res = {}
    for layer in layers:
        fp = baselines.matrix_fit_predict(resid_at(sd, layer), sd.y, baselines.probe_model())
        ckpt = _checkpoint(out, f"probe_layer{layer}", len(cv_rows), n_folds, task, {"C": 0.01})
        _, oof = grouped_cv(sd.y, sd.groups, fp, n_folds, [0], ckpt, rows=cv_rows)
        res[int(layer)] = auroc(sd.y[cv_rows], oof[0][cv_rows])
    return res


def _row_info(sd: StudyData, i: int) -> dict:
    """Manifest fields of row ``i`` as JSON values."""
    return {k: v[i].item() if hasattr(v[i], "item") else v[i] for k, v in (sd.info or {}).items()}


def run_study(sd: StudyData, out: Path, methods, seeds, ablation_seeds, cfg: TrainConfig, fetch,
              crv_X: np.ndarray, n_folds: int = 5, do_transfer: bool = False, n_model_layers: int = 26,
              max_pos: int = 64, meta: dict | None = None, task: str = "error", n_ensemble: int = 1,
              probe_layers=None) -> dict:
    """Run ``methods`` (names from ``method_specs``; stacking needs graphconv first) on ``task``'s rows
    (``hint_tasks.task_rows``) and write the outputs."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "cv").mkdir(exist_ok=True)
    sd, cv_rows, test_rows = hint_tasks.task_rows(sd, task)
    specs = method_specs(sd, cfg, fetch, crv_X, n_model_layers, max_pos, n_ensemble, probe_layers)
    if unknown := [m for m in methods if m not in specs and m != "conf_min+graphconv"]:
        raise ValueError(f"unknown or unavailable methods {unknown}; available: {sorted(specs)}")
    y = sd.y[cv_rows]
    summary = {"meta": {**(meta or {}), "task": task, "n_rows": len(cv_rows),
                        ("n_incorrect" if task == "error" else "n_positive"): int(y.sum()),
                        "n_problems": len(np.unique(sd.groups[cv_rows])), "n_test_no_hint": len(test_rows),
                        "rows_by_level": {lv: int((sd.level[cv_rows] == lv).sum())
                                          for lv in np.unique(sd.level[cv_rows])}},
               "methods": {}}
    if "probe_sweep" in methods:
        summary["probe_layers"] = probe_layer_aurocs(sd, out, specs["probe_sweep"][1]["layers"], cv_rows, n_folds,
                                                     task)
    oofs, averaged = {}, {}
    for name in methods:
        t = time.perf_counter()
        seeds_m = ablation_seeds if name in ABLATED + VARIANTS else seeds
        if name == "conf_min+graphconv":
            if "graphconv" not in oofs:
                raise ValueError("conf_min+graphconv stacks graphconv's out-of-fold scores: run graphconv first")
            fp, spec = stacked(sd.y, [1 - sd.p_min, oofs["graphconv"]]), {"needs": "graphconv"}
        else:
            build, spec = specs[name]
            fp = build()
        ckpt = _checkpoint(out, name, len(cv_rows), n_folds, task, spec)
        rows, oofs[name] = grouped_cv(sd.y, sd.groups, fp, n_folds, seeds_m, ckpt, rows=cv_rows, extra=test_rows)
        summary["methods"][name], averaged[name] = method_summary(rows, oofs[name], sd, cv_rows)
        m = summary["methods"][name]
        if task != "error":
            m["hint"] = hint_tasks.hint_report(averaged[name], sd, cv_rows, test_rows, task)
        m["seconds"] = time.perf_counter() - t
        print(f"{name}: AUROC {m['auroc']:.3f} ({m['seconds']:.0f} s)", flush=True)
        jsonl.save_text(out / "summary.json", json.dumps(summary, indent=2, default=float))
    if do_transfer and task == "error":
        summary["transfer_medium_hard_to_xhard"] = transfer(
            {n: specs[n][0]() for n in TRANSFER if n in specs}, sd, seeds)
    with open(out / "oof.jsonl", "w") as f:
        for i in np.concatenate([cv_rows, test_rows]):
            f.write(json.dumps({"problem_id": sd.groups[i], "step_idx": int(getattr(sd.data[i], "step_idx", -1)),
                                "level": sd.level[i], "y": int(sd.y[i]), "p_final": float(sd.p_final[i]),
                                "p_min": float(sd.p_min[i]), **_row_info(sd, i),
                                **{n: float(p[i]) for n, p in averaged.items()}}) + "\n")
    jsonl.save_text(out / "summary.json", json.dumps(summary, indent=2, default=float))
    return summary


def results_table(summary: dict) -> str:
    """Markdown table of a summary: AUROC [CI], mean train AUROC of GNN fits, and for hint tasks the
    test_no_hint AUROC and the hint gap."""
    hint = summary["meta"].get("task", "error") != "error"
    head = "| method | AUROC [95% CI] | train AUROC |" + (" test_no_hint AUROC | hint gap |" if hint else "")
    lines = [head, "|" + "---|" * head.count(" |")]
    for name, m in summary["methods"].items():
        row = f"| {name} | {m['auroc']:.3f} [{m['auroc_ci95'][0]:.3f}, {m['auroc_ci95'][1]:.3f}] | " \
              f"{m.get('fit', {}).get('train_auroc', float('nan')):.3f} |"
        if hint:
            row += f" {m['hint']['test_no_hint']['auroc']:.3f} | {m['hint']['hint_gap']['gap']:+.3f} |"
        lines.append(row)
    return "\n".join(lines)


def default_fetch() -> CachedFetch:
    """Decoder fetcher from the GemmaScope transcoders (downloaded on first use; read lazily from disk)."""
    return CachedFetch(graph_data.decoder_fetcher(gemma.load_transcoders("cpu")))


def run_task(sd: StudyData, out: Path, task: str = "error", methods=None, seeds: int | None = None,
             n_ensemble: int | None = None, fetch=None, n_folds: int = 5, ablations: bool = True,
             ablation_seeds: int = 1, do_transfer: bool = False, processes: int = 8, probe_layers=None,
             cfg: TrainConfig | None = None, crv_cache: Path | None = None, meta: dict | None = None) -> dict:
    """The whole study for one task: defaults (error: ``MAIN`` + ``ABLATED``, 5 fold seeds; hint tasks:
    ``HINT_MAIN``, 1 fold seed, 5-seed GNN ensembles), CRV matrix (cached), decoder-PCA check, overfit check,
    then ``run_study``. ``fetch``: decoder fetcher (default ``default_fetch()`` when a GNN runs)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    hint = task != "error"
    seeds = seeds or (1 if hint else 5)
    n_ensemble = n_ensemble or (5 if hint else 1)
    cfg = cfg or TrainConfig(device="cuda" if torch.cuda.is_available() else "cpu")
    sd_task, cv_rows, _ = hint_tasks.task_rows(sd, task)
    if methods is None:
        have = set(method_specs(sd_task, cfg, None, None)) | {"conf_min+graphconv"}
        methods = [m for m in (HINT_MAIN if hint else MAIN + (ABLATED if ablations else ())) if m in have]
    print(f"task {task}: {len(cv_rows)} rows, {int(sd_task.y[cv_rows].sum())} positive, "
          f"{len(np.unique(sd.groups[cv_rows]))} problems", flush=True)
    crv_X = sd.crv
    if crv_X is None and any(m.startswith("crv") for m in methods):
        crv_X = crv_matrix(sd.data, crv_cache or out / "crv.npy", processes)
    meta = dict(meta or {})
    if any(m in GNNS for m in methods) or (do_transfer and not hint):
        fetch = fetch or default_fetch()
        pca = graph_data.DecoderPCA(N_PCA).fit(sd.data, fetch)  # is there structure for the PCA to find?
        meta |= {"decoder_pca_evr": pca.explained_variance_ratio.tolist(),
                 "random_unit_evr": graph_data.random_unit_evr(pca.n_fit, pca.components.shape[1], N_PCA).tolist(),
                 "overfit": overfit_check(sd_task, cfg, fetch, rows=cv_rows)}
    meta |= {"seeds": seeds, "ablation_seeds": ablation_seeds, "ensemble": n_ensemble, "folds": n_folds,
             "device": cfg.device}
    return run_study(sd, out, methods, range(seeds), range(ablation_seeds), cfg, fetch, crv_X, n_folds,
                     do_transfer, meta=meta, task=task, n_ensemble=n_ensemble, probe_layers=probe_layers)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", type=Path, help="an `experiments dataset` output directory (task error)")
    src.add_argument("--bundle", type=Path, help="a `hint_graphs` bundle (hint tasks)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--task", default="error", choices=["error", *hint_tasks.TASKS])
    ap.add_argument("--anchor", default="final", choices=["final", "min"])
    ap.add_argument("--methods", nargs="+", help=f"default: {' '.join(MAIN + ABLATED)}; hint tasks: "
                                                 f"{' '.join(HINT_MAIN)}; opt-in: {' '.join(VARIANTS)}")
    ap.add_argument("--no-ablations", action="store_true")
    ap.add_argument("--balance-levels", action="store_true",
                    help="task error: as many incorrect as correct steps at each level (balanced_rows)")
    ap.add_argument("--transfer", action="store_true", help="also train on medium+hard, test on xhard")
    ap.add_argument("--seeds", type=int, help="fold seeds (default 5; hint tasks 1)")
    ap.add_argument("--ensemble", type=int, help="GNN seeds averaged per fold (default 1; hint tasks 5)")
    ap.add_argument("--ablation-seeds", type=int, default=1, help="fold seeds of the ablations and variants")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--probe-layers", type=int, nargs="+", help="probe_sweep candidates (default: all saved)")
    ap.add_argument("--processes", type=int, default=8, help="for the CRV statistics")
    ap.add_argument("--node-threshold", type=float, default=0.8)
    ap.add_argument("--edge-threshold", type=float, default=0.98)
    ap.add_argument("--max-epochs", type=int, default=TrainConfig.max_epochs)
    a = ap.parse_args(argv)
    if (a.task == "error") != (a.run is not None):
        ap.error("--run goes with --task error, --bundle with the hint tasks")
    if a.balance_levels and a.task != "error":
        ap.error("--balance-levels is for --task error")
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = TrainConfig(device="cuda" if torch.cuda.is_available() else "cpu", max_epochs=a.max_epochs)
    fetch, crv_cache, meta = None, a.out / "crv.npy", {}
    if a.bundle:
        sd, fetch = hint_tasks.load_hint_study(a.bundle)
        meta["bundle"] = str(a.bundle)
    else:
        tag = f"{a.anchor}_{a.node_threshold}_{a.edge_threshold}"
        cache = a.out / f"study_data_{tag}.pt"
        if cache.exists():
            sd = torch.load(cache, weights_only=False)
        else:
            sd = load_study(a.run, token_classes(a.out / "token_classes.pt"), a.anchor, a.node_threshold,
                            a.edge_threshold)
            jsonl.save_atomic(sd, cache)
        crv_cache = a.out / f"crv_{tag}.npy"
        meta |= {"anchor": a.anchor, "thresholds": [a.node_threshold, a.edge_threshold]}
        if a.balance_levels:  # CRV statistics of every row (cached), then the balanced rows
            sd.crv = crv_matrix(sd.data, crv_cache, a.processes)
            sd = subset(sd, balanced_rows(sd))
            meta["balanced_levels"] = True
    summary = run_task(sd, a.out, a.task, a.methods, a.seeds, a.ensemble, fetch, a.folds, not a.no_ablations,
                       a.ablation_seeds, a.transfer, a.processes, a.probe_layers, cfg, crv_cache, meta)
    print(results_table(summary))


if __name__ == "__main__":
    main()
