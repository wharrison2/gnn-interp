"""Cheap calibration experiments that size the real run: memory, class balance, attribution cost, GNN time.

Run from the repo root, e.g. on a GPU VM or Colab::

    python -m gnn_interp.experiments memory  --out runs/memory                       # 1. memory fit
    python -m gnn_interp.experiments balance --out runs/balance --n 70               # 3. class balance + residuals
    python -m gnn_interp.experiments batch   --out runs/batch --steps runs/balance --n 5   # attribution batch size
    python -m gnn_interp.experiments precision --out runs/precision --steps runs/balance --n 10  # fp32 vs bf16
    python -m gnn_interp.experiments sizes   --out runs/sizes --steps runs/balance --n 100  # 2. timing + size
    python -m gnn_interp.experiments gnn     --out runs/gnn --data runs/sizes/data.pt      # 4. GNN epoch time
    python -m gnn_interp.experiments cv      --out runs/cv --data runs/sizes/data.pt       # 5. CV dry run
    python -m gnn_interp.experiments probe   --out runs/probe --steps runs/balance         # residual probe (CPU)
    python -m gnn_interp.experiments dataset --out runs/dataset --steps runs/balance \\
        --confidence runs/confidence/confidence.jsonl                                      # 6. first dataset

``balance`` runs first: it generates and labels the steps that ``batch``, ``precision``, ``sizes`` and ``probe`` use.
``dataset`` reuses its generations: it builds graphs at both anchors for problems selected from them.
Problems, grading and graph building are Ananth's (``problems``, ``attribution``); this module only measures.
Each command writes a ``summary.json``; ``balance`` and ``sizes`` also write per-row ``.jsonl`` files and
skip rows already written, so a preempted spot VM can rerun the same command.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from . import attribution, gemma, jsonl, problems
from .graph_data import graph_to_data, type_dims

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
THRESHOLDS = [(0.6, 0.9), (0.8, 0.98), (0.95, 0.995)]  # (node, edge); the middle one is circuit-tracer's default
DEFAULT_THRESHOLD = (0.8, 0.98)
# difficulty levels: kwargs for ``problems.generate_problems`` (tune after the first ``balance`` run)
LEVELS = {"easy": dict(n_ops=2, operand_range=(1, 20), max_abs=999),
          "medium": dict(n_ops=3, operand_range=(1, 50), max_abs=9999),
          "hard": dict(n_ops=4, operand_range=(1, 99), max_abs=99999),
          "xhard": dict(n_ops=5, operand_range=(10, 999), max_abs=999999)}


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------

def _cuda() -> bool:
    return torch.cuda.is_available()


def _reset_peak():
    if _cuda():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def _peak_gb() -> float:
    if not _cuda():
        return float("nan")
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 1e9


def _free():
    gc.collect()
    if _cuda():
        torch.cuda.empty_cache()


def _isolated(fn, *args):
    """Run ``fn(*args)`` in a fresh (spawned) process, so a loaded model's host and GPU memory is fully released."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
        return ex.submit(fn, *args).result()  # raises BrokenProcessPool if the worker is killed (e.g. host OOM)


_read_jsonl, _append_jsonl = jsonl.read, jsonl.append  # interruption-safe (spot preemption)


def _write_json(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2, default=float))
    print(json.dumps(obj, indent=2, default=float))


def _mean(values) -> float:
    return float(np.mean(values)) if len(values) else float("nan")


def _quantiles(values) -> dict[str, float]:
    v = np.asarray(values, dtype=float)
    if not v.size:
        return dict.fromkeys(("mean", "p50", "p90", "max"), float("nan"))
    return {"mean": v.mean(), "p50": np.median(v), "p90": np.quantile(v, 0.9), "max": v.max()}


# --------------------------------------------------------------------------------------------
# 1. Memory fit
# --------------------------------------------------------------------------------------------

def memory_fit(configs=(("float32", False), ("bfloat16", False), ("bfloat16", True)),
               max_feature_nodes: int = 4096, batch_size: int = 256) -> list[dict]:
    """Peak GPU memory to load the model and build one attribution graph, per (dtype, lazy_encoder).

    The prompt is a medium problem with its reference solution, attributed at its final token. Each config
    runs in its own process (two loads in one process exhaust the VM's 32 GB of RAM). An out-of-memory error
    is recorded instead of raised.
    """
    rows = []
    for dtype, lazy in configs:
        rows.append(_isolated(_memory_one, dtype, lazy, max_feature_nodes, batch_size))
        print(rows[-1])
    return rows


def _memory_one(dtype: str, lazy: bool, max_feature_nodes: int, batch_size: int) -> dict:
    p = problems.generate_problems(1, **LEVELS["medium"])[0]
    text = p.prompt + "\n".join(problems.solve_steps(p.expression))
    row = {"dtype": dtype, "lazy_encoder": lazy, "max_feature_nodes": max_feature_nodes, "batch_size": batch_size}
    try:
        _reset_peak()
        model = gemma.load_model("cuda" if _cuda() else None, DTYPES[dtype], lazy_encoder=lazy)
        row["load_peak_gb"] = _peak_gb()
        tokens = model.ensure_tokenized(text)
        row["n_pos"] = len(tokens)
        _reset_peak()
        t = time.perf_counter()
        attribution.build_graph(model, tokens, len(tokens), max_feature_nodes=max_feature_nodes,
                                batch_size=batch_size)
        row["attr_peak_gb"], row["attr_seconds"] = _peak_gb(), time.perf_counter() - t
    except torch.OutOfMemoryError as e:
        row["oom"] = str(e).splitlines()[0]
    return row


# --------------------------------------------------------------------------------------------
# 3. Class balance (generation + labels; no attribution)
# --------------------------------------------------------------------------------------------

def class_balance(model, out_dir: Path, n_per_level: int, levels=tuple(LEVELS),
                  seed: int = 0, max_new_tokens: int = 192, save_resid: bool = True) -> dict:
    """Generate ``n_per_level`` problems per level, grade every step, and summarise error rates.

    Writes ``records/{problem_id}.pt`` (``gemma.run_problems``) and ``steps.jsonl`` (one row per step:
    the ``problems.StepGrade`` fields plus level, ``pos``, the problem's ``seconds`` (generation + error
    norms) and ``n_generated`` tokens; a problem without steps gets one row with ``step_idx=None``).
    ``generations.jsonl``: per problem, the expression, answer, generated text and whether it finished.
    With ``save_resid``, ``resid/{problem_id}.pt`` holds ``gemma.residual_stream`` at each step's ``pos - 1``
    (n_steps, n_layers + 1, d) for the residual-stream probe baseline (``probe_baseline``).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_dir, steps_path, resid_dir = out_dir / "records", out_dir / "steps.jsonl", out_dir / "resid"
    resid_dir.mkdir(exist_ok=True)
    done = {r["problem_id"] for r in _read_jsonl(steps_path)}
    for level in levels:
        for p in problems.generate_problems(n_per_level, seed=seed, **LEVELS[level]):
            if p.problem_id in done:
                continue
            t = time.perf_counter()
            rec = gemma.run_problems(model, {p.problem_id: p.prompt}, rec_dir, max_new_tokens)[0]
            timing = {"seconds": time.perf_counter() - t, "n_generated": len(rec["tokens"]) - rec["n_prompt"]}
            if save_resid and rec["steps"]:
                torch.save(gemma.residual_stream(model, rec["tokens"], [s["pos"] - 1 for s in rec["steps"]]),
                           resid_dir / f"{p.problem_id}.pt")
            _append_jsonl(out_dir / "generations.jsonl", {
                "problem_id": p.problem_id, "level": level, "expression": p.expression, "answer": p.value,
                "completion": model.tokenizer.decode(rec["tokens"][rec["n_prompt"]:]),
                "complete": rec.get("complete")})
            grades = attribution.label_record(rec, p, model.tokenizer)
            rows = [{**asdict(g), "pos": s["pos"]} for g, s in zip(grades, rec["steps"])] or [{"step_idx": None}]
            _append_jsonl(steps_path, *({"problem_id": p.problem_id, "level": level, **r, **timing} for r in rows))
    return summarize_balance(_read_jsonl(steps_path))


def regrade(steps_dir: Path, seed: int = 0) -> dict:
    """Recompute ``steps.jsonl`` labels from the saved records with the current grader (no generation).

    Problems are regenerated from ``LEVELS`` and ``seed`` (IDs are deterministic); timing fields are kept.
    The old file is kept as ``steps.jsonl.bak``.
    """
    path = steps_dir / "steps.jsonl"
    old = _read_jsonl(path)
    meta = {r["problem_id"]: (r["level"], {k: r[k] for k in ("seconds", "n_generated") if k in r}) for r in old}
    probs = {p.problem_id: p for level in {lv for lv, _ in meta.values()}
             for p in problems.generate_problems(sum(lv == level for lv, _ in meta.values()), seed=seed,
                                                 **LEVELS[level])}
    rows = []
    for pid, (level, timing) in meta.items():
        rec = torch.load(steps_dir / "records" / f"{pid}.pt", weights_only=False)
        grades = problems.grade_steps(probs[pid].expression, [s["line"] for s in rec["steps"]],
                                      complete=rec.get("complete", True))
        rows += [{"problem_id": pid, "level": level, **asdict(g), "pos": s["pos"], **timing}
                 for g, s in zip(grades, rec["steps"])] or [{"problem_id": pid, "level": level, "step_idx": None,
                                                             **timing}]
    path.rename(path.with_suffix(".jsonl.bak"))
    for r in rows:
        _append_jsonl(path, r)
    return summarize_balance(rows)


def summarize_balance(rows: list[dict]) -> dict:
    """Per level: problems, steps, labelled steps (up to the first error), incorrect count and rates.

    ``error_rate`` = incorrect / labelled (the dataset's class balance); ``local_error_rate`` = parsed
    steps whose value differs from the previous line's (slips anywhere, not only the first).
    """
    out = {}
    for level in sorted({r["level"] for r in rows}):
        lv = [r for r in rows if r["level"] == level]
        steps = [r for r in lv if r["step_idx"] is not None]
        parsed = [r for r in steps if r["value"] is not None]
        labelled = [r for r in steps if r["label"] is not None]
        pids = {r["problem_id"] for r in lv}
        last = {r["problem_id"]: r for r in steps}  # rows are in step order
        n_bad = sum(r["label"] for r in labelled)
        per_problem = {r["problem_id"]: r for r in lv if "seconds" in r}.values()
        out[level] = {
            "problems": len(pids),
            "problems_without_steps": len(pids - set(last)),
            "steps": len(steps),
            "unparseable_steps": len(steps) - len(parsed),
            "labelled_steps": len(labelled),
            "incorrect_steps": n_bad,
            "error_rate": n_bad / max(len(labelled), 1),
            "local_error_rate": float(np.mean([not r["local_ok"] for r in parsed])) if parsed else float("nan"),
            "final_answer_acc": float(np.mean([r["global_ok"] for r in last.values()])) if last else float("nan"),
            "mean_pos": float(np.mean([r["pos"] for r in steps])) if steps else float("nan"),
            "labelled_steps_per_250_incorrect": 250 * len(labelled) / max(n_bad, 1),
            "seconds_per_problem": _mean([r["seconds"] for r in per_problem]),
            "generated_tokens_per_problem": _mean([r["n_generated"] for r in per_problem]),
        }
    return out


# --------------------------------------------------------------------------------------------
# 2. Attribution timing and graph size
# --------------------------------------------------------------------------------------------

def graph_stats(graph, thresholds=THRESHOLDS) -> dict:
    """Unpruned size, and kept nodes (by type) / edges after ``prune_graph`` at each threshold.

    ``edges_node_pruned``: all edges among the kept nodes; ``edges``: edges after the edge prune too.
    ``*_mb`` assume sparse COO (int64 x2 + fp32 = 20 B/edge). ``replacement_score`` / ``completeness_score``:
    circuit-tracer's ``compute_graph_scores`` (share of influence through features rather than error nodes).
    ``sparse``: ``attribution.save_compact`` file (default range): stored nodes, all edges among them,
    stored edges, serialized MB; and node / edge Jaccard of ``attribution.prune`` (full-graph edge
    scoring) vs circuit-tracer's ``prune_graph`` at ``DEFAULT_THRESHOLD``.
    """
    from circuit_tracer.graph import compute_graph_scores, prune_graph

    adj = graph.adjacency_matrix.cpu()
    nz = adj != 0
    n_feat, n_tok, n_logit = len(graph.selected_features), graph.n_pos, len(graph.logit_targets)
    n_err = graph.cfg.n_layers * graph.n_pos
    out = {"n_pos": graph.n_pos, "n_active": len(graph.active_features), "n_feat": n_feat, "n_nodes": adj.shape[0],
           "nnz": int(nz.sum()), "dense_mb": adj.numel() * adj.element_size() / 1e6, "pruned": {}}
    out["replacement_score"], out["completeness_score"] = compute_graph_scores(graph)
    bounds = np.cumsum([0, n_feat, n_err, n_tok, n_logit])
    for nt, et in thresholds:
        node_mask, edge_mask = (m.cpu() for m in prune_graph(graph, nt, et)[:2])
        kept = node_mask.nonzero().squeeze(1)
        types = {name: int(node_mask[a:b].sum()) for name, a, b in
                 zip(["feature", "error", "token", "logit"], bounds[:-1], bounds[1:])}
        n_node_pruned = int(nz[kept][:, kept].sum())
        n_edges = int((edge_mask & nz).sum())
        out["pruned"][f"{nt}/{et}"] = {"nodes": int(node_mask.sum()), **types, "edges_node_pruned": n_node_pruned,
                                       "edges": n_edges, "node_pruned_mb": n_node_pruned * 20 / 1e6,
                                       "pruned_mb": n_edges * 20 / 1e6}
    sp = attribution.sparsify(graph)
    gi = sp["node_index"].long()
    ct, ours = prune_graph(graph, *DEFAULT_THRESHOLD), attribution.prune(graph, *DEFAULT_THRESHOLD)
    ct_edges = ct.edge_mask.cpu() & nz
    out["sparse"] = {"nodes": len(gi), "edges_among_stored": int(nz[gi][:, gi].sum()),
                     "edges_stored": sp["edge_index"].shape[1], "mb": attribution.nbytes(sp) / 1e6,
                     "node_jaccard_vs_ct": _jaccard(ct.node_mask.cpu(), ours.node_mask),
                     "edge_jaccard_vs_ct": _jaccard(ct_edges, ours.edge_mask)}
    return out


def _jaccard(a: torch.Tensor, b: torch.Tensor) -> float:
    return int((a & b).sum()) / max(int((a | b).sum()), 1)


def _set_jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def _kept_feature_keys(graph, threshold=DEFAULT_THRESHOLD) -> set:
    from circuit_tracer.graph import prune_graph

    mask = prune_graph(graph, *threshold).node_mask.cpu()[: len(graph.selected_features)]
    feats = graph.active_features[graph.selected_features].cpu()[mask]
    return {tuple(f) for f in feats.tolist()}


def sample_steps(rows: list[dict], n: int, seed: int = 0) -> list[dict]:
    """Up to ``n`` labelled steps (``label`` not None), half incorrect where possible, shuffled."""
    rng = random.Random(seed)
    rows = [r for r in rows if r.get("label") is not None]
    bad, good = [r for r in rows if r["label"] == 1], [r for r in rows if r["label"] == 0]
    rng.shuffle(bad), rng.shuffle(good)
    k = min(len(bad), n // 2)
    picked = bad[:k] + good[: n - k]
    rng.shuffle(picked)
    return picked


def graph_sizes(model, steps_dir: Path, out_dir: Path, n: int, max_feature_nodes=(8192, 4096, 2048),
                batch_size: int = 256, save_data: bool = True, seed: int = 0) -> dict:
    """Attribute ``n`` sampled steps at each ``max_feature_nodes``; record time, memory and sizes.

    ``max_feature_nodes[0]`` is the reference: smaller caps report the Jaccard overlap of their
    kept features (default pruning) with it. With ``save_data``, the reference graph, pruned at the
    default threshold, is converted to PyG ``Data`` and saved to ``data.pt`` for experiments 4-5
    (decoder-PCA columns left at zero).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path, data_path = out_dir / "sizes.jsonl", out_dir / "data.pt"
    done = {(r["problem_id"], r["step_idx"]) for r in _read_jsonl(rows_path)}
    data = torch.load(data_path, weights_only=False) if data_path.exists() else []
    data = [d for d in data if (d.problem_id, d.step_idx) in done]  # drop a graph saved just before an interruption
    token_classes = gemma.token_class_table(model.tokenizer) if save_data else None
    for step in sample_steps(_read_jsonl(steps_dir / "steps.jsonl"), n, seed):
        key = (step["problem_id"], step["step_idx"])
        if key in done:
            continue
        rec = torch.load(steps_dir / "records" / f"{key[0]}.pt", weights_only=False)
        tokens, pos = rec["tokens"], step["pos"]
        row, ref = {"problem_id": key[0], "step_idx": key[1], "level": step["level"], "label": step["label"],
                    "by_cap": {}}, None
        for cap in max_feature_nodes:
            _reset_peak()
            t = time.perf_counter()
            try:
                graph = attribution.build_graph(model, tokens, pos, max_feature_nodes=cap, batch_size=batch_size)
            except torch.OutOfMemoryError:
                _free()
                row["oom"] = cap
                break  # recorded, so a rerun skips it; excluded from the summary
            stats = {"seconds": time.perf_counter() - t, "peak_gb": _peak_gb(), **graph_stats(graph)}
            if ref is None:
                ref = _kept_feature_keys(graph)
                row["top1_is_generated"] = int(graph.logit_token_ids[0]) == int(tokens[pos])
                if save_data:
                    node_mask, edge_mask = attribution.prune(graph, *DEFAULT_THRESHOLD)
                    rs = rec["steps"][key[1]]
                    d = graph_to_data(graph, step["label"], rs["error_norms"], token_classes,
                                      node_mask=node_mask, edge_mask=edge_mask)
                    d.problem_id, d.step_idx, d.line, d.prev_line = key[0], key[1], rs["line"], rs["prev_line"]
                    data.append(d)
                    jsonl.save_atomic(data, data_path)
            else:
                kept = _kept_feature_keys(graph)
                stats["jaccard_vs_ref"] = _set_jaccard(kept, ref)
            row["by_cap"][str(cap)] = stats
            del graph
            _free()
        _append_jsonl(rows_path, row)
        print({k: row[k] for k in ("problem_id", "step_idx", "label")}, row.get("oom", ""),
              {c: round(s["seconds"], 1) for c, s in row["by_cap"].items()})
    return summarize_sizes(_read_jsonl(rows_path))


def summarize_sizes(rows: list[dict]) -> dict:
    """Per ``max_feature_nodes`` cap: time, memory, unpruned size, and pruned size per threshold.

    Steps with an out-of-memory error at any cap are counted (``n_oom``) and excluded.
    """
    n_oom = sum("oom" in r for r in rows)
    rows = [r for r in rows if "oom" not in r]
    if not rows:
        return {"n_graphs": 0, "n_oom": n_oom}
    out = {"n_graphs": len(rows), "n_oom": n_oom,
           "top1_is_generated": float(np.mean([r["top1_is_generated"] for r in rows]))}
    for cap in rows[0]["by_cap"]:
        s = [r["by_cap"][cap] for r in rows]
        out[cap] = {k: _quantiles([x[k] for x in s])
                    for k in ("seconds", "peak_gb", "n_pos", "n_active", "n_feat", "n_nodes", "nnz", "dense_mb",
                              "replacement_score", "completeness_score")}
        if "jaccard_vs_ref" in s[0]:
            out[cap]["jaccard_vs_ref"] = _quantiles([x["jaccard_vs_ref"] for x in s])
        out[cap]["sparse"] = {k: _quantiles([x["sparse"][k] for x in s]) for k in s[0]["sparse"]}
        out[cap]["pruned"] = {th: {k: _quantiles([x["pruned"][th][k] for x in s]) for k in s[0]["pruned"][th]}
                              for th in s[0]["pruned"]}
    return out


# --------------------------------------------------------------------------------------------
# 2b. Attribution batch size and precision (on steps from ``class_balance``)
# --------------------------------------------------------------------------------------------

def _load_steps(steps_dir: Path, n: int, seed: int = 0) -> list[tuple[dict, dict]]:
    """``sample_steps`` from a ``class_balance`` directory, each with its problem record."""
    return [(st, torch.load(steps_dir / "records" / f"{st['problem_id']}.pt", weights_only=False))
            for st in sample_steps(_read_jsonl(steps_dir / "steps.jsonl"), n, seed)]


def batch_sweep(model, steps_dir: Path, n: int = 5, batch_sizes=(64, 256, 512, 1024),
                max_feature_nodes: int = 4096) -> dict:
    """Seconds and peak memory per graph for each attribution ``batch_size`` (one warm-up graph first)."""
    steps = _load_steps(steps_dir, n)
    st, rec = steps[0]
    attribution.build_graph(model, rec["tokens"], st["pos"], max_feature_nodes=max_feature_nodes)  # warm-up
    _free()
    out = {}
    for bs in batch_sizes:
        secs, peaks, oom = [], [], 0
        for st, rec in steps:
            try:
                _reset_peak()
                t = time.perf_counter()
                attribution.build_graph(model, rec["tokens"], st["pos"], max_feature_nodes=max_feature_nodes,
                                        batch_size=bs)
                secs.append(time.perf_counter() - t)
                peaks.append(_peak_gb())
            except torch.OutOfMemoryError:
                oom += 1
            _free()
        out[str(bs)] = {"seconds": _mean(secs), "peak_gb": max(peaks, default=float("nan")), "oom": oom}
        print(bs, out[str(bs)])
    return out


def _pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(np.corrcoef(a.flatten().numpy(), b.flatten().numpy())[0, 1])


def precision_check(steps_dir: Path, n: int = 10, dtypes=("float32", "bfloat16"), batch_size: int = 64,
                    max_feature_nodes: int = 4096, max_new_tokens: int = 192, isolate: bool = True) -> dict:
    """Does lower precision change the data? Each dtype loads the model once (in its own process if ``isolate``)
    and, per sampled step, records greedy generation, error norms, top-1 logit, kept features (default
    pruning) and attribution time. An attribution OOM is counted and that step's graph comparisons skipped.

    Compared with ``dtypes[0]``: same generation, error-norm Pearson r, same top-1 logit, kept-feature Jaccard.
    ``generations``: each step's problem and the text each dtype generated for it.
    """
    steps = _load_steps(steps_dir, n)
    run = (lambda *a: _isolated(_precision_one, *a)) if isolate else _precision_one
    res = {d: run(d, steps, batch_size, max_feature_nodes, max_new_tokens) for d in dtypes}
    ref = res[dtypes[0]]
    out = {"generations": [{"problem_id": st["problem_id"], **{d: res[d][i]["text"] for d in dtypes}}
                           for i, (st, _) in enumerate(steps)]}
    for dtype, rows in res.items():
        ok = [r for r in rows if "top1" in r]
        out[dtype] = {"seconds": _mean([r["seconds"] for r in ok]), "oom": len(rows) - len(ok),
                      "peak_gb": max((r["peak_gb"] for r in ok), default=float("nan"))}
        if dtype != dtypes[0]:
            both = [(a, b) for a, b in zip(ref, rows) if "top1" in a and "top1" in b]
            out[dtype] |= {
                "same_generation": _mean([torch.equal(a["gen"], b["gen"]) for a, b in zip(ref, rows)]),
                "error_norm_r": _quantiles([_pearson(a["norms"], b["norms"]) for a, b in zip(ref, rows)]),
                "n_graph_pairs": len(both),
                "same_top1": _mean([a["top1"] == b["top1"] for a, b in both]),
                "feature_jaccard": _quantiles([_set_jaccard(a["kept"], b["kept"]) for a, b in both] or [float("nan")])}
    return out


def _precision_one(dtype: str, steps, batch_size: int, max_feature_nodes: int, max_new_tokens: int) -> list[dict]:
    model = gemma.load_model("cuda" if _cuda() else None, DTYPES[dtype])
    rows = []
    for st, rec in steps:
        gen, _ = gemma.generate(model, rec["prompt"], max_new_tokens)
        row = {"gen": gen, "text": model.tokenizer.decode(gen[len(model.ensure_tokenized(rec["prompt"])):]),
               "norms": gemma.error_norms(model, rec["tokens"][: st["pos"]])}
        try:
            _reset_peak()
            t = time.perf_counter()
            graph = attribution.build_graph(model, rec["tokens"], st["pos"], max_feature_nodes=max_feature_nodes,
                                            batch_size=batch_size)
            row |= {"seconds": time.perf_counter() - t, "peak_gb": _peak_gb(),
                    "top1": int(graph.logit_token_ids[0]), "kept": _kept_feature_keys(graph)}
            del graph
        except torch.OutOfMemoryError:
            pass
        _free()
        rows.append(row)
    return rows


# --------------------------------------------------------------------------------------------
# 2c. Storing graphs (compact) and checking determinism; model-confidence baseline
# --------------------------------------------------------------------------------------------

def store_graphs(model, steps_dir: Path, out_dir: Path, keys_from: Path | None = None, n: int = 40,
                 max_feature_nodes: int = 4096, batch_size: int = 64, n_repeat: int = 3) -> dict:
    """Attribute steps and save each graph compactly (``attribution.save_compact``) to ``out_dir/graphs``.

    Steps: those in ``keys_from`` (a jsonl with ``problem_id``/``step_idx``, e.g. ``sizes.jsonl``), else
    ``sample_steps(n)``. Determinism: the first ``n_repeat`` graphs are built twice and their adjacency
    matrices compared; if ``keys_from`` has ``by_cap`` stats, node count and replacement score are compared too.
    Resumable (``store.jsonl``).
    """
    from circuit_tracer.graph import compute_graph_scores

    rows_path, graph_dir = out_dir / "store.jsonl", out_dir / "graphs"
    graph_dir.mkdir(parents=True, exist_ok=True)
    all_steps = {(r["problem_id"], r["step_idx"]): r for r in _read_jsonl(steps_dir / "steps.jsonl")}
    if keys_from:
        prior = {(r["problem_id"], r["step_idx"]): r for r in _read_jsonl(keys_from)}
        steps = [all_steps[k] for k in prior]
    else:
        prior, steps = {}, sample_steps(list(all_steps.values()), n)
    done = {(r["problem_id"], r["step_idx"]) for r in _read_jsonl(rows_path)}
    for i, step in enumerate(steps):
        key = (step["problem_id"], step["step_idx"])
        if key in done:
            continue
        tokens = torch.load(steps_dir / "records" / f"{key[0]}.pt", weights_only=False)["tokens"]
        build = lambda: attribution.build_graph(model, tokens, step["pos"], max_feature_nodes=max_feature_nodes,  # noqa: E731
                                                batch_size=batch_size)
        t = time.perf_counter()
        graph = build()
        row = {"problem_id": key[0], "step_idx": key[1], "level": step["level"], "label": step["label"],
               "seconds": time.perf_counter() - t, "n_nodes": graph.adjacency_matrix.shape[0],
               "replacement_score": compute_graph_scores(graph)[0],
               "top1_prob": float(graph.logit_probabilities[0])}
        path = graph_dir / f"{key[0]}__{key[1]}.pt"
        attribution.save_compact(graph, path)
        row["compact_mb"] = path.stat().st_size / 1e6
        if key in prior and str(max_feature_nodes) in prior[key].get("by_cap", {}):
            ref = prior[key]["by_cap"][str(max_feature_nodes)]
            row["same_as_prior"] = {"n_nodes": row["n_nodes"] == ref["n_nodes"],
                                    "replacement_score_diff": abs(row["replacement_score"] - ref["replacement_score"])}
        if i < n_repeat:
            a = graph.adjacency_matrix.cpu()
            del graph
            _free()
            b = build().adjacency_matrix.cpu()
            row["repeat"] = {"same_shape": a.shape == b.shape}
            if a.shape == b.shape:
                row["repeat"] |= {"identical": bool(torch.equal(a, b)),
                                  "max_abs_diff": float((a - b).abs().max()),
                                  "rel_diff": float((a - b).norm() / a.norm())}
        _free()
        _append_jsonl(rows_path, row)
        print(row, flush=True)
    rows = _read_jsonl(rows_path)
    prior_rows = [r["same_as_prior"] for r in rows if "same_as_prior" in r]
    return {"n_graphs": len(rows), "seconds": _quantiles([r["seconds"] for r in rows]),
            "compact_mb": _quantiles([r["compact_mb"] for r in rows]),
            "total_gb": sum(r["compact_mb"] for r in rows) / 1e3,
            "repeat": [r["repeat"] for r in rows if "repeat" in r],
            "vs_prior": {"n": len(prior_rows), "same_n_nodes": _mean([p["n_nodes"] for p in prior_rows]),
                         "max_replacement_score_diff": max((p["replacement_score_diff"] for p in prior_rows),
                                                           default=float("nan"))}}


@torch.no_grad()
def step_confidence(model, steps_dir: Path) -> tuple[dict, list[dict]]:
    """Model confidence at every labelled step, and how well it predicts errors (AUROC, no training).

    Per step: probability of the generated final token (the graph's logit target), its entropy and top-1/top-2
    margin, and the minimum probability over the step line's generated tokens. Returns (summary, rows).
    """
    from sklearn.metrics import roc_auc_score

    rows, by_problem = [], {}
    for r in _read_jsonl(steps_dir / "steps.jsonl"):
        if r.get("label") is not None:
            by_problem.setdefault(r["problem_id"], []).append(r)
    for pid, steps in by_problem.items():
        tokens = torch.load(steps_dir / "records" / f"{pid}.pt", weights_only=False)["tokens"]
        logp = model(tokens[None].to(model.cfg.device))[0].float().log_softmax(-1).cpu()  # (n_pos, vocab)
        for st in steps:
            p = st["pos"]
            lp = logp[p - 1]
            start = p
            while start > 1 and "\n" not in model.tokenizer.decode(tokens[start - 1]):
                start -= 1
            line_p = logp[torch.arange(start - 1, p), tokens[start:p + 1]].exp()
            top2 = lp.topk(2).values.exp()
            rows.append({"problem_id": pid, "step_idx": st["step_idx"], "level": st["level"], "label": st["label"],
                         "p_final": float(lp[tokens[p]].exp()), "entropy": float(-(lp.exp() * lp).sum()),
                         "margin": float(top2[0] - top2[1]), "p_min_line": float(line_p.min())})
    y = np.array([r["label"] for r in rows])
    out = {"n": len(rows), "incorrect": int(y.sum())}
    for k, sign in (("p_final", -1), ("entropy", 1), ("margin", -1), ("p_min_line", -1)):
        v = sign * np.array([r[k] for r in rows])
        no_easy = np.array([r["level"] != "easy" for r in rows])
        out[k] = {"auroc": float(roc_auc_score(y, v)), "auroc_no_easy": float(roc_auc_score(y[no_easy], v[no_easy])),
                  "mean_correct": float(sign * v[y == 0].mean()), "mean_incorrect": float(sign * v[y == 1].mean())}
    return out, rows


# --------------------------------------------------------------------------------------------
# 3b. Residual-stream probe (CPU; on the residuals saved by ``class_balance``)
# --------------------------------------------------------------------------------------------

def load_resid(steps_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Labelled steps' residuals (n, n_layers + 1, d) as float32, labels and problem IDs."""
    xs, y, groups, cache = [], [], [], {}
    for r in _read_jsonl(steps_dir / "steps.jsonl"):
        path = steps_dir / "resid" / f"{r['problem_id']}.pt"
        if r.get("label") is None or not path.exists():
            continue
        if r["problem_id"] not in cache:
            cache[r["problem_id"]] = torch.load(path).float().numpy()
        xs.append(cache[r["problem_id"]][r["step_idx"]])
        y.append(r["label"]), groups.append(r["problem_id"])
    return np.stack(xs), np.asarray(y), np.asarray(groups)


def probe_baseline(steps_dir: Path, layers=None, n_folds: int = 5, seeds=range(3), C: float = 0.01) -> dict:
    """Per layer: problem-grouped CV of a standardised L2 logistic regression on the residual stream.

    An early check that errors are detectable at all; if this matches the GNN, the graph adds nothing.
    Few incorrect steps make it noisy: read it with ``n_incorrect``.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from .train import grouped_cv, summarize

    X, y, groups = load_resid(steps_dir)
    out = {"n_steps": len(y), "n_incorrect": int(y.sum())}
    if y.sum() < n_folds or (1 - y).sum() < n_folds:
        return out | {"skipped": f"fewer than {n_folds} steps in a class"}
    for layer in (range(X.shape[1]) if layers is None else layers):
        Xl = X[:, layer]

        def fit_predict(tr, te, seed, Xl=Xl):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=2000))
            return clf.fit(Xl[tr], y[tr]).predict_proba(Xl[te])[:, 1]

        rows, _ = grouped_cv(y, groups, fit_predict, n_folds, seeds)
        m = summarize(rows)
        out[f"layer_{layer}"] = {k: m[k] for k in ("auroc", "aupr")}
        print(layer, out[f"layer_{layer}"])
    return out


# --------------------------------------------------------------------------------------------
# 4-5. GNN timing and CV dry run (on the graphs saved by ``graph_sizes``)
# --------------------------------------------------------------------------------------------

def _model_kwargs(conv: str, n_pca: int) -> dict:
    return dict(type_dims=type_dims(n_pca), conv=conv, n_model_layers=26, max_pos=64)


def gnn_epoch_timing(data_list, convs=("graphconv", "deepsets"), n_target: int = 1000,
                     device: str = "cuda" if torch.cuda.is_available() else "cpu",
                     batch_size: int = 32, epochs_assumed: int = 50, n_pca: int = 8) -> dict:
    """Seconds per training epoch on ``data_list`` tiled to ``n_target`` graphs, per conv.

    ``cv_hours_est``: 5 folds x 5 seeds x ``epochs_assumed`` epochs on 80% of the data.
    """
    from torch_geometric.loader import DataLoader

    from .models import GraphClassifier

    tiled = (data_list * math.ceil(n_target / len(data_list)))[:n_target]
    loader = DataLoader(tiled, batch_size, shuffle=True)
    out = {"n_graphs": n_target, "device": device,
           "nodes": _quantiles([d.num_nodes for d in data_list]),
           "edges": _quantiles([d.edge_index.shape[1] for d in data_list])}
    for conv in convs:
        model = GraphClassifier(**_model_kwargs(conv, n_pca)).to(device)
        opt = torch.optim.AdamW(model.parameters())
        times = []
        for epoch in range(2):  # epoch 0 is warm-up (CUDA init, kernel caching)
            if device == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            for b in loader:
                b = b.to(device)
                opt.zero_grad()
                torch.nn.functional.binary_cross_entropy_with_logits(model(b), b.y).backward()
                opt.step()
            if device == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
        out[conv] = {"epoch_seconds": times[1], "cv_hours_est": times[1] * 0.8 * epochs_assumed * 25 / 3600}
        print(conv, out[conv])
    return out


def cv_dry_run(data_list, conv: str = "graphconv", n_folds: int = 5, seeds=range(5),
               device: str = "cuda" if torch.cuda.is_available() else "cpu", n_pca: int = 8,
               checkpoint: Path | None = None) -> dict:
    """One full grouped CV run: wall time, epochs to early stopping, and (meaningless at this size) metrics.

    With ``checkpoint``, finished folds are saved there and skipped on a rerun (``wall_seconds`` and
    ``epochs_run`` then cover only this run's folds).
    """
    from .train import TrainConfig, grouped_cv, gnn_fit_predict, summarize

    fp = gnn_fit_predict(data_list, _model_kwargs(conv, n_pca), TrainConfig(device=device))
    y, groups = [d.y.item() for d in data_list], [d.problem_id for d in data_list]
    t = time.perf_counter()
    rows, _ = grouped_cv(y, groups, fp, n_folds, seeds, checkpoint)
    return {"conv": conv, "n_graphs": len(data_list), "n_incorrect": int(sum(y)), "device": device,
            "wall_seconds": time.perf_counter() - t, "epochs_run": _quantiles(fp.epochs),
            "metrics": summarize(rows)}


# --------------------------------------------------------------------------------------------
# 6. Dataset: graphs at both anchors for problems selected from a ``class_balance`` run
# --------------------------------------------------------------------------------------------

def line_probs(model, steps_dir: Path, out_path: Path) -> list[dict]:
    """Per labelled step of a ``class_balance`` run: the probability of each token on its line, and both anchors.

    One forward pass per problem (``gemma.token_probs``). Rows: ``problem_id, step_idx, level, label, line,
    line_start, pos, pos_min, tokens`` (decoded) and ``probs``. Resumable. Input for the anchor pilot (P1).
    """
    done = {r["problem_id"] for r in _read_jsonl(out_path)}
    by_problem = {}
    for r in _read_jsonl(steps_dir / "steps.jsonl"):
        if r.get("label") is not None:
            by_problem.setdefault(r["problem_id"], []).append(r)
    for pid, steps in by_problem.items():
        if pid in done:
            continue
        rec = torch.load(steps_dir / "records" / f"{pid}.pt", weights_only=False)
        gemma.add_anchors(rec, model.tokenizer, gemma.token_probs(model, rec["tokens"]))
        rows = []
        for st in steps:
            s = rec["steps"][st["step_idx"]]
            rows.append({"problem_id": pid, "step_idx": st["step_idx"], "level": st["level"], "label": st["label"],
                         "line": s["line"], "line_start": s["line_start"], "pos": s["pos"], "pos_min": s["pos_min"],
                         "tokens": [model.tokenizer.decode(t) for t in rec["tokens"][s["line_start"]: s["pos"] + 1]],
                         "probs": s["line_probs"]})
        _append_jsonl(out_path, *rows)
    return _read_jsonl(out_path)


def select_problems(rows: list[dict], n_per_level: int | None = 6, n_wrong: int = 3, seed: int = 0,
                    levels=None) -> dict[str, list[str]]:
    """Per level (all, or those in ``levels``): ``n_wrong`` problems with an incorrect labelled step, and the rest
    of ``n_per_level`` with only correct ones, sampled with ``seed`` (each level on its own random stream). A level
    short of wrong problems is topped up with correct ones. ``n_per_level=None`` keeps every problem with a
    labelled step. ``rows``: ``class_balance`` steps."""
    labels, level = {}, {}
    for r in rows:
        if r.get("label") is not None:
            labels.setdefault(r["problem_id"], []).append(r["label"])
            level[r["problem_id"]] = r["level"]
    out = {}
    for lv in [lv for lv in LEVELS if lv in level.values() and (levels is None or lv in levels)]:
        rng = random.Random(f"{seed}-{lv}")
        pids = sorted(p for p in labels if level[p] == lv)
        if n_per_level is None:
            out[lv] = pids
            continue
        wrong, right = [p for p in pids if any(labels[p])], [p for p in pids if not any(labels[p])]
        picked = rng.sample(wrong, min(n_wrong, len(wrong)))
        out[lv] = sorted(picked + rng.sample(right, min(n_per_level - len(picked), len(right))))
    return out


def build_graph_dataset(model, steps_dir: Path, out_dir: Path, n_per_level: int | None = 6, n_wrong: int = 3,
                        seed: int = 0, anchors=attribution.ANCHORS, max_feature_nodes: int = 4096,
                        batch_size: int = 64, confidence: Path | None = None, levels=None) -> dict:
    """Graphs at the given anchors for problems selected from a ``class_balance`` run, reusing its generations.

    1. ``line_probs`` for every problem of the run (``line_probs.jsonl``, for the anchor pilot).
    2. ``select_problems`` (``selection.json``; ``n_per_level=None``: every problem of ``levels``).
    3. Per selected problem: its record with both anchors (``gemma.add_anchors``) in ``records/``, and the
       residual stream at both anchors' last input positions in ``resid/`` (``{"keys": [(step_idx, anchor,
       pos)], "resid"}``, for the probe baseline; both anchors whatever ``anchors`` is, as they are cheap).
    4. ``attribution.build_dataset`` (compact; ``manifest.jsonl``, ``graphs/``).

    One model load; resumable at every stage. ``confidence`` (the calibration ``confidence.jsonl``) adds a
    check of the recomputed probabilities to the summary (``summarize_dataset``).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    lp = line_probs(model, steps_dir, out_dir / "line_probs.jsonl")
    calib = _read_jsonl(steps_dir / "steps.jsonl")
    selection = select_problems(calib, n_per_level, n_wrong, seed, levels)
    (out_dir / "selection.json").write_text(json.dumps(selection, indent=2))
    gens = {g["problem_id"]: g for g in _read_jsonl(steps_dir / "generations.jsonl")}
    rec_dir, resid_dir = out_dir / "records", out_dir / "resid"
    rec_dir.mkdir(exist_ok=True)
    resid_dir.mkdir(exist_ok=True)
    paths, by_id = [], {}
    for pid in (p for pids in selection.values() for p in pids):
        path = rec_dir / f"{pid}.pt"
        if not path.exists():
            rec = torch.load(steps_dir / "records" / f"{pid}.pt", weights_only=False)
            gemma.add_anchors(rec, model.tokenizer, gemma.token_probs(model, rec["tokens"]))
            keys = [(i, a, p) for i, s in enumerate(rec["steps"])
                    for a, p in attribution.anchor_positions(s, attribution.ANCHORS).items()]
            resid = gemma.residual_stream(model, rec["tokens"], [p - 1 for *_, p in keys])
            torch.save({"keys": keys, "resid": resid}, resid_dir / f"{pid}.pt")
            jsonl.save_atomic(rec, path)  # written last: marks the problem done
        paths.append(path)
        g = gens[pid]
        by_id[pid] = problems.Problem(pid, g["expression"], g["answer"], LEVELS[g["level"]]["n_ops"],
                                      problems.make_prompt(g["expression"]))
    manifest = attribution.build_dataset(model, paths, by_id, out_dir, anchors=anchors,
                                         max_feature_nodes=max_feature_nodes, batch_size=batch_size)
    return summarize_dataset(out_dir, _read_jsonl(manifest), calib, lp,
                             _read_jsonl(confidence) if confidence else None)


def _token_class(tok: str) -> str:
    t = tok.strip()
    return "=" if t == "=" else "digit" if t.isdigit() else "other"


def summarize_dataset(out_dir: Path, rows: list[dict], calib_rows: list[dict], lp_rows: list[dict],
                      conf_rows: list[dict] | None = None) -> dict:
    """Counts and pipeline checks for a ``build_graph_dataset`` run.

    ``rows``: manifest; ``calib_rows``: the calibration ``steps.jsonl``; ``lp_rows``: ``line_probs.jsonl``.
    Checks: labels equal the calibration run's; recomputed final and minimum line probabilities vs
    ``conf_rows`` (the calibration ``confidence.jsonl``); every graph has the same logit count and its rank-1
    logit is the written token; graph scores, time and size per anchor. ``min_anchor``: over all calibration
    steps, where the least-confident token falls (same token as the final anchor; "=", digit or other).
    """
    calib = {(r["problem_id"], r["step_idx"]): r["label"] for r in calib_rows}
    graphs = list({r["graph_path"]: r for r in rows}.values())
    per_step = {}
    for r in rows:
        per_step.setdefault((r["problem_id"], r["step_idx"]), set()).add(r["graph_path"])
    out = {"rows": len(rows), "graphs": len(graphs),
           "rows_by_anchor_kind_label": dict(sorted(Counter(
               f"{r['anchor']}/{r['kind']}/{r['label']}" for r in rows).items())),
           "steps_with_one_shared_graph": sum(len(v) == 1 for v in per_step.values()),
           "label_mismatch_vs_calibration": sum(calib.get((r["problem_id"], r["step_idx"])) != r["label"] for r in rows),
           "anchor_ok": _mean([r["anchor_ok"] for r in rows]),
           "n_logits": sorted({r["n_logits"] for r in rows}),
           "seconds": _quantiles([g["seconds"] for g in graphs]),
           "save_seconds": _quantiles([g["save_seconds"] for g in graphs]),
           "compact_mb": _quantiles([(out_dir / g["graph_path"]).stat().st_size / 1e6 for g in graphs])}
    for anchor in sorted({r["anchor"] for r in rows}):
        a = [r for r in rows if r["anchor"] == anchor]
        out[anchor] = {k: _quantiles([r[k] for r in a])
                       for k in ("replacement_score", "completeness_score", "top1_prob", "n_active")}
    if conf_rows is not None:
        conf = {(r["problem_id"], r["step_idx"]): r for r in conf_rows}
        both = [(r, conf[k]) for r in lp_rows if (k := (r["problem_id"], r["step_idx"])) in conf]
        out["vs_confidence_run"] = {
            "n": len(both),
            "max_abs_diff_p_final": max((abs(r["probs"][-1] - c["p_final"]) for r, c in both), default=float("nan")),
            "max_abs_diff_p_min_line": max((abs(min(r["probs"]) - c["p_min_line"]) for r, c in both),
                                           default=float("nan"))}
    out["min_anchor"] = {}
    for label in (0, 1):
        lr = [r for r in lp_rows if r["label"] == label]
        out["min_anchor"][f"label_{label}"] = {
            "n": len(lr), "same_as_final": _mean([r["pos_min"] == r["pos"] for r in lr]),
            "token": dict(Counter(_token_class(r["tokens"][r["pos_min"] - r["line_start"]]) for r in lr))}
    return out


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment",
                    choices=["memory", "balance", "regrade", "batch", "precision", "sizes", "store", "confidence", "gnn",
                             "cv", "probe", "dataset"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=100, help="balance: problems per level; sizes: steps to attribute")
    ap.add_argument("--levels", nargs="+", default=list(LEVELS), help="balance: levels to generate; dataset: to use")
    ap.add_argument("--steps", type=Path, help="batch/precision/sizes/probe/dataset: the balance output directory")
    ap.add_argument("--data", type=Path, help="gnn/cv: data.pt written by sizes")
    ap.add_argument("--keys", type=Path, help="store: jsonl of steps to attribute (e.g. sizes.jsonl)")
    ap.add_argument("--dtype", default="bfloat16", choices=list(DTYPES), help="float32 does not fit an L4")
    ap.add_argument("--model", default="base", choices=list(gemma.MODELS), help="balance/batch/sizes: base or instruct")
    ap.add_argument("--caps", type=int, nargs="+", default=[4096],
                    help="sizes: max_feature_nodes to compare; store/dataset: the first is used")
    ap.add_argument("--per-level", type=int, default=6, help="dataset: problems per level")
    ap.add_argument("--wrong", type=int, default=3, help="dataset: of those, problems with an incorrect step")
    ap.add_argument("--all-problems", action="store_true",
                    help="dataset: every problem with a labelled step (ignores --per-level / --wrong)")
    ap.add_argument("--anchors", nargs="+", default=list(attribution.ANCHORS), help="dataset: graph anchors")
    ap.add_argument("--confidence", type=Path, help="dataset: calibration confidence.jsonl (checks probabilities)")
    ap.add_argument("--batch-size", type=int, default=64, help="attribution batch size (256 OOMs on an L4 in bf16)")
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[64, 256, 512, 1024], help="batch: sizes to time")
    ap.add_argument("--conv", default="graphconv")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)

    if a.experiment == "memory":
        result = memory_fit(batch_size=a.batch_size)
    elif a.experiment == "precision":
        result = precision_check(a.steps, a.n, batch_size=a.batch_size)
    elif a.experiment == "regrade":
        result = regrade(a.steps)
    elif a.experiment == "probe":
        result = probe_baseline(a.steps)
    elif a.experiment in ("balance", "batch", "sizes", "store", "confidence", "dataset"):
        model = gemma.load_model("cuda" if _cuda() else None, DTYPES[a.dtype], gemma.MODELS[a.model])
        if a.experiment == "dataset":
            result = build_graph_dataset(model, a.steps, a.out, None if a.all_problems else a.per_level, a.wrong,
                                         anchors=a.anchors, max_feature_nodes=a.caps[0], batch_size=a.batch_size,
                                         confidence=a.confidence, levels=a.levels)
        elif a.experiment == "balance":
            result = class_balance(model, a.out, a.n, a.levels)
        elif a.experiment == "batch":
            result = batch_sweep(model, a.steps, a.n, a.batch_sizes)
        elif a.experiment == "sizes":
            result = graph_sizes(model, a.steps, a.out, a.n, a.caps, a.batch_size)
        elif a.experiment == "store":
            result = store_graphs(model, a.steps, a.out, a.keys, a.n, a.caps[0], a.batch_size)
        else:
            result, rows = step_confidence(model, a.steps)
            (a.out / "confidence.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    else:
        data = torch.load(a.data, weights_only=False)
        result = gnn_epoch_timing(data) if a.experiment == "gnn" else cv_dry_run(
            data, a.conv, checkpoint=a.out / "cv_folds.jsonl")
    _write_json(a.out / "summary.json", result)


if __name__ == "__main__":
    main()
