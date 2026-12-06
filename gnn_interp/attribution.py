"""Build and prune attribution graphs for graded steps, and write the dataset manifest.

Convention (INTERFACE.md): for a step whose final token sits at position ``p``, the graph is built on
``tokens[:p]`` and, under greedy decoding, its rank-1 logit target is ``tokens[p]`` (the anchor).

Pruning (``prune`` / ``reprune``) follows circuit-tracer's ``prune_graph`` (node influence -> node mask ->
edge scores -> edge mask -> remove features/errors left without in/out edges), except that edges are
scored on the **full** graph: ``score[t, s] = |A[t, s]| / sum_s' |A[t, s']| * (influence[t] + logit_weight[t])``
instead of renormalising and recomputing influence on the node-pruned graph. Node masks are identical to
circuit-tracer's; edge thresholds are fractions of the edge score among the kept nodes. Scores then do not
depend on the node threshold, which is what lets ``sparsify`` store a small file that re-prunes exactly.

Storage (``storage=``):
    "compact" -- (default) ``save_compact``: the sparse ``sparsify`` dict (~28 MB at cap 4096, measured);
                 ``reprune`` gives exact masks for any node threshold in [min_node_threshold, node_threshold]
                 and any edge threshold <= edge_threshold.
    "full"    -- circuit-tracer ``Graph.to_pt`` (dense N x N float32; ~200 MB per graph) plus ``prune``
                 masks at ``node_threshold``/``edge_threshold`` in ``masks/``.
"""
from __future__ import annotations

import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import torch

from . import jsonl
from .problems import Problem, StepGrade, grade_steps, is_restatement

ATTRIBUTION_KW = dict(
    max_n_logits=5,          # always exactly 5 logit nodes: a variable count leaks the model's confidence
    desired_logit_prob=2.0,  # unreachable, so the cumulative-probability cutoff never fires. 1.0 is reached when a
                             # bf16 top-1 probability rounds to 1.0, which left confident steps with one logit node.
    max_feature_nodes=4096,  # as CRV; the main cost lever
    batch_size=64,
    offload=None,
    verbose=False,
)
# Re-prunable range stored by "compact": node thresholds in [min_node_threshold, node_threshold], edge <= edge_threshold.
SPARSE_RANGE = dict(node_threshold=0.95, edge_threshold=0.99, min_node_threshold=0.5)
# Graph anchors per step: "final" = the line's last digit token (``pos``); "min" = its least-confident token
# (``pos_min``, from ``gemma.add_anchors``).
ANCHORS = ("final", "min")


class Masks(NamedTuple):
    node_mask: torch.Tensor  # (n,) bool
    edge_mask: torch.Tensor  # (n, n) bool, [target, source] like the adjacency matrix


def build_graph(model, tokens: torch.Tensor, pos: int, **kw):
    """Attribution graph for the step ending at ``pos`` (input ``tokens[:pos]``, which starts with BOS).

    Raises ``RuntimeError`` unless the graph has exactly ``max_n_logits`` logit nodes.
    """
    from circuit_tracer import attribute

    kw = {**ATTRIBUTION_KW, **kw}
    graph = attribute(tokens[:pos], model, **kw)
    if len(graph.logit_targets) != kw["max_n_logits"]:
        raise RuntimeError(f"expected {kw['max_n_logits']} logit nodes, got {len(graph.logit_targets)}")
    return graph


# --------------------------------------------------------------------------------------------
# Sparse storage and exact re-pruning
# --------------------------------------------------------------------------------------------

def sparsify(graph, node_threshold: float = SPARSE_RANGE["node_threshold"],
             edge_threshold: float = SPARSE_RANGE["edge_threshold"],
             min_node_threshold: float = SPARSE_RANGE["min_node_threshold"]) -> dict:
    """Sparse graph from which ``reprune`` exactly reproduces ``prune`` within the given range.

    Stored nodes: those passing the node prune at ``node_threshold`` (before the no-edge cleanup), plus
    all tokens and logits, in circuit-tracer's global order ``[features | errors | tokens | logits]``
    (``node_index``). Stored edges (``edge_index`` = [source, target] in stored-node indices, raw
    ``edge_weight``): every edge whose score is high enough to be kept at some node threshold in
    the range with edge threshold ``edge_threshold``. Per node: full-graph ``influence``, ``row_abs_sum``
    (sum of |incoming weights| over the full graph) and ``target_weight`` (influence + logit weight).
    ``edge_mass[k]``: total score of all edges (stored or not) among the tokens, logits and the ``k``
    most influential other nodes, i.e. the denominator of the edge threshold.
    """
    from circuit_tracer.graph import compute_node_influence, find_threshold

    if not 0 < min_node_threshold <= node_threshold < 1 or not 0 < edge_threshold < 1:
        raise ValueError("need 0 < min_node_threshold <= node_threshold < 1 and 0 < edge_threshold < 1")
    A = graph.adjacency_matrix.cpu()
    n, n_logit, n_tok = A.shape[0], len(graph.logit_targets), len(graph.input_tokens)
    logit_w = torch.zeros(n, dtype=A.dtype)
    logit_w[-n_logit:] = graph.logit_probabilities.cpu().to(A.dtype)
    influence = compute_node_influence(A, logit_w)  # exactly as prune_graph's node step
    fixed = torch.arange(n) >= n - n_logit - n_tok
    cut = find_threshold(influence, node_threshold)
    keep = ((influence >= cut) | fixed).nonzero().squeeze(1)

    row_abs_sum = A.abs().double().sum(1)[keep]
    target_weight = influence[keep].double() + logit_w[keep].double()
    sub = A[keep][:, keep]
    dst, src = sub.nonzero(as_tuple=True)
    weight = sub[dst, src]
    score = _edge_score(weight, row_abs_sum, target_weight, dst)

    # Prefix rank: 0 for tokens/logits, else 1 + position in descending influence order.
    rank = torch.zeros(len(keep), dtype=torch.long)
    other = (~fixed[keep]).nonzero().squeeze(1)
    rank[other[influence[keep][other].argsort(descending=True, stable=True)]] = torch.arange(1, len(other) + 1)
    edge_mass = torch.zeros(len(other) + 1, dtype=torch.float64)
    edge_mass.scatter_add_(0, torch.maximum(rank[src], rank[dst]), score).cumsum_(0)

    # Keep the strongest edges, dropping at most (1 - edge_threshold) of the smallest edge mass in range.
    # For any node set in range and e <= edge_threshold, the dropped edges then all fall below the cutoff.
    k_min = int((influence[keep][other] >= find_threshold(influence, min_node_threshold)).sum())
    budget = (1 - edge_threshold) * edge_mass[k_min]
    asc = score.sort().values
    n_drop = int(torch.searchsorted(asc.cumsum(0), budget, right=True))
    stored = score >= asc[n_drop] if n_drop < len(asc) else torch.zeros_like(score, dtype=torch.bool)

    n_feat = len(graph.selected_features)
    feat = keep[keep < n_feat]
    idx_dtype = torch.int16 if len(keep) < 2 ** 15 else torch.int32
    return {
        "node_index": keep.to(torch.int32),
        "influence": influence[keep],
        "influence_total": influence.sort(descending=True).values.sum(),  # as find_threshold sums
        "influence_cut": cut,  # nodes with influence >= this are the full top of the influence order
        "row_abs_sum": row_abs_sum,
        "target_weight": target_weight,
        "edge_mass": edge_mass,
        "edge_index": torch.stack([src[stored], dst[stored]]).to(idx_dtype),
        "edge_weight": weight[stored],
        "range": {"node_threshold": node_threshold, "edge_threshold": edge_threshold,
                  "min_node_threshold": min_node_threshold},
        "n_nodes": n,
        "n_features": n_feat,
        "n_layers": graph.cfg.n_layers,
        "feature_ids": graph.active_features[graph.selected_features[feat]].cpu(),  # (layer, pos, feature)
        "activations": graph.activation_values[graph.selected_features[feat]].cpu(),
        "input_tokens": graph.input_tokens.cpu(),
        "logit_token_ids": graph.logit_token_ids.cpu(),
        "logit_probabilities": graph.logit_probabilities.cpu(),
        "scan_name": getattr(graph, "scan_name", None),
    }


def _edge_score(weight, row_abs_sum, target_weight, dst):
    return weight.abs().double() / row_abs_sum[dst].clamp(min=1e-10) * target_weight[dst]


def reprune(sp: dict, node_threshold: float = 0.8, edge_threshold: float = 0.98):
    """Masks over a ``sparsify`` dict's stored nodes and edges, identical to ``prune`` on the full graph.

    Returns ``(node_mask, edge_mask)``: (n_stored,) and (n_stored_edges,) bools.
    """
    r = sp["range"]
    if not r["min_node_threshold"] <= node_threshold <= r["node_threshold"] or not 0 < edge_threshold <= r["edge_threshold"]:
        raise ValueError(f"thresholds ({node_threshold}, {edge_threshold}) outside the stored range {r}")
    n = sp["n_nodes"]
    n_fixed = len(sp["input_tokens"]) + len(sp["logit_probabilities"])
    fixed = sp["node_index"].long() >= n - n_fixed
    infl = sp["influence"]

    # Node step: find_threshold over the top of the influence order (all stored) and the stored total.
    top = infl[infl >= sp["influence_cut"]].sort(descending=True).values
    i = int(torch.searchsorted(top.cumsum(0) / sp["influence_total"], node_threshold))
    node_mask = (infl >= top[min(i, len(top) - 1)]) | fixed

    # Edge step: full-graph scores; denominator = edge mass among the kept nodes.
    src, dst = sp["edge_index"].long()
    score = _edge_score(sp["edge_weight"], sp["row_abs_sum"], sp["target_weight"], dst)
    inside = node_mask[src] & node_mask[dst]
    desc = score[inside].sort(descending=True).values
    mass = sp["edge_mass"][int((node_mask & ~fixed).sum())]
    j = int(torch.searchsorted(desc.cumsum(0) / mass, edge_threshold))
    assert j < len(desc), "edge cutoff fell outside the stored edges"
    edge_mask = inside & (score >= desc[j])

    # Cleanup as prune_graph: features and errors need an outgoing edge, features an incoming one.
    gi = sp["node_index"].long()
    needs_out, needs_in = ~fixed, gi < sp["n_features"]
    while True:
        edge_mask &= node_mask[src] & node_mask[dst]
        has_out = torch.zeros_like(node_mask).index_fill_(0, src[edge_mask], True)
        has_in = torch.zeros_like(node_mask).index_fill_(0, dst[edge_mask], True)
        new = node_mask & (has_out | ~needs_out) & (has_in | ~needs_in)
        if torch.equal(new, node_mask):
            return node_mask, edge_mask
        node_mask = new


def prune(graph, node_threshold: float = 0.8, edge_threshold: float = 0.98) -> Masks:
    """Dense node/edge masks over the full graph (full-graph edge scoring; see the module docstring)."""
    sp = sparsify(graph, node_threshold, edge_threshold, node_threshold)
    node_mask, edge_mask = reprune(sp, node_threshold, edge_threshold)
    gi = sp["node_index"].long()
    src, dst = sp["edge_index"].long()
    n = sp["n_nodes"]
    full_nodes = torch.zeros(n, dtype=torch.bool)
    full_nodes[gi] = node_mask
    full_edges = torch.zeros(n, n, dtype=torch.bool)
    full_edges[gi[dst[edge_mask]], gi[src[edge_mask]]] = True
    return Masks(full_nodes, full_edges)


def save_compact(graph, path: str | Path, **sparse_kw) -> None:
    """``torch.save`` the ``sparsify`` dict (default range ``SPARSE_RANGE``)."""
    torch.save(sparsify(graph, **{**SPARSE_RANGE, **sparse_kw}), path)


def nbytes(obj) -> int:
    """Serialized size of ``obj`` under ``torch.save``."""
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.tell()


# --------------------------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------------------------

def label_record(record: dict, problem: Problem, tokenizer) -> list[StepGrade]:
    """Grade a ``gemma.run_problems`` record; the last step is unusable if generation was cut off
    (``record["complete"]``; older records without it: no blank line in the completion)."""
    completion = tokenizer.decode(record["tokens"][record["n_prompt"]:])
    lines = [s["line"] for s in record["steps"]]
    return grade_steps(problem.expression, lines, complete=record.get("complete", "\n\n" in completion))


def build_graph_retrying(model, tokens: torch.Tensor, pos: int, min_batch_size: int = 8, **kw):
    """``build_graph``, halving the attribution batch size after each CUDA out-of-memory error (long prefixes need
    more memory; the batch size changes speed, not the graph). Returns ``(graph, batch_size used)``."""
    import gc

    batch_size = kw.pop("batch_size", ATTRIBUTION_KW["batch_size"])
    while True:
        try:
            return build_graph(model, tokens, pos, batch_size=batch_size, **kw), batch_size
        except torch.OutOfMemoryError:
            if batch_size // 2 < min_batch_size:
                raise
        batch_size //= 2  # outside the except block, so the failed attempt's tensors can be freed
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"out of memory at pos {pos}: retrying with batch size {batch_size}", flush=True)


def step_kind(grade: StepGrade, step: dict) -> str:
    """"compute", or for a step that computes nothing (``problems.is_restatement``): "restatement" (the first
    line restates the problem) or "repeat" (the model repeats its previous line)."""
    if not is_restatement(step["line"], step.get("prev_line", "")):
        return "compute"
    return "restatement" if grade.step_idx == 0 else "repeat"


def anchor_positions(step: dict, anchors=ANCHORS) -> dict[str, int]:
    """Token position of each requested anchor; "min" needs ``gemma.add_anchors`` on the record first."""
    if set(anchors) - set(ANCHORS):
        raise ValueError(f"unknown anchors {set(anchors) - set(ANCHORS)}; expected some of {ANCHORS}")
    if "min" in anchors and "pos_min" not in step:
        raise KeyError("anchor 'min' needs pos_min: run gemma.add_anchors on the record first")
    return {a: step["pos"] if a == "final" else step["pos_min"] for a in anchors}


def build_dataset(model, records, problems: dict[str, Problem], out_dir: str | Path, anchors=("final",),
                  storage: str = "compact", node_threshold: float = 0.8, edge_threshold: float = 0.98,
                  **attr_kw) -> Path:
    """Build and save a graph for every labelled step at each anchor; one manifest row per (step, anchor).

    ``records`` are ``gemma.run_problems`` records (dicts or paths). Anchors at the same position share one
    graph file (``graphs/{pid}_s{step}_p{pos}.pt``). Steps that compute nothing are built too, as a control,
    with ``kind`` "restatement" or "repeat" (``step_kind``). Resumable: (step, anchor) rows already in
    ``out_dir/manifest.jsonl`` are skipped. Scoring and saving run in a background thread while the GPU
    attributes the next graph. A graph that runs out of GPU memory is retried at a smaller batch size
    (``build_graph_retrying``).

    Row: ``graph_path, mask_path`` (None for "compact": re-pruned at load), ``problem_id, step_idx, anchor,
    pos, label, kind, storage``, ``anchor_ok`` (the rank-1 logit is ``tokens[pos]``, as greedy decoding
    implies), ``n_logits, top1_prob, n_active`` (active features before the cap), ``batch_size`` (attribution),
    ``replacement_score, completeness_score``, ``seconds`` (attribution) and ``save_seconds``. Paths are
    relative to ``out_dir``.
    """
    if storage not in ("full", "compact"):
        raise ValueError(f"storage must be 'full' or 'compact', got {storage!r}")
    out_dir = Path(out_dir)
    (out_dir / "graphs").mkdir(parents=True, exist_ok=True)
    if storage == "full":
        (out_dir / "masks").mkdir(exist_ok=True)
    manifest = out_dir / "manifest.jsonl"
    done = {(r["problem_id"], r["step_idx"], r.get("anchor", "final")) for r in jsonl.read(manifest)}

    def save(graph, rows):  # worker thread: CPU-side scoring and saving
        from circuit_tracer.graph import compute_graph_scores

        t = time.perf_counter()
        rep, comp = compute_graph_scores(graph)
        if storage == "full":
            graph.to_pt(out_dir / rows[0]["graph_path"])
            torch.save(prune(graph, node_threshold, edge_threshold)._asdict(), out_dir / rows[0]["mask_path"])
        else:
            r = SPARSE_RANGE  # widen the stored range to cover the requested thresholds
            save_compact(graph, out_dir / rows[0]["graph_path"],
                         node_threshold=max(r["node_threshold"], node_threshold),
                         edge_threshold=max(r["edge_threshold"], edge_threshold),
                         min_node_threshold=min(r["min_node_threshold"], node_threshold))
        stats = {"replacement_score": rep, "completeness_score": comp, "save_seconds": time.perf_counter() - t}
        jsonl.append(manifest, *({**row, **stats} for row in rows))

    with ThreadPoolExecutor(1) as pool:
        pending = None
        for rec in records:
            rec = torch.load(rec, weights_only=False) if isinstance(rec, (str, Path)) else rec
            pid, tokens = rec["problem_id"], rec["tokens"]
            for grade, step in zip(label_record(rec, problems[pid], model.tokenizer), rec["steps"]):
                if grade.label is None:
                    continue
                by_pos = {}
                for anchor, pos in anchor_positions(step, anchors).items():
                    if (pid, grade.step_idx, anchor) not in done:
                        by_pos.setdefault(pos, []).append(anchor)
                for pos, names in by_pos.items():
                    t = time.perf_counter()
                    graph, batch_size = build_graph_retrying(model, tokens, pos, **attr_kw)
                    name = f"{pid}_s{grade.step_idx}_p{pos}"
                    row = {"graph_path": f"graphs/{name}.pt",
                           "mask_path": f"masks/{name}.pt" if storage == "full" else None,
                           "problem_id": pid, "step_idx": grade.step_idx, "pos": pos, "label": grade.label,
                           "kind": step_kind(grade, step), "storage": storage,
                           "anchor_ok": int(graph.logit_token_ids[0]) == int(tokens[pos]),
                           "n_logits": len(graph.logit_targets), "top1_prob": float(graph.logit_probabilities[0]),
                           "n_active": len(graph.active_features), "batch_size": batch_size,
                           "seconds": time.perf_counter() - t}
                    if pending is not None:
                        pending.result()  # at most one graph waits: bounds memory and surfaces errors
                    pending = pool.submit(save, graph, [{**row, "anchor": a} for a in names])
                    del graph
        if pending is not None:
            pending.result()
    return manifest
