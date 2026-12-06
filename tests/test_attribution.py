import numpy as np
import pytest
import torch

pytest.importorskip("circuit_tracer")
from circuit_tracer.graph import compute_node_influence, find_threshold, normalize_matrix, prune_graph  # noqa: E402

from gnn_interp import attribution  # noqa: E402
from gnn_interp import graph_data as gd  # noqa: E402
from tests.synthetic import N_LAYERS, N_POS, TOKEN_CLASSES, make_layered_graph  # noqa: E402

pytestmark = pytest.mark.needs_circuit_tracer
NODE_TS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
EDGE_TS = (0.5, 0.8, 0.9, 0.95, 0.98, 0.99)


def reference_prune(g, t, e):
    """circuit-tracer's ``prune_graph``, verbatim except edges are scored on the full graph."""
    A = g.adjacency_matrix
    n_tok, n_log, n_feat = len(g.input_tokens), len(g.logit_targets), len(g.selected_features)
    lw = torch.zeros(A.shape[0])
    lw[-n_log:] = g.logit_probabilities
    infl = compute_node_influence(A, lw)
    node_mask = infl >= find_threshold(infl, t)
    node_mask[-n_log - n_tok:] = True
    scores = normalize_matrix(A.double()) * (infl.double() + lw.double())[:, None]  # full-graph scoring
    scores[~node_mask] = 0
    scores[:, ~node_mask] = 0
    edge_mask = scores >= find_threshold(scores.flatten(), e)
    old = node_mask.clone()
    node_mask[: -n_log - n_tok] &= edge_mask[:, : -n_log - n_tok].any(0)
    node_mask[:n_feat] &= edge_mask[:n_feat].any(1)
    while not torch.all(node_mask == old):
        old[:] = node_mask
        edge_mask[~node_mask] = False
        edge_mask[:, ~node_mask] = False
        node_mask[: -n_log - n_tok] &= edge_mask[:, : -n_log - n_tok].any(0)
        node_mask[:n_feat] &= edge_mask[:n_feat].any(1)
    return node_mask, edge_mask & (A != 0)


def to_global(sp, node_mask, edge_mask):
    gi, (src, dst), n = sp["node_index"].long(), sp["edge_index"].long(), sp["n_nodes"]
    nodes, edges = torch.zeros(n, dtype=torch.bool), torch.zeros(n, n, dtype=torch.bool)
    nodes[gi] = node_mask
    edges[gi[dst[edge_mask]], gi[src[edge_mask]]] = True
    return nodes, edges


@pytest.fixture(params=range(4))
def graph(request):
    return make_layered_graph(np.random.default_rng(request.param))


def test_reprune_matches_reference(graph):
    sp = attribution.sparsify(graph)
    for t in NODE_TS:
        for e in EDGE_TS:
            ref_nodes, ref_edges = reference_prune(graph, t, e)
            nodes, edges = to_global(sp, *attribution.reprune(sp, t, e))
            assert torch.equal(nodes, ref_nodes), (t, e)
            assert torch.equal(edges, ref_edges), (t, e)


def test_prune_matches_reference(graph):
    masks = attribution.prune(graph, 0.8, 0.98)
    ref_nodes, ref_edges = reference_prune(graph, 0.8, 0.98)
    assert torch.equal(masks.node_mask, ref_nodes) and torch.equal(masks.edge_mask, ref_edges)


def test_node_set_matches_circuit_tracer(graph):
    """Before the edge step, kept nodes are exactly prune_graph's (only edge scoring differs)."""
    sp = attribution.sparsify(graph, 0.8, 0.98, 0.8)
    A = graph.adjacency_matrix
    lw = torch.zeros(A.shape[0])
    lw[-len(graph.logit_targets):] = graph.logit_probabilities
    infl = compute_node_influence(A, lw)
    expected = (infl >= find_threshold(infl, 0.8)).nonzero().squeeze(1)
    fixed = len(graph.input_tokens) + len(graph.logit_targets)
    expected = torch.unique(torch.cat([expected, torch.arange(A.shape[0] - fixed, A.shape[0])]))
    assert torch.equal(sp["node_index"].long(), expected)
    # final masks stay close to circuit-tracer's (renormalised) edge scoring
    ct_nodes = prune_graph(graph, 0.8, 0.98).node_mask
    ours = attribution.prune(graph, 0.8, 0.98).node_mask
    assert (ct_nodes & ours).sum() / (ct_nodes | ours).sum() > 0.5


def test_sparse_storage_is_smaller(graph):
    sp = attribution.sparsify(graph)
    gi = sp["node_index"].long()
    all_edges = int((graph.adjacency_matrix[gi][:, gi] != 0).sum())
    assert 0 < sp["edge_index"].shape[1] < all_edges
    assert sp["edge_index"].dtype == torch.int16 and len(sp["edge_mass"]) <= len(gi) + 1


def test_out_of_range_raises(graph):
    sp = attribution.sparsify(graph, 0.9, 0.98, 0.6)
    for t, e in [(0.95, 0.9), (0.5, 0.9), (0.8, 0.99)]:
        with pytest.raises(ValueError):
            attribution.reprune(sp, t, e)


def test_compact_roundtrip_matches_graph_to_data(graph, tmp_path):
    path = tmp_path / "g.pt"
    attribution.save_compact(graph, path)
    sp = torch.load(path, weights_only=False)
    errs = torch.rand(N_LAYERS, N_POS)
    for t, e in [(0.8, 0.98), (0.6, 0.9)]:
        a = gd.graph_to_data(graph, 1, errs, TOKEN_CLASSES, 4, *attribution.prune(graph, t, e))
        b = gd.compact_to_data(sp, 1, errs, TOKEN_CLASSES, 4, t, e)
        for key in ("x", "edge_index", "edge_weight", "w_scale", "node_type", "layer_idx", "pos_idx",
                    "anchor_index", "feat_key", "logit_probs", "y"):
            assert torch.allclose(a[key].float(), b[key].float()), key


def test_load_dataset_reads_compact_rows(graph, tmp_path):
    import json

    attribution.save_compact(graph, tmp_path / "g.pt")
    step = {"error_norms": torch.rand(N_LAYERS, N_POS), "line": "= 5", "prev_line": ""}
    torch.save({"steps": [step]}, tmp_path / "p0.pt")
    row = {"graph_path": "g.pt", "mask_path": None, "problem_id": "p0", "step_idx": 0, "label": 1,
           "storage": "compact"}
    (tmp_path / "manifest.jsonl").write_text(json.dumps(row) + "\n")
    d, = gd.load_dataset(tmp_path / "manifest.jsonl", tmp_path, TOKEN_CLASSES, 4, node_threshold=0.7)
    ref = gd.graph_to_data(graph, 1, step["error_norms"], TOKEN_CLASSES, 4, *attribution.prune(graph, 0.7, 0.98))
    assert torch.equal(d.edge_index, ref.edge_index) and torch.allclose(d.x, ref.x) and d.line == "= 5"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_attribution_kw_keeps_all_logits_when_confident(dtype):
    """A confident top-1 probability rounds to 1.0 in bf16; the logit cutoff must still keep max_n_logits nodes."""
    from circuit_tracer.utils.salient_logits import compute_salient_logits

    logits = torch.zeros(50)
    logits[0] = 20.0
    kw = attribution.ATTRIBUTION_KW
    ids, _, _ = compute_salient_logits(logits.to(dtype), torch.randn(4, 50, dtype=dtype),
                                       max_n_logits=kw["max_n_logits"], desired_logit_prob=kw["desired_logit_prob"])
    assert len(ids) == kw["max_n_logits"]


def test_build_dataset_anchors_kinds_resume_and_load(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from gnn_interp import jsonl
    from gnn_interp.problems import Problem
    from tests.synthetic import fake_build_graph, fake_tokenizer, make_calibration_dir

    calib = make_calibration_dir(tmp_path / "bal", {"p0": ("easy", "wrong"), "p1": ("easy", "restate")})
    recs = {p: torch.load(calib / "records" / f"{p}.pt", weights_only=False) for p in ("p0", "p1")}
    # p0: "= 5 + 1" (final 6, min 4), "= 7" (final = min = 9); p1: "=2 + 3 + 1" (a restatement; 4 = 4), "= 6" (7 = 7)
    for (pid, i), pos_min in {("p0", 0): 4, ("p0", 1): 9, ("p1", 0): 4, ("p1", 1): 7}.items():
        recs[pid]["steps"][i]["pos_min"] = pos_min
    build = fake_build_graph(bad_positions={7})  # p1's last graph: rank-1 logit is not the written token
    monkeypatch.setattr(attribution, "build_graph", build)
    model, out = SimpleNamespace(tokenizer=fake_tokenizer()), tmp_path / "ds"
    probs = {p: Problem(p, "2 + 3 + 1", 6, 2, "") for p in recs}
    run = lambda: attribution.build_dataset(model, list(recs.values()), probs, out, anchors=("final", "min"))  # noqa: E731

    manifest = run()
    rows = jsonl.read(manifest)
    assert len(rows) == 8 and len(build.calls) == len({r["graph_path"] for r in rows}) == 5
    by = {(r["problem_id"], r["step_idx"], r["anchor"]): r for r in rows}
    assert (by["p0", 0, "final"]["pos"], by["p0", 0, "min"]["pos"]) == (6, 4)
    assert by["p0", 1, "final"]["graph_path"] == by["p0", 1, "min"]["graph_path"]  # same token: one graph
    assert by["p0", 1, "final"]["label"] == 1 and by["p1", 0, "final"]["kind"] == "restatement"
    assert by["p0", 0, "final"]["anchor_ok"] and not by["p1", 1, "final"]["anchor_ok"]
    assert all(0 <= r["replacement_score"] <= 1 and r["n_logits"] == 3 for r in rows)
    assert all((out / r["graph_path"]).exists() for r in rows)

    run()  # resume: nothing is rebuilt
    assert len(build.calls) == 5
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows[:-2]))  # lose the last graph's two rows
    run()
    assert len(build.calls) == 6 and len(jsonl.read(manifest)) == 8

    rec_dir = tmp_path / "recs"
    rec_dir.mkdir()
    for p, r in recs.items():
        torch.save(r, rec_dir / f"{p}.pt")
    final = gd.load_dataset(manifest, rec_dir, TOKEN_CLASSES, 4, anchor="final")
    mins = gd.load_dataset(manifest, rec_dir, TOKEN_CLASSES, 4, anchor="min")
    ctrl = gd.load_dataset(manifest, rec_dir, TOKEN_CLASSES, 4, kinds=("restatement", "repeat"))
    keys = lambda ds: [(d.problem_id, d.step_idx) for d in ds]  # noqa: E731
    assert keys(final) == keys(mins) == [("p0", 0), ("p0", 1)]  # restatement excluded, bad target skipped
    n_tokens = lambda d: int((d.node_type == gd.TOKEN).sum())  # noqa: E731
    assert (n_tokens(final[0]), n_tokens(mins[0])) == (6, 4) and [d.kind for d in ctrl] == ["restatement"]


def test_build_graph_retrying_halves_batch_size_on_oom(monkeypatch):
    tried = []

    def fake(model, tokens, pos, batch_size, **kw):
        tried.append(batch_size)
        if batch_size > 16:
            raise torch.OutOfMemoryError("fake")
        return "graph"

    monkeypatch.setattr(attribution, "build_graph", fake)
    assert attribution.build_graph_retrying(None, torch.arange(4), 3, batch_size=64) == ("graph", 16)
    assert tried == [64, 32, 16]
    with pytest.raises(torch.OutOfMemoryError):
        attribution.build_graph_retrying(None, torch.arange(4), 3, batch_size=64, min_batch_size=32)


def test_build_graph_rejects_wrong_logit_count(monkeypatch):
    import types

    import circuit_tracer

    monkeypatch.setattr(circuit_tracer, "attribute", lambda *a, **k: types.SimpleNamespace(logit_targets=[0, 1]))
    with pytest.raises(RuntimeError, match="expected 5 logit nodes, got 2"):
        attribution.build_graph(None, torch.arange(4), 3)
