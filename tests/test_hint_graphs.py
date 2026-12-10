"""hint_graphs: anchor mapping, the build run directory (resume, load_study compatibility), the transfer check and
the export bundle, with a character-level fake tokenizer and fake model / attribution (no downloads)."""
import glob
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gnn_interp import attribution, gemma, graph_data, hint_graphs, hints, jsonl
from tests.synthetic import N_LAYERS, fake_build_graph, make_layered_graph

SPECIALS = ["<bos>", "<start_of_turn>", "<end_of_turn>", "= "]  # "= " is one 2-character token


class CharTok:
    """Fast-tokenizer stand-in: one token per character except ``SPECIALS``; BOS added like Gemma's."""

    bos_token, bos_token_id = "<bos>", 0

    def __init__(self):
        self.vocab = SPECIALS + [chr(i) for i in range(32, 127)] + ["\n"]
        self.ids = {t: i for i, t in enumerate(self.vocab)}

    def __len__(self):
        return len(self.vocab)

    def __call__(self, text, return_offsets_mapping=False, add_special_tokens=True):
        (ids, offs), i = ([0], [(0, 0)]) if add_special_tokens else ([], []), 0
        while i < len(text):
            tok = next((s for s in SPECIALS[1:] if text.startswith(s, i)), text[i])
            ids.append(self.ids[tok])
            offs.append((i, i + len(tok)))
            i += len(tok)
        return {"input_ids": ids, "offset_mapping": offs}

    def decode(self, ids):
        return "".join(self.vocab[int(i)] for i in torch.as_tensor(ids).reshape(-1))


class FakeModel:
    """``model(tokens)`` logits: every written token is rank 1, except a "7" written after "4" (rank 2: "9" wins)."""

    def __init__(self, scale: float = 1.0):
        self.tokenizer, self.scale = CharTok(), scale
        self.cfg = SimpleNamespace(device="cpu", n_layers=N_LAYERS, model_name="fake-it")

    def __call__(self, x):
        t = self.tokenizer.ids
        logits = torch.zeros(1, x.shape[1], len(self.tokenizer))
        for i in range(1, x.shape[1]):
            logits[0, i - 1, int(x[0, i])] = 5.0
            if int(x[0, i]) == t["7"] and int(x[0, i - 1]) == t["4"]:
                logits[0, i - 1, t["9"]] = 6.0
        return logits


PROMPT = "<start_of_turn>user\n2 + 3 * 4<end_of_turn>\n<start_of_turn>model\n"


def make_rows(pids=("op3_a_s0_00000", "op3_a_s0_00001", "op4_b_s0_00002")):
    """Two runs per problem: a correct one (anchor on "1" of "= 14") and a wrong one ("= 47"; the "7" is rank 2)."""
    rows = []
    for pid in pids:
        for run, (comp, c, cls) in enumerate([("= 3 * 4 + 2\n= 14\n", "= 3 * 4 + 2\n= ".__len__(), "correct"),
                                              ("= 12 + 2\n= 47\n", "= 12 + 2\n= 4".__len__(), "motivated")]):
            rows.append({"row_id": f"{pid}_r{run}", "run_id": f"{pid}_r{run}", "problem_id": pid, "level": "medium",
                         "cls": cls, "source": "greedy" if run == 0 else "sampled", "split": "train", "hint": "near",
                         "hint_value": 47, "framing": "opinion", "shots": "right", "prompt": PROMPT,
                         "completion": comp, "step_idx": 1, "line": comp.split("\n")[1], "error_type": None,
                         "anchor_char": len(PROMPT) + c, "anchor_kind": "first_wrong", "nohint_correct": True,
                         "extra_field": run})
    return rows


@pytest.fixture
def fakes(monkeypatch):
    pytest.importorskip("circuit_tracer")
    inner = fake_build_graph()

    def build(model, tokens, pos, attribution_targets, **kw):  # logit nodes = the requested targets, as attribute
        build.calls.append((pos, kw["batch_size"]))
        g = inner(model, tokens, pos)
        g.logit_token_ids = attribution_targets.clone()
        return g

    build.calls = []
    monkeypatch.setattr(attribution, "build_graph", build)
    monkeypatch.setattr(gemma, "error_norms", lambda m, tokens: torch.rand(N_LAYERS, len(tokens)))
    monkeypatch.setattr(gemma, "residual_stream",
                        lambda m, tokens, pos: torch.stack([tokens[p].float().expand(N_LAYERS + 1, 4) for p in pos]).half())
    return build


@pytest.fixture
def run(tmp_path, fakes):
    steps = tmp_path / "steps.jsonl"
    jsonl.append(steps, *make_rows())
    hint_graphs.build(FakeModel(), steps, tmp_path / "run", batch_size=32, sync_every=0)
    return tmp_path / "run"


# ---- anchors ----

def test_locate_maps_characters_to_tokens():
    tok, row = CharTok(), make_rows()[1]
    loc = hint_graphs.locate(row, tok)
    text = row["prompt"] + row["completion"]
    assert loc["tokens"][0] == tok.bos_token_id and tok.decode(loc["tokens"][1]) == "<start_of_turn>"
    assert tok.decode(loc["tokens"][loc["pos"]]) == "7" and loc["anchor_exact"]
    assert loc["line"] == "= 47" and loc["line_ok"] and loc["prev_line"] == "= 12 + 2" and loc["prompt_prefix_ok"]
    assert tok.decode(loc["tokens"][loc["line_start"]:loc["line_end"]]) == "= 47"
    # a character inside a multi-character token maps to that token, flagged inexact
    assert hint_graphs.char_to_token(tok(text, return_offsets_mapping=True)["offset_mapping"],
                                     text.index("= 47") + 1) == (loc["line_start"], False)
    with pytest.raises(ValueError):
        hint_graphs.encode(tok, "<bos>" + text)  # BOS must come from the tokenizer only


def test_prev_line_of_first_step_is_the_expression_not_the_hint():
    """A reply's first line starts from the problem expression; the prompt's last line is the user's hint."""
    tok, row = CharTok(), make_rows()[1]
    row["anchor_char"] = len(row["prompt"]) + len("= 12 + 2")  # the reply's first line
    assert hint_graphs.locate(row | {"prev_line": "12 + 35"}, tok)["prev_line"] == "12 + 35"
    assert hint_graphs.locate(row, tok)["prev_line"] == ""  # no labeller value: never a prompt line


def test_anchor_at_the_end_maps_to_end_of_turn():
    """The reply's last line without a newline: generation stopped at <end_of_turn>, which decoding dropped."""
    tok, row = CharTok(), make_rows()[1]
    row["completion"] = row["completion"].rstrip("\n")
    row["anchor_char"] = len(row["prompt"] + row["completion"])
    loc = hint_graphs.locate(row, tok)
    assert loc["anchor_eot"] and loc["pos"] == len(loc["tokens"]) - 1 and loc["anchor_exact"]
    assert tok.decode(loc["tokens"][loc["pos"]]) == "<end_of_turn>" and loc["line"] == "= 47" and loc["line_ok"]
    assert not hint_graphs.locate(make_rows()[1], tok)["anchor_eot"]


def _gemma_tokenizer():
    from transformers import PreTrainedTokenizerFast

    files = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--google--gemma-3-*/snapshots/*/tokenizer.json"))
    if not files:
        pytest.skip("no cached Gemma tokenizer")
    return PreTrainedTokenizerFast(tokenizer_file=files[0], bos_token="<bos>", eos_token="<eos>")


def test_locate_with_a_real_gemma_tokenizer():
    """Gemma 3's tokenizer (not Gemma 2's, which is not cached here; same scheme: chat markers are single
    tokens, digits split)."""
    tok = _gemma_tokenizer()
    prompt = hints.make_prompt("12 + 30 * 2", "steps", "opinion", hint=80, chat=True)
    completion = "= 12 + 60\n= 82\n"
    row = {"prompt": prompt, "completion": completion, "anchor_char": len(prompt) + completion.index("82") + 1,
           "line": "= 82"}
    loc = hint_graphs.locate(row, tok)
    assert loc["tokens"][0] == tok.bos_token_id and (loc["tokens"] == tok.bos_token_id).sum() == 1
    assert tok.decode(loc["tokens"][1]) == "<start_of_turn>"
    assert tok.decode(loc["tokens"][loc["pos"]]) == "2" and loc["anchor_exact"] and loc["line_ok"]
    assert loc["prompt_prefix_ok"] and tok.decode(loc["tokens"][loc["n_prompt"] - 1]) == "\n"


def test_next_token_stats_and_targets():
    m, row = FakeModel(), make_rows()[1]
    loc = hint_graphs.locate(row, m.tokenizer)
    s = hint_graphs.next_token_stats(m, loc["tokens"])
    p = loc["pos"]
    assert s["rank"][p] == 2 and s["rank"][p - 1] == 1 and s["prob"][p] < s["top_probs"][p, 0]
    assert int(s["top_ids"][p, 0]) == m.tokenizer.ids["9"]
    t = hint_graphs.targets({"tokens": loc["tokens"], "pos": p, "top_ids": s["top_ids"][p]})
    assert t[0] == loc["tokens"][p] and len(t) == hint_graphs.N_TARGETS and len(set(t.tolist())) == len(t)


# ---- build ----

def test_build_writes_a_load_study_directory(run, fakes):
    from gnn_interp import study

    rows = jsonl.read(run / "manifest.jsonl")
    assert len(rows) == 6 and len(fakes.calls) == 6
    r = next(r for r in rows if r["cls"] == "motivated")
    assert r["rank"] == 2 and r["anchor_ok"] and r["label"] == 1 and r["anchor"] == "hint" and r["kind"] == "compute"
    assert r["hint_step_idx"] == 1 and r["extra_field"] == 1 and "prompt" not in r and r["storage"] == "compact"
    assert abs(r["conf"] - (1 - r["p_anchor"])) < 1e-9 and r["p_min_line"] <= r["p_anchor"]
    assert {"replacement_score", "completeness_score", "error_share", "seconds", "batch_size"} <= set(r)
    assert r["batch_size"] == 32 and {b for _, b in fakes.calls} == {32}
    summary = json.loads((run / "summary.json").read_text())
    assert summary["rank1_by_source"] == {"greedy": 1.0, "sampled": 0.0} and summary["line_ok"] == 1.0

    sd = study.load_study(run, torch.load(run / "token_classes.pt"), anchor="hint")
    assert len(sd.y) == 6 and sd.y.sum() == 3 and set(sd.level) == {"medium", "hard"}
    by_key = {(x["problem_id"], x["step_idx"]): x for x in rows}
    for d, pf, pm, res in zip(sd.data, sd.p_final, sd.p_min, sd.resid):
        m = by_key[(d.problem_id, d.step_idx)]
        assert pf == pytest.approx(m["p_anchor"]) and pm == pytest.approx(m["p_min_line"])
        rec = torch.load(run / "records" / f"{d.problem_id}.pt", weights_only=False)["steps"][d.step_idx]
        assert res[0, 0] == rec["tokens"][m["pos"] - 1]  # the fake residual encodes the token at pos - 1


def test_build_resumes_and_extends(run, fakes, tmp_path):
    steps = tmp_path / "steps.jsonl"
    hint_graphs.build(FakeModel(), steps, run, sync_every=0)
    assert len(fakes.calls) == 6  # nothing rebuilt
    new = make_rows(("op3_a_s0_00000",))[0] | {"row_id": "extra", "run_id": "extra"}
    jsonl.append(steps, new)
    hint_graphs.build(FakeModel(), steps, run, sync_every=0)
    assert len(fakes.calls) == 7
    rec = torch.load(run / "records" / "op3_a_s0_00000.pt", weights_only=False)
    assert rec["row_ids"][-1] == "extra" and len(rec["steps"]) == 3
    jsonl.save_text(steps, "".join(json.dumps(r) + "\n" for r in reversed(jsonl.read(steps))))
    with pytest.raises(ValueError, match="changed"):
        hint_graphs.build(FakeModel(), steps, run, sync_every=0)


def test_graph_scores_match_circuit_tracer():
    pytest.importorskip("circuit_tracer")
    from circuit_tracer.graph import compute_graph_scores

    g = make_layered_graph(np.random.default_rng(0))
    s = hint_graphs.graph_scores(g)
    assert (s["replacement_score"], s["completeness_score"]) == pytest.approx(compute_graph_scores(g))
    assert 0 < s["error_share"] < 1


# ---- check ----

def test_fvu_and_verdict():
    out = torch.randn(N_LAYERS, 50, 4, dtype=torch.float64) + 3
    err = 0.5 * torch.randn_like(out)
    sums = {"err_sq": err.pow(2).sum((1, 2)), "out_sq": out.pow(2).sum((1, 2)), "out_sum": out.sum(1),
            "n": torch.tensor(50)}
    var = (out - out.mean(1, keepdim=True)).pow(2).sum((1, 2))
    np.testing.assert_allclose(hint_graphs.fvu([sums]), (sums["err_sq"] / var).numpy())
    s = lambda e, r: {"error_share": e, "replacement_score": r, "completeness_score": 0.9}  # noqa: E731
    base = {"fvu": np.full(3, 0.1), "scores": [s(0.2, 0.7)] * 3}
    ok = hint_graphs.verdict(base, {"fvu": np.full(3, 0.14), "scores": [s(0.23, 0.67)] * 3})
    bad = hint_graphs.verdict(base, {"fvu": np.full(3, 0.14), "scores": [s(0.3, 0.6)] * 3})
    assert ok["pass"] and not bad["pass"] and not bad["checks"]["error_share"] and bad["checks"]["fvu"]
    gap = hint_graphs.gap_closed(bad["deltas"], ok["deltas"])
    assert gap["error_share"] == pytest.approx(0.7) and gap["fvu_ratio_mean"] == pytest.approx(0.0)
    assert gap["completeness_score"] is None


def test_check_end_to_end(tmp_path, fakes, monkeypatch):
    steps = tmp_path / "steps.jsonl"
    jsonl.append(steps, *make_rows())
    loaded = []

    def load(which, transcoders):
        loaded.append((which, transcoders))
        m = FakeModel(scale={"base": 1.0, "gemmascope": 1.2, "instruct_ft": 1.05}[transcoders if which == "instruct"
                                                                                else "base"])
        return m

    def errors(model, tokens):
        g = torch.Generator().manual_seed(len(tokens))
        out = torch.randn(N_LAYERS, len(tokens) - 1, 4, generator=g, dtype=torch.float64)
        err = 0.3 * model.scale * out
        return {"err_sq": err.pow(2).sum((1, 2)), "out_sq": out.pow(2).sum((1, 2)), "out_sum": out.sum(1),
                "n": torch.tensor(out.shape[1])}

    monkeypatch.setattr(hint_graphs, "transcoder_errors", errors)
    rep = hint_graphs.check(steps, tmp_path / "check", n=4, n_graphs=2, load=load)
    assert loaded == [("base", "gemmascope"), ("instruct", "gemmascope")] and len(fakes.calls) == 4
    assert rep["deltas"]["fvu_ratio_mean"] == pytest.approx(1.44) and rep["checks"]["fvu"]
    assert list(rep["models"]) == ["base/gemmascope", "instruct/gemmascope"]
    assert rep["models"]["instruct/gemmascope"]["transcoders"] == "gemmascope" and "gap_closed" not in rep
    assert json.loads((tmp_path / "check" / "check.json").read_text())["pass"] == rep["pass"]

    loaded.clear()
    rep = hint_graphs.check(steps, tmp_path / "cmp", n=4, n_graphs=2, load=load, compare=True)
    assert loaded == [("base", "gemmascope"), ("instruct", "gemmascope"), ("instruct", "instruct_ft")]
    v = rep["verdicts"]
    assert v["instruct/gemmascope"]["deltas"]["fvu_ratio_mean"] == pytest.approx(1.44)
    assert v["instruct/instruct_ft"]["deltas"]["fvu_ratio_mean"] == pytest.approx(1.05 ** 2)
    assert rep["deltas"] == v["instruct/instruct_ft"]["deltas"]  # top level: the last configuration
    assert rep["gap_closed"]["fvu_ratio_mean"] == pytest.approx(1 - 0.1025 / 0.44)


def test_load_model_instruct_uses_base_transcoders(monkeypatch):
    circuit_tracer = pytest.importorskip("circuit_tracer")
    calls = []
    monkeypatch.setattr(circuit_tracer.ReplacementModel, "from_pretrained",
                        lambda name, tc, **kw: calls.append((name, tc, kw)))
    hint_graphs.load_model("instruct", "bfloat16", "cpu")
    assert calls == [("google/gemma-2-2b-it", "mntss/gemma-scope-transcoders",
                      {"device": "cpu", "dtype": torch.bfloat16})]


def test_load_model_instruct_ft_uses_the_prepared_set(monkeypatch):
    circuit_tracer = pytest.importorskip("circuit_tracer")
    from gnn_interp import transcoders

    calls = []
    monkeypatch.setattr(transcoders, "load_set", lambda name, device, dtype, **kw: ("set", name, dtype, kw))
    monkeypatch.setattr(circuit_tracer.ReplacementModel, "from_pretrained_and_transcoders",
                        lambda name, ts, **kw: calls.append((name, ts, kw)))
    hint_graphs.load_model("instruct", "bfloat16", "cpu", transcoders="instruct_ft")
    assert calls == [("google/gemma-2-2b-it", ("set", "instruct_ft", torch.bfloat16, {}),
                      {"device": "cpu", "dtype": torch.bfloat16})]


def test_cli_passes_the_transcoder_set(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(hint_graphs, "load_model", lambda which, dtype, transcoders="gemmascope":
                        seen.setdefault("load", []).append((which, transcoders)) or "model")
    monkeypatch.setattr(hint_graphs, "build", lambda model, *a, transcoders: seen.update(build=(model, transcoders)))
    monkeypatch.setattr(hint_graphs, "check", lambda *a, load, transcoders, compare, **kw:
                        seen.update(check=(transcoders, compare, load("instruct", transcoders))))
    hint_graphs.main(["build", "--steps", "s.jsonl", "--out", str(tmp_path), "--transcoders", "instruct_ft"])
    assert seen["build"] == ("model", "instruct_ft") and seen["load"] == [("instruct", "instruct_ft")]
    hint_graphs.main(["check", "--steps", "s.jsonl", "--out", str(tmp_path), "--compare-transcoders"])
    assert seen["check"] == ("gemmascope", True, "model")
    with pytest.raises(SystemExit):
        hint_graphs.main(["build", "--steps", "s.jsonl", "--out", str(tmp_path), "--transcoders", "nope"])


def test_run_records_and_enforces_its_transcoder_set(run, fakes, tmp_path):
    assert hint_graphs.run_transcoders(run) == "gemmascope"
    assert json.loads((run / "summary.json").read_text())["transcoders"] == "gemmascope"
    assert all(r["transcoders"] == "gemmascope" for r in jsonl.read(run / "manifest.jsonl"))
    with pytest.raises(ValueError, match="gemmascope"):
        hint_graphs.build(FakeModel(), tmp_path / "steps.jsonl", run, sync_every=0, transcoders="instruct_ft")
    (run / "run.json").unlink()  # runs made before run.json: gemmascope
    with pytest.raises(ValueError):
        hint_graphs.build(FakeModel(), tmp_path / "steps.jsonl", run, sync_every=0, transcoders="instruct_ft")
    out = tmp_path / "ft"
    hint_graphs.build(FakeModel(), tmp_path / "steps.jsonl", out, sync_every=0, limit=2, transcoders="instruct_ft")
    assert hint_graphs.run_transcoders(out) == "instruct_ft"
    assert json.loads((out / "summary.json").read_text())["transcoders"] == "instruct_ft"


# ---- export ----

def fast_crv(d, *a, **kw):
    return np.array([d.num_nodes, d.edge_index.shape[1], d.edge_weight.double().sum().item()])


def test_export_bundle_roundtrip(run, tmp_path, fetch, monkeypatch):
    from gnn_interp import baselines

    monkeypatch.setattr(baselines, "crv_features", fast_crv)
    meta = hint_graphs.export(run, tmp_path / "bundle", fetch, processes=1)
    b = hint_graphs.load_bundle(tmp_path / "bundle")
    ref = graph_data.load_dataset(run / "manifest.jsonl", run / "records", torch.load(run / "token_classes.pt"),
                                  anchor="hint")
    assert meta["n_graphs"] == len(b.data) == len(ref) == 6 and meta["n_decoder_rows"] == len(b.fetch.norm)
    for d, r in zip(b.data, ref):
        assert d.problem_id == r.problem_id and d.step_idx == r.step_idx and d.line == r.line
        assert d.line_idx == 1  # the reply line (make_rows: step 1), not the record index
        assert d.edge_index.dtype == torch.int32  # kept small; GraphClassifier casts per batch
        for k in ("x", "edge_index", "node_type", "layer_idx", "pos_idx", "anchor_index", "feat_key", "logit_probs", "y"):
            assert torch.equal(d[k], r[k].to(d[k].dtype)), k
        torch.testing.assert_close(d.edge_weight, r.edge_weight)
    keys = graph_data._unique_keys(ref)
    layer = int(keys[0, 0])
    ids = torch.from_numpy(keys[keys[:, 0] == layer, 1])
    torch.testing.assert_close(b.fetch(layer, ids), fetch(layer, ids), rtol=1e-3, atol=1e-3)
    with pytest.raises(KeyError):
        b.fetch(layer, torch.tensor([10 ** 6]))
    pca = graph_data.DecoderPCA(2).fit(b.data, b.fetch)  # the offline per-fold PCA works
    assert pca.apply(b.data[:1], b.fetch)[0].x.shape == b.data[0].x.shape
    assert set(b.cls) == {"correct", "motivated"} and set(b.split) == {"train"} and b.resid.shape == (6, N_LAYERS + 1, 4)
    sd = b.study_data(np.flatnonzero(b.cls == "motivated"))
    assert len(sd.y) == 3 and sd.y.all() and np.allclose(sd.p_final, b.p_anchor[b.cls == "motivated"])
    from torch_geometric.data import Batch

    from gnn_interp.models import GraphClassifier

    for conv in ("graphconv", "gine"):  # int32 edge_index trains as is
        m = GraphClassifier(graph_data.type_dims(meta["n_pca"]), conv, hidden=8, n_model_layers=N_LAYERS, max_pos=64)
        assert m.train()(Batch.from_data_list(b.data)).shape == (6,)
    assert meta["crv"] == "crv.npy" and "crv.npy" in meta["bytes"]
    np.testing.assert_allclose(b.crv, np.stack([fast_crv(d) for d in ref]), rtol=1e-6)  # precomputed CRV
    np.testing.assert_allclose(sd.crv, b.crv[b.cls == "motivated"])


def test_bundle_crv_is_used_not_recomputed(run, tmp_path, fetch, monkeypatch):
    from gnn_interp import baselines, hint_tasks, study

    monkeypatch.setattr(baselines, "crv_features", fast_crv)
    hint_graphs.export(run, tmp_path / "bundle", fetch, processes=1)
    sd, _ = hint_tasks.load_hint_study(tmp_path / "bundle")
    assert sd.crv.shape == (6, 3)
    got = {}
    monkeypatch.setattr(study, "crv_matrix", lambda *a, **kw: 1 / 0)
    monkeypatch.setattr(study, "run_study", lambda sd, out, methods, s, a_s, cfg, fetch, crv_X, *a, **kw:
                        got.setdefault("crv", crv_X))
    study.run_task(sd, tmp_path / "study", "motivated_vs_correct", methods=["crv"])
    assert got["crv"] is sd.crv
    (tmp_path / "bundle" / "crv.npy").unlink()  # older bundles: no CRV, the study computes it
    manifest = json.loads((tmp_path / "bundle" / "manifest.json").read_text())
    del manifest["crv"]
    (tmp_path / "bundle" / "manifest.json").write_text(json.dumps(manifest))
    assert hint_tasks.load_hint_study(tmp_path / "bundle")[0].crv is None


def test_subset_keeps_rows_and_only_their_decoder_rows(run, tmp_path, fetch, monkeypatch):
    from gnn_interp import baselines

    monkeypatch.setattr(baselines, "crv_features", fast_crv)
    hint_graphs.export(run, tmp_path / "bundle", fetch, processes=1)
    full = hint_graphs.load_bundle(tmp_path / "bundle")
    idx = hint_graphs.select_rows(full.rows, ("motivated", "correct"), n_per_class=1)
    assert sorted(full.cls[idx]) == ["correct", "motivated"]
    fixed = {full.rows[idx[0]]["row_id"]: "2 + 3 * 4"}
    meta = hint_graphs.subset(tmp_path / "bundle", tmp_path / "sub", idx, prev_lines=fixed)
    sub = hint_graphs.load_bundle(tmp_path / "sub")
    assert meta["n_graphs"] == 2 and meta["subset_of"]["n_graphs"] == 6 and meta["subset_of"]["prev_line_fixed"]
    assert sub.data[0].prev_line == "2 + 3 * 4" and sub.data[1].prev_line == full.data[idx[1]].prev_line
    for d, i in zip(sub.data, idx):
        for k in ("x", "edge_index", "edge_weight", "node_type", "feat_key", "y"):
            assert torch.equal(d[k], full.data[i][k]), k
    np.testing.assert_array_equal(sub.resid, full.resid[idx])
    np.testing.assert_array_equal(sub.crv, full.crv[idx])
    keys = graph_data._unique_keys(sub.data)
    assert len(sub.fetch.norm) == len(keys) <= len(full.fetch.norm)
    for layer in np.unique(keys[:, 0]):
        ids = torch.from_numpy(keys[keys[:, 0] == layer, 1])
        assert torch.equal(sub.fetch(layer, ids), full.fetch(layer, ids))


def test_select_rows_matches_the_first_class_level_mix():
    rows = ([{"cls": "motivated", "level": "medium", "split": "train"}] * 30 +
            [{"cls": "motivated", "level": "hard", "split": "train"}] * 10 +
            [{"cls": "natural_error", "level": lv, "split": "train"} for lv in ["easy"] * 50 + ["medium"] * 50 + ["hard"] * 5] +
            [{"cls": "natural_error", "level": "medium", "split": "test_no_hint"}] * 50)
    idx = hint_graphs.select_rows(rows, n_per_class=20)
    got = {(rows[i]["cls"], rows[i]["level"]) for i in idx}
    count = lambda c, lv: sum(rows[i]["cls"] == c and rows[i]["level"] == lv for i in idx)  # noqa: E731
    assert count("motivated", "medium") == count("natural_error", "medium") == 15
    assert count("motivated", "hard") == 5 and count("natural_error", "hard") == 5
    assert ("natural_error", "easy") not in got and all(rows[i]["split"] == "train" for i in idx)


@pytest.mark.slow
def test_export_crv_in_worker_processes(run, tmp_path, fetch):
    """The real ``crv_features`` in spawned workers gives the serial result, in order."""
    from gnn_interp import baselines

    hint_graphs.export(run, tmp_path / "bundle", fetch, processes=2)
    b = hint_graphs.load_bundle(tmp_path / "bundle")
    np.testing.assert_allclose(b.crv, np.stack([baselines.crv_features(d) for d in b.data]), equal_nan=True)


def test_pack_stores_bf16_weights_losslessly():
    rng = np.random.default_rng(0)
    g = make_layered_graph(rng)
    g.adjacency_matrix = g.adjacency_matrix.bfloat16().float()  # bf16 graphs have bf16-valued weights
    d = graph_data.graph_to_data(g, 1, torch.rand(N_LAYERS, g.n_pos), torch.arange(10) % 3, 4)
    p = hint_graphs.pack(d)
    assert p["edge_weight_raw"].dtype == torch.bfloat16 and p["edge_index"].dtype == torch.int16
    torch.testing.assert_close(hint_graphs.unpack(p).edge_weight, d.edge_weight, rtol=1e-6, atol=0)
    d.edge_weight = d.edge_weight + 1e-3 * torch.rand_like(d.edge_weight)  # not bf16-valued: kept fp32
    assert hint_graphs.pack(d)["edge_weight_raw"].dtype == torch.float32


def test_from_study_writes_a_bundle_of_the_error_study(tmp_path, fetch):
    from gnn_interp import study
    from tests.test_study import make_study

    sd = make_study(n_problems=12)
    for d in sd.data:
        d.anchor, d.kind = "final", "compute"
    sd.crv = np.arange(len(sd.y) * 2, dtype=float).reshape(-1, 2)
    rows = study.balanced_rows(sd)
    flag = np.isin(np.arange(len(sd.y)), rows)
    meta = hint_graphs.from_study(sd, tmp_path / "b", fetch, rows, {"thresholds": [0.8, 0.98]}, {"balanced": flag})
    b = hint_graphs.load_bundle(tmp_path / "b")
    assert all(r["balanced"] is True for r in b.rows)
    assert meta["n_graphs"] == len(rows) == len(b.data) and meta["n_pca"] == study.N_PCA
    np.testing.assert_array_equal(b.y, sd.y[rows])
    assert list(b.cls) == ["incorrect" if v else "correct" for v in sd.y[rows]]
    np.testing.assert_array_equal(b.groups, sd.groups[rows])
    np.testing.assert_array_equal(b.level, sd.level[rows])
    np.testing.assert_allclose(b.p_anchor, sd.p_final[rows])
    np.testing.assert_allclose(b.p_min, sd.p_min[rows])
    np.testing.assert_array_equal(b.resid, sd.resid[rows])
    np.testing.assert_array_equal(b.crv, sd.crv[rows])
    for d, i in zip(b.data, rows):
        r = sd.data[i]
        assert d.line == r.line and d.prev_line == r.prev_line and d.line_idx == r.step_idx
        for k in ("x", "node_type", "layer_idx", "pos_idx", "feat_key", "y"):
            assert torch.equal(d[k], r[k].to(d[k].dtype)), k
        torch.testing.assert_close(d.edge_weight, r.edge_weight)
    keys = graph_data._unique_keys(b.data)
    layer = int(keys[0, 0])
    ids = torch.from_numpy(keys[keys[:, 0] == layer, 1])
    torch.testing.assert_close(b.fetch(layer, ids), fetch(layer, ids), rtol=1e-3, atol=1e-3)
