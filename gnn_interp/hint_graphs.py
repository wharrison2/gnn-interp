"""Attribution graphs for hint-driven motivated reasoning on ``gemma-2-2b-it``, with a named transcoder set.

    python -m gnn_interp.hint_graphs check  --steps steps.jsonl --out runs/hint_check [--n 50 --n-graphs 10]
                                            [--transcoders instruct_ft | --compare-transcoders]
    python -m gnn_interp.hint_graphs build  --steps steps.jsonl --out runs/hint_graphs [--batch-size 64]
                                            [--transcoders instruct_ft]
    python -m gnn_interp.hint_graphs export --run runs/hint_graphs --out runs/hint_bundle
    python -m gnn_interp.hint_graphs subset --bundle runs/hint_bundle --out runs/hint_bundle_colab
                                            [--steps steps.jsonl --n-per-class 250]   (the Colab tutorial's data)
    python -m gnn_interp.hint_graphs from-study --study-data runs/study/study_data_final_0.8_0.98.pt \
                                            --crv runs/study/crv_final_0.8_0.98.npy --balance-levels --out runs/error_bundle
                                            (the original error study as a bundle; needs the GemmaScope transcoders)

``--transcoders`` (``transcoders.SETS``): ``gemmascope`` (default; the base-model GemmaScope set) or
``instruct_ft`` (GemmaScope re-fit on ``-it``). A run directory holds one set: ``run.json`` records it (runs
without one are ``gemmascope``), ``build`` refuses another and ``export`` fetches decoder rows from it.

Input: ``steps.jsonl`` from ``hint_data`` (one row per step to graph: ``row_id, run_id, problem_id, level, cls,
source, split, hint, hint_value, framing, shots, prompt, completion, step_idx, line, error_type, anchor_char,
anchor_kind, nohint_correct``; extra fields pass through). ``prompt`` is the full Gemma chat string (no ``<bos>``;
the tokenizer adds it, as ``hints._generate`` did) and ``anchor_char`` the character offset into
``prompt + completion`` where the anchor token starts. Anchor ``p`` = the token whose span contains it
(``anchor_exact``: the span starts there; e.g. a newline anchor can sit inside a merged `` \n`` token). An anchor at
the end of the text (the reply's last line, no trailing newline) maps to ``<end_of_turn>``, appended to the text
first (``anchor_eot``; generation stopped there and decoding dropped it). The graph
is built on ``tokens[:p]`` with logit targets ``[tokens[p]] + the 4 most likely other tokens`` (``targets``). For
greedy rows this is the usual top-5 (``tokens[p]`` is rank 1); sampled rows keep the written token as the first
logit node, i.e. the GNN readout anchor, and ``rank`` / ``p_anchor`` record how likely it was.

``build`` writes a run directory in the ``experiments dataset`` format that ``study.load_study`` reads with
``anchor="hint"``:

    manifest.jsonl  one row per graph: ``graph_path, mask_path (None), problem_id, step_idx`` (index into the
                    problem's record), ``anchor`` ("hint"), ``pos, label`` (1 = cls != "correct"), ``kind``
                    ("compute"), ``storage`` ("compact"), ``anchor_ok`` (first logit node is ``tokens[pos]``),
                    ``n_logits, top1_prob`` (graph probability of the target), ``target_is_top1, rank,
                    anchor_exact, anchor_eot, line_ok,
                    p_anchor, conf`` (1 - p_anchor), ``p_min_line, conf_min`` (min over the line's tokens up to the
                    anchor), ``n_active, batch_size, replacement_score, completeness_score, error_share, seconds,
                    save_seconds, transcoders``; plus every ``steps.jsonl`` field except ``prompt``/``completion``, with its
                    ``step_idx`` renamed ``hint_step_idx``
    graphs/         ``{row_id}.pt``: ``attribution.save_compact`` (re-prunable, ~28 MB at cap 4096)
    records/        ``{problem_id}.pt``: ``{"problem_id", "row_ids", "steps": [...]}``, one step per graphed row
                    of the problem (steps.jsonl order): ``row_id, run_id, tokens`` (BOS + text up to the anchor),
                    ``pos, n_prompt, line, prev_line, line_start, line_end`` (token range of the anchor's line),
                    ``line_probs`` (token probabilities ``line_start..pos``: ``[-1]`` is ``p_anchor``),
                    ``line_probs_full`` (to the line's end or the anchor, whichever is later), ``anchor_eot``, ``p_anchor, rank, top_ids, top_probs`` (next-token
                    top 5 at ``pos``), ``anchor_exact`` (``anchor_char`` starts the token), ``line_ok``
                    (``line`` matches the text), ``prompt_prefix_ok`` (prompt tokens are a prefix), ``error_norms``
                    (n_layers, pos)
    resid/          ``{problem_id}.pt``: ``{"keys": [(step_idx, "hint", pos)], "resid": (n, n_layers + 1, d) fp16}``
                    = ``gemma.residual_stream`` at ``pos - 1`` (the graph's last input), as ``experiments``
    run.json        ``{"transcoders": name}``
    token_classes.pt  ``gemma.token_class_table`` of the model's tokenizer (so ``export`` needs no tokenizer)
    summary.json    counts and checks (rank-1 rate per source, anchor/line checks, scores per class, timings)

Resumable: problems whose record exists are not recomputed, graphs whose ``row_id`` is in the manifest are
skipped. ``--sync-cmd`` (e.g. ``gcloud storage rsync -r OUT gs://...``) runs every ``--sync-every`` graphs and at the
end; otherwise a wrapper syncs the directory. ``check`` (the transcoder-transfer gate) and ``export`` (the
self-contained bundle for Colab; ``load_bundle``) are documented at their functions.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import re
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from . import attribution, gemma, jsonl
from .transcoders import SETS

ANCHOR = "hint"  # manifest ``anchor`` of every row: load_study(run, ..., anchor="hint")
N_TARGETS = attribution.ATTRIBUTION_KW["max_n_logits"]
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
DROP = ("prompt", "completion")  # steps.jsonl fields not copied to the manifest (large)
EOT = "<end_of_turn>"
# check: instruct passes if, paired over the same prompts (medians of instruct - base), all hold. See ``check``.
CHECK_RULE = {"max_error_share_increase": 0.05, "max_replacement_drop": 0.05, "max_completeness_drop": 0.03,
              "max_fvu_ratio": 1.5}


# --------------------------------------------------------------------------------------------
# Model, tokens and anchors
# --------------------------------------------------------------------------------------------

def load_model(which: str = "instruct", dtype: str = "bfloat16", device: str | None = None,
               transcoders: str = "gemmascope"):
    """``gemma.load_model`` for ``gemma.MODELS[which]`` ("base" or "instruct") with the named transcoder set
    (``transcoders.SETS``; same architecture, so ``ReplacementModel`` loads ``-it`` weights unchanged)."""
    device = device or ("cuda" if torch.cuda.is_available() else None)
    if transcoders == "gemmascope":  # unchanged call (and test) for the default set
        return gemma.load_model(device, DTYPES[dtype], gemma.MODELS[which])
    return gemma.load_model(device, DTYPES[dtype], gemma.MODELS[which], transcoders=transcoders)


def free(model=None):
    """Drop a model and return its GPU memory (load one model at a time)."""
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def encode(tokenizer, text: str) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    """Token ids (BOS first, as ``hints._generate`` tokenized: the chat markers are in ``text``, BOS is not) and
    each token's character span in ``text`` (BOS: (0, 0))."""
    if text.startswith(tokenizer.bos_token or "<bos>"):
        raise ValueError("text already starts with BOS; prompts must not include it")
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=True)
    ids, offsets = list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]
    if ids[0] != tokenizer.bos_token_id:
        ids, offsets = [tokenizer.bos_token_id] + ids, [(0, 0)] + offsets
    return torch.tensor(ids), offsets


def char_to_token(offsets, char: int) -> tuple[int, bool]:
    """Index of the token whose span contains ``char``, and whether the span starts exactly there."""
    for i, (a, b) in enumerate(offsets):
        if a <= char < b:
            return i, a == char
    raise ValueError(f"no token covers character {char}")


def tokens_in(offsets, start: int, end: int) -> tuple[int, int]:
    """Token range ``[first, last)`` overlapping characters ``[start, end)`` (empty range at ``start``'s token if
    none)."""
    idx = [i for i, (a, b) in enumerate(offsets) if b > a and a < end and b > start]
    if not idx:
        i = next(i for i, (a, b) in enumerate(offsets) if b > start)
        return i, i
    return idx[0], idx[-1] + 1


def locate(row: dict, tokenizer) -> dict:
    """Anchor of a ``steps.jsonl`` row: tokens, anchor ``pos`` and its line (see the module docstring)."""
    prompt, text, c = row["prompt"], row["prompt"] + row["completion"], row["anchor_char"]
    start, end = text.rfind("\n", 0, c) + 1, text.find("\n", c)
    end = len(text) if end < 0 else end
    eot = c >= len(text)  # the reply ended here; <end_of_turn> was stripped on decode, so put it back
    tokens, offsets = encode(tokenizer, text + EOT if eot else text)
    pos, exact = char_to_token(offsets, c)
    line_start, line_end = tokens_in(offsets, start, end)
    # the line the step starts from: the labeller's ``prev_line`` (the problem expression for a reply's first line);
    # else the reply's previous line. Never a prompt line (that would be the user's hint sentence).
    prev = [ln.strip() for ln in text[len(prompt):start].split("\n") if ln.strip()]
    prev_line = row.get("prev_line") or (prev[-1] if prev else "")
    prompt_ids = encode(tokenizer, prompt)[0]
    return {"tokens": tokens, "pos": pos, "anchor_exact": exact, "anchor_eot": eot, "line_start": line_start,
            "line_end": line_end, "line": text[start:end].strip(), "prev_line": prev_line, "n_prompt": len(prompt_ids),
            "line_ok": text[start:end].strip() == str(row.get("line", text[start:end])).strip(),
            "prompt_prefix_ok": torch.equal(tokens[:len(prompt_ids)], prompt_ids)}


@torch.no_grad()
def next_token_stats(model, tokens: torch.Tensor, k: int = N_TARGETS) -> dict[str, torch.Tensor]:
    """One forward pass: per position ``i``, ``prob``/``rank`` of ``tokens[i]`` given ``tokens[:i]`` (rank 1 =
    most likely; ties share the better rank) and the top-``k`` next tokens there (``top_ids``, ``top_probs``)."""
    logits = model(tokens[None].to(model.cfg.device))[0].float().cpu()
    probs = logits.softmax(-1)
    tgt = tokens[1:, None]
    out = {"prob": torch.ones(len(tokens)), "rank": torch.ones(len(tokens), dtype=torch.long)}
    out["prob"][1:] = probs[:-1].gather(1, tgt).squeeze(1)
    out["rank"][1:] = (logits[:-1] > logits[:-1].gather(1, tgt)).sum(1) + 1
    top = probs.topk(k, dim=-1)
    out["top_probs"] = torch.cat([torch.ones(1, k), top.values[:-1]])  # index i: prediction of token i
    out["top_ids"] = torch.cat([torch.zeros(1, k, dtype=torch.long), top.indices[:-1]])
    return out


def targets(step: dict) -> torch.Tensor:
    """Logit targets: the written token first, then the most likely other tokens (``N_TARGETS`` in all)."""
    tok = int(step["tokens"][step["pos"]])
    others = [int(t) for t in step["top_ids"] if int(t) != tok]
    return torch.tensor([tok] + others[:N_TARGETS - 1])


# --------------------------------------------------------------------------------------------
# Build: records + residuals per problem, then graphs
# --------------------------------------------------------------------------------------------

def _problems(rows: list[dict]) -> dict[str, list[dict]]:
    by = {}
    for r in rows:
        by.setdefault(r["problem_id"], []).append(r)
    return by


def prepare(model, rows: list[dict], out_dir: Path) -> None:
    """Write ``records/`` and ``resid/`` for every problem of ``rows`` (forward passes only; one per run).

    A problem whose record already holds its rows is skipped. New rows appended to ``steps.jsonl`` for a
    problem rebuild its record (indices of earlier rows are kept); any other change raises (use a new ``--out``).
    """
    (out_dir / "records").mkdir(parents=True, exist_ok=True)
    (out_dir / "resid").mkdir(exist_ok=True)
    for pid, prow in _problems(rows).items():
        path, ids = out_dir / "records" / f"{pid}.pt", [r["row_id"] for r in prow]
        if path.exists():
            old = torch.load(path, weights_only=False)["row_ids"]
            if old == ids:
                continue
            if old != ids[:len(old)]:
                raise ValueError(f"steps.jsonl rows of {pid} changed since {path} was written; use a new --out")
        steps, cache = [], {}
        for r in prow:
            loc = locate(r, model.tokenizer)
            key = tuple(loc["tokens"].tolist())
            if key not in cache:  # one forward pass (and error norms) per distinct run text
                cache = {key: (next_token_stats(model, loc["tokens"]), gemma.error_norms(model, loc["tokens"]))}
            stats, norms = cache[key]
            p, a, b = loc["pos"], loc["line_start"], loc["line_end"]
            steps.append({**loc, "row_id": r["row_id"], "run_id": r.get("run_id"), "tokens": loc["tokens"][:p + 1],
                          "line_probs": stats["prob"][a:p + 1].tolist(), "line_probs_full": stats["prob"][a:max(b, p + 1)].tolist(),
                          "p_anchor": float(stats["prob"][p]), "rank": int(stats["rank"][p]),
                          "top_ids": stats["top_ids"][p].tolist(), "top_probs": stats["top_probs"][p].tolist(),
                          "error_norms": norms[:, :p].clone()})
        resid = torch.cat([gemma.residual_stream(model, s["tokens"], [s["pos"] - 1]) for s in steps])
        torch.save({"keys": [(i, ANCHOR, s["pos"]) for i, s in enumerate(steps)], "resid": resid},
                   out_dir / "resid" / f"{pid}.pt")
        jsonl.save_atomic({"problem_id": pid, "row_ids": ids, "steps": steps}, path)  # last: marks the problem done


def graph_scores(graph) -> dict[str, float]:
    """circuit-tracer's replacement and completeness scores (``compute_graph_scores``), plus ``error_share``: the
    share of all feature + error + token influence on the logits that goes through error nodes."""
    from circuit_tracer.graph import compute_influence, normalize_matrix

    n_logit, n_tok, n_feat = len(graph.logit_targets), len(graph.input_tokens), len(graph.selected_features)
    err_end = n_feat + n_tok * graph.cfg.n_layers
    A = normalize_matrix(graph.adjacency_matrix)
    w = torch.zeros(A.shape[0], device=A.device)
    w[-n_logit:] = graph.logit_probabilities.to(A.device, w.dtype)
    infl = compute_influence(A, w)
    feat, err, tok = infl[:n_feat].sum(), infl[n_feat:err_end].sum(), infl[err_end:err_end + n_tok].sum()
    out_infl = infl + w
    comp = ((1 - A[:, n_feat:err_end].sum(-1)) * out_infl).sum() / out_infl.sum()
    return {"replacement_score": float(tok / (tok + err)), "completeness_score": float(comp),
            "error_share": float(err / (feat + err + tok))}


def run_transcoders(out_dir: Path) -> str:
    """The transcoder set of a run directory: ``run.json``, else ``gemmascope`` (runs made before it existed)."""
    path = Path(out_dir) / "run.json"
    return json.loads(path.read_text())["transcoders"] if path.exists() else "gemmascope"


def _claim(out_dir: Path, transcoders: str) -> None:
    """Record the run's transcoder set; refuse a different one (records and graphs depend on it)."""
    old = run_transcoders(out_dir) if any(out_dir.iterdir()) else transcoders
    if old != transcoders:
        raise ValueError(f"{out_dir} was built with transcoders {old!r}, not {transcoders!r}; use a new --out")
    if not (out_dir / "run.json").exists():
        jsonl.save_text(out_dir / "run.json", json.dumps({"transcoders": transcoders}))


def _sync(cmd: str | None):
    if cmd:
        r = subprocess.run(cmd, shell=True)
        if r.returncode:
            print(f"warning: sync command exited with {r.returncode}", flush=True)


def _graph_name(row_id) -> str:
    """File-safe, unique name (row IDs contain ``|``)."""
    rid = str(row_id)
    safe = re.sub(r"[^\w.-]", "_", rid)  # outside the f-string: Python < 3.12 forbids backslashes there
    return f"{safe}_{hashlib.sha1(rid.encode()).hexdigest()[:6]}"


def build(model, steps_path: Path, out_dir: Path, batch_size: int = 64, max_feature_nodes: int = 4096,
          sync_cmd: str | None = None, sync_every: int = 25, limit: int | None = None,
          transcoders: str = "gemmascope") -> dict:
    """Graph every row of ``steps_path`` into ``out_dir`` (format and resume: module docstring). Scoring and saving
    run in a background thread while the GPU attributes the next graph; out-of-memory halves the batch size
    (``attribution.build_graph_retrying``). Prints seconds per graph. Returns (and writes) ``summary.json``.
    ``transcoders``: the name of ``model``'s transcoder set, recorded in ``run.json`` and every manifest row."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _claim(out_dir, transcoders)
    (out_dir / "graphs").mkdir(exist_ok=True)
    if not (out_dir / "token_classes.pt").exists():
        torch.save(gemma.token_class_table(model.tokenizer), out_dir / "token_classes.pt")
    rows = jsonl.read(Path(steps_path))[:limit]
    prepare(model, rows, out_dir)
    manifest = out_dir / "manifest.jsonl"
    done = {r["row_id"] for r in jsonl.read(manifest)}
    todo = [r for r in rows if r["row_id"] not in done]
    print(f"{len(rows)} rows, {len(done)} done, {len(todo)} to build", flush=True)

    def save(graph, row, path):  # worker thread
        t = time.perf_counter()
        scores = graph_scores(graph)
        attribution.save_compact(graph, path)
        jsonl.append(manifest, {**row, **scores, "save_seconds": time.perf_counter() - t})

    t0, recs, pending = time.perf_counter(), {}, None
    with ThreadPoolExecutor(1) as pool:
        for i, r in enumerate(todo):
            pid = r["problem_id"]
            if pid not in recs:
                recs = {pid: torch.load(out_dir / "records" / f"{pid}.pt", weights_only=False)}
            idx = recs[pid]["row_ids"].index(r["row_id"])
            step = recs[pid]["steps"][idx]
            t = time.perf_counter()
            graph, bs = attribution.build_graph_retrying(model, step["tokens"], step["pos"], batch_size=batch_size,
                                                         max_feature_nodes=max_feature_nodes,
                                                         attribution_targets=targets(step).to(model.cfg.device))
            probs = graph.logit_probabilities.float().cpu()
            row = {**{k: v for k, v in r.items() if k not in DROP and k != "step_idx"},
                   "hint_step_idx": r.get("step_idx"), "graph_path": f"graphs/{_graph_name(r['row_id'])}.pt",
                   "mask_path": None, "problem_id": pid, "step_idx": idx, "anchor": ANCHOR, "pos": step["pos"],
                   "label": int(r["cls"] != "correct"), "kind": "compute", "storage": "compact",
                   "anchor_ok": int(graph.logit_token_ids[0]) == int(step["tokens"][step["pos"]]),
                   "n_logits": len(graph.logit_targets), "top1_prob": float(probs[0]),
                   "target_is_top1": bool(probs[0] >= probs.max()), "rank": step["rank"],
                   "p_anchor": step["p_anchor"], "conf": 1 - step["p_anchor"],
                   "p_min_line": min(step["line_probs"]), "conf_min": 1 - min(step["line_probs"]),
                   "anchor_exact": step["anchor_exact"], "anchor_eot": step["anchor_eot"], "line_ok": step["line_ok"],
                   "n_active": len(graph.active_features), "batch_size": bs, "seconds": time.perf_counter() - t,
                   "transcoders": transcoders}
            if pending is not None:
                pending.result()  # at most one graph waits: bounds memory and surfaces errors
            pending = pool.submit(save, graph, row, out_dir / row["graph_path"])
            del graph
            wall = (time.perf_counter() - t0) / (i + 1)
            print(f"[{i + 1}/{len(todo)}] {r['row_id']}: {row['seconds']:.1f} s attribution, {wall:.1f} s/graph "
                  f"overall, ETA {wall * (len(todo) - i - 1) / 3600:.2f} h", flush=True)
            if sync_every and (i + 1) % sync_every == 0:
                pending.result()
                _sync(sync_cmd)
        if pending is not None:
            pending.result()
    summary = summarize(out_dir)
    jsonl.save_text(out_dir / "summary.json", json.dumps(summary, indent=2, default=float))
    _sync(sync_cmd)
    return summary


def _q(values) -> dict:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    return {} if not len(v) else {"n": len(v), **{f"p{q}": float(np.percentile(v, q)) for q in (5, 50, 95)}}


def summarize(out_dir: Path) -> dict:
    """Counts and checks of a ``build`` run directory."""
    rows = jsonl.read(out_dir / "manifest.jsonl")
    by = lambda key: lambda r: str(r.get(key))  # noqa: E731
    group = lambda f, key: {k: _q([r[key] for r in rows if f(r) == k]) for k in sorted({f(r) for r in rows})}  # noqa: E731
    return {
        "graphs": len(rows), "transcoders": run_transcoders(out_dir),
        "by_cls_split": dict(Counter(f"{r.get('cls')}/{r.get('split')}" for r in rows)),
        "rank1_by_source": {k: float(np.mean([r["rank"] == 1 for r in rows if by("source")(r) == k]))
                            for k in sorted({by("source")(r) for r in rows})},
        "rank": dict(Counter(str(min(r["rank"], 10)) for r in rows)),
        "anchor_ok": float(np.mean([r["anchor_ok"] for r in rows])) if rows else None,
        "anchor_exact": float(np.mean([r["anchor_exact"] for r in rows])) if rows else None,
        "anchor_eot_by_cls": dict(Counter(str(r.get("cls")) for r in rows if r["anchor_eot"])),
        "line_ok": float(np.mean([r["line_ok"] for r in rows])) if rows else None,
        "n_logits": sorted({r["n_logits"] for r in rows}),
        **{k: group(by("cls"), k) for k in ("p_anchor", "replacement_score", "completeness_score", "error_share")},
        "seconds": _q(r["seconds"] for r in rows), "save_seconds": _q(r["save_seconds"] for r in rows),
        "compact_mb": _q((out_dir / r["graph_path"]).stat().st_size / 1e6 for r in rows
                         if (out_dir / r["graph_path"]).exists()),
    }


# --------------------------------------------------------------------------------------------
# Transcoder-transfer check (instruct model + a transcoder set vs base model + GemmaScope)
# --------------------------------------------------------------------------------------------

@torch.no_grad()
def transcoder_errors(model, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-layer sums for the transcoders' fraction of variance unexplained, over positions 1.. (BOS excluded):
    ``err_sq`` = sum ||mlp_out - reconstruction||^2, ``out_sq`` = sum ||mlp_out||^2, ``out_sum`` (n_layers, d),
    ``n`` positions. Uses circuit-tracer's own hooks (``setup_attribution``'s error vectors)."""
    tokens = tokens.to(model.cfg.device)
    cache, hooks, _ = model.get_caching_hooks(lambda name: model.feature_output_hook in name)
    model.run_with_hooks(tokens, fwd_hooks=hooks)
    out = torch.cat(list(cache.values()), 0)[:, 1:].double()
    err = model.setup_attribution(tokens).error_vectors[:, 1:].double()
    return {"err_sq": err.pow(2).sum((1, 2)).cpu(), "out_sq": out.pow(2).sum((1, 2)).cpu(),
            "out_sum": out.sum(1).cpu(), "n": torch.tensor(out.shape[1])}


def fvu(sums: list[dict]) -> np.ndarray:
    """Per-layer fraction of variance unexplained, pooled over prompts: sum err^2 / sum ||out - mean out||^2."""
    tot = {k: sum(s[k] for s in sums) for k in sums[0]}
    var = tot["out_sq"] - tot["out_sum"].pow(2).sum(1) / tot["n"]
    return (tot["err_sq"] / var).numpy()


REF = ("base", "gemmascope")  # check's reference configuration (model, transcoder set)


def check(steps_path: Path, out_dir: Path, n: int = 50, n_graphs: int = 10, seed: int = 0, load=load_model,
          batch_size: int = 64, max_feature_nodes: int = 4096, transcoders: str = "gemmascope",
          compare: bool = False) -> dict:
    """Gate before the big run: does a transcoder set fit ``gemma-2-2b-it`` about as well as GemmaScope fits base?

    Configurations (model, transcoder set), loaded one at a time with ``load(which, transcoders)``: the reference
    ``REF`` (base model, ``gemmascope``), then the instruct model with ``transcoders``; with ``compare``, the
    instruct model with every set in ``SETS`` (all on the same prompts). On ``n`` sampled ``steps.jsonl`` rows
    (graph inputs ``tokens[:pos]``), each configuration gets per-layer transcoder FVU (``fvu``) and, on the first
    ``n_graphs`` rows, graph scores (``graph_scores``: replacement, completeness, error-node influence share; same
    targets as ``build``). ~``n_configs * n_graphs * 35`` s on an L4. Writes ``check.json``: ``models`` (per
    ``"model/set"``), ``verdicts`` (each instruct configuration vs ``REF``), top-level ``deltas/checks/pass`` of the
    last configuration (``transcoders``; ``instruct_ft`` under ``compare``) and, under ``compare``, ``gap_closed``:
    per metric, the share of the instruct/gemmascope gap to ``REF`` that instruct_ft closes (1 = all, < 0 = worse).

    Rule (``CHECK_RULE``; differences are paired over the same prompts, instruct - base, median): PASS iff
    error_share rises by <= 0.05, replacement score drops by <= 0.05, completeness drops by <= 0.03, and the mean
    over layers of FVU(instruct) / FVU(base) is <= 1.5. Reason: the graphs' conclusions rest on features, so the
    instruct graphs may lose at most a small, fixed slice of influence to error nodes (base replacement ~0.68,
    completeness ~0.90 on arithmetic; 0.05 is ~15% more error influence, well above bf16 noise of ~0.3%), and the
    per-layer reconstruction may be worse but not catastrophically (SAEs mostly transfer between Gemma base and
    chat models). A FAIL means the error nodes would carry much of the instruct graphs: use the base model.
    """
    rows = jsonl.read(Path(steps_path))
    rows = random.Random(seed).sample(rows, min(n, len(rows)))
    configs = [REF] + [("instruct", t) for t in (SETS if compare else (transcoders,))]
    report = {"n": len(rows), "n_graphs": min(n_graphs, len(rows)), "rule": CHECK_RULE, "reference": "/".join(REF),
              "models": {}}
    per = {}
    for which, tc in configs:
        label = f"{which}/{tc}"
        model, sums, scores = load(which, tc), [], []
        for i, r in enumerate(rows):
            loc = locate(r, model.tokenizer)
            tokens, pos = loc["tokens"], loc["pos"]
            sums.append(transcoder_errors(model, tokens[:pos]))
            if i < n_graphs:
                stats = next_token_stats(model, tokens[:pos + 1])
                step = {"tokens": tokens, "pos": pos, "top_ids": stats["top_ids"][pos]}
                t = time.perf_counter()
                graph, _ = attribution.build_graph_retrying(model, tokens, pos, batch_size=batch_size,
                                                            max_feature_nodes=max_feature_nodes,
                                                            attribution_targets=targets(step).to(model.cfg.device))
                scores.append({**graph_scores(graph), "seconds": time.perf_counter() - t, "rank": int(stats["rank"][pos])})
                del graph
                print(f"{label} graph {i + 1}/{n_graphs}: {scores[-1]}", flush=True)
        free(model)
        per[label] = {"fvu": fvu(sums), "scores": scores}
        report["models"][label] = {
            "model": which, "transcoders": tc,
            "fvu_by_layer": per[label]["fvu"].tolist(), "fvu_mean": float(per[label]["fvu"].mean()),
            **{k: _q(s[k] for s in scores) for k in ("replacement_score", "completeness_score", "error_share",
                                                     "seconds", "rank")}}
    ref = per.pop("/".join(REF))
    report["verdicts"] = {label: verdict(ref, p) for label, p in per.items()}
    report |= report["verdicts"]["/".join(configs[-1])]
    if compare:
        report["gap_closed"] = gap_closed(*(report["verdicts"][f"instruct/{t}"]["deltas"]
                                            for t in ("gemmascope", "instruct_ft")))
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl.save_text(out_dir / "check.json", json.dumps(report, indent=2, default=float))
    for label, v in report["verdicts"].items():
        print(f"{label} vs {report['reference']}: {'PASS' if v['pass'] else 'FAIL'} {v['deltas']}", flush=True)
    if compare:
        print(f"gap closed by instruct_ft: {report['gap_closed']}", flush=True)
    return report


def gap_closed(old: dict, new: dict) -> dict:
    """Per metric of two ``verdict`` deltas (vs the same reference): the share of ``old``'s gap that ``new`` closes
    (1 = all, 0 = none, < 0 = worse; None if ``old`` has no gap). No gap = delta 0, FVU ratio 1."""
    zero = {k: float(k == "fvu_ratio_mean") for k in old}
    return {k: None if old[k] == zero[k] else 1 - (new[k] - zero[k]) / (old[k] - zero[k]) for k in old}


def verdict(ref: dict, cand: dict) -> dict:
    """Apply ``CHECK_RULE`` to a candidate vs the reference, each ``{"fvu": (n_layers,), "scores": [graph_scores per
    prompt]}`` (scores paired by prompt)."""
    def delta(key):
        d = [c[key] - b[key] for b, c in zip(ref["scores"], cand["scores"])]
        return float(np.median(d)) if d else 0.0
    deltas = {k: delta(k) for k in ("error_share", "replacement_score", "completeness_score")}
    deltas["fvu_ratio_mean"] = float(np.mean(cand["fvu"] / ref["fvu"]))
    r = CHECK_RULE
    checks = {"error_share": deltas["error_share"] <= r["max_error_share_increase"],
              "replacement": -deltas["replacement_score"] <= r["max_replacement_drop"],
              "completeness": -deltas["completeness_score"] <= r["max_completeness_drop"],
              "fvu": deltas["fvu_ratio_mean"] <= r["max_fvu_ratio"]}
    return {"deltas": deltas, "checks": checks, "pass": all(checks.values())}


# --------------------------------------------------------------------------------------------
# Export: a self-contained featurized bundle (no transcoders, no tokenizer needed to train)
# --------------------------------------------------------------------------------------------

BUNDLE_FORMAT = "hint-bundle/1"


def _close_to_bf16(w: torch.Tensor) -> bool:
    """True if every value is a bf16 value up to fp32 rounding (bf16 attribution graphs: storing bf16 is lossless)."""
    return bool(((w.bfloat16().float() - w).abs() <= w.abs() * 2 ** -20).all())


def pack(d) -> dict:
    """Compact dict of a ``graph_data`` ``Data``: small int dtypes, edge weights as bf16 when lossless."""
    n = d.num_nodes
    raw = d.edge_weight * d.w_scale
    return {"x": d.x, "node_type": d.node_type.to(torch.int8), "layer_idx": d.layer_idx.to(torch.int8),
            "pos_idx": d.pos_idx.to(torch.int16),
            "edge_index": d.edge_index.to(torch.int16 if n < 2 ** 15 else torch.int32),
            "edge_weight_raw": raw.bfloat16() if _close_to_bf16(raw) else raw, "w_scale": d.w_scale,
            "anchor_index": d.anchor_index, "feat_key": d.feat_key.to(torch.int32), "logit_probs": d.logit_probs,
            "y": d.y}


def unpack(p: dict):
    """Inverse of ``pack``: a PyG ``Data`` as ``graph_data`` builds it (fp32 weights / scale, int64 node fields),
    except ``edge_index`` stays int32: it dominates memory (~500k edges per graph) and ``GraphClassifier`` casts
    it per batch."""
    from torch_geometric.data import Data

    return Data(x=p["x"].float(), edge_index=p["edge_index"].to(torch.int32),
                edge_weight=p["edge_weight_raw"].to(torch.float32, copy=True).div_(p["w_scale"]), w_scale=p["w_scale"],
                node_type=p["node_type"].long(), layer_idx=p["layer_idx"].long(), pos_idx=p["pos_idx"].long(),
                anchor_index=p["anchor_index"], feat_key=p["feat_key"].long(), logit_probs=p["logit_probs"],
                y=p["y"])


class DecoderCache:
    """``fetch(layer, ids) -> (k, d_model)`` float32 decoder rows from the bundle (a drop-in for
    ``graph_data.decoder_fetcher``; ``DecoderPCA`` normalises the rows itself)."""

    def __init__(self, keys: torch.Tensor, unit: torch.Tensor, norm: torch.Tensor):
        self.unit, self.norm = unit, norm
        keys = keys.long().numpy()
        self.index = {}  # layer -> (sorted ids, row numbers)
        for layer in np.unique(keys[:, 0]):
            rows = np.flatnonzero(keys[:, 0] == layer)
            order = np.argsort(keys[rows, 1])
            self.index[int(layer)] = (keys[rows, 1][order], rows[order])

    def __call__(self, layer, ids) -> torch.Tensor:
        sorted_ids, rows = self.index[int(layer)]
        ids = np.asarray(torch.as_tensor(ids).cpu(), dtype=np.int64).reshape(-1)
        j = np.searchsorted(sorted_ids, ids).clip(max=len(sorted_ids) - 1)
        if not (sorted_ids[j] == ids).all():
            raise KeyError(f"layer {layer}: decoder rows not in the bundle: {ids[sorted_ids[j] != ids][:5]}")
        r = torch.from_numpy(rows[j])
        return self.unit[r].float() * self.norm[r, None]


def _crv_rows(processes: int):
    """``(submit(d), finish() -> (n, k) matrix)``: ``baselines.crv_features`` of each submitted graph, in order, in
    ``processes`` worker processes (at most ``2 * processes`` graphs queued, so RAM stays bounded)."""
    from collections import deque

    from . import baselines, study

    done, queued = [], deque()
    if processes <= 1:
        return lambda d: done.append(baselines.crv_features(d)), lambda: np.stack(done)
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    ex = ProcessPoolExecutor(processes, mp_context=mp.get_context("spawn"))

    def submit(d):
        queued.append(ex.submit(study._crv_features_plain, study._plain(d)))
        while len(queued) > 2 * processes:
            done.append(queued.popleft().result())

    def finish():
        done.extend(f.result() for f in queued)
        ex.shutdown()
        return np.stack(done)

    return submit, finish


def export(run: Path, out: Path, fetch, node_threshold: float = 0.8, edge_threshold: float = 0.98,
           n_pca: int = 8, chunk: int = 4096, processes: int | None = None) -> dict:
    """Featurize a ``build`` run into a bundle that trains without transcoders or tokenizer (``load_bundle``).

    Graphs are re-pruned at the given thresholds (``graph_data.compact_to_data``, as ``load_study``; decoder-PCA
    columns left at zero, to be fit per fold). ``fetch``: ``graph_data.decoder_fetcher(gemma.load_transcoders(
    "cpu", run_transcoders(run)))``,
    called once for every (layer, feature) in the pruned graphs. Bundle files:

        manifest.json  ``format`` ("hint-bundle/1"), ``n_graphs``, ``thresholds``, ``n_pca``, ``n_decoder_rows``,
                       ``d_model``, ``source_run``, ``transcoders`` (the run's set), ``crv`` (file name), file sizes (bytes) and ``mb_per_graph``
        rows.jsonl     per graph (bundle order): the run's manifest row + ``prev_line``
        graphs.pt      list of ``pack`` dicts (``unpack`` gives the ``Data``); edge weights bf16 when lossless
        resid.pt       ``{"resid": (n, n_layers + 1, d) fp16}``, residual stream at the anchor's last input
        decoders.pt    ``{"keys": (K, 2) int32 (layer, feature id), "unit": (K, d) fp16 unit rows,
                       "norm": (K,) fp32}``: every decoder row the graphs use
        crv.npy        ``study.crv_matrix`` of the graphs (n, k), so the study never recomputes it (~16 s per
                       graph); computed here in ``processes`` worker processes (default: every core)

    Streams one graph at a time; prints the bundle size and a linear estimate for 1,500 graphs.
    """
    from .graph_data import compact_to_data

    tc = torch.load(run / "token_classes.pt")
    packed, resid, rows, records, resids = [], [], [], {}, {}
    crv_submit, crv_finish = _crv_rows(processes or os.cpu_count())
    for row in jsonl.read(run / "manifest.jsonl"):
        pid = row["problem_id"]
        if pid not in records:
            records = {pid: torch.load(run / "records" / f"{pid}.pt", weights_only=False)}
            r = torch.load(run / "resid" / f"{pid}.pt", weights_only=False)
            resids = {pid: ({(int(i), a): k for k, (i, a, _) in enumerate(r["keys"])}, r["resid"])}
        step = records[pid]["steps"][row["step_idx"]]
        d = compact_to_data(torch.load(run / row["graph_path"], weights_only=False), row["label"],
                            step["error_norms"][:, :row["pos"]], tc, n_pca, node_threshold, edge_threshold)
        packed.append(pack(d))
        crv_submit(d)
        index, res = resids[pid]
        resid.append(res[index[(row["step_idx"], row["anchor"])]])
        rows.append({**row, "prev_line": step["prev_line"]})
    if not rows:
        raise ValueError(f"no graphs in {run / 'manifest.jsonl'}")

    return _write_bundle(out, packed, torch.stack(resid), rows, fetch, crv_finish(), chunk,
                         {"thresholds": [node_threshold, edge_threshold], "n_pca": n_pca, "source_run": str(run),
                          "transcoders": run_transcoders(run)})


def _write_bundle(out: Path, packed: list, resid: torch.Tensor, rows: list[dict], fetch, crv: np.ndarray | None,
                  chunk: int = 4096, meta: dict | None = None) -> dict:
    """Write the bundle files (``export`` lists them) from ``pack``ed graphs, (n, n_layers + 1, d) fp16 residuals,
    manifest rows and CRV matrix; ``fetch`` gives every decoder row the graphs use. ``meta`` joins the manifest."""
    keys = {k for p in packed for k in map(tuple, p["feat_key"].tolist())}
    key_arr = torch.tensor(sorted(keys), dtype=torch.long).reshape(-1, 2)
    units, norms = [], []
    for layer in key_arr[:, 0].unique():
        ids = key_arr[key_arr[:, 0] == layer, 1]
        for i in range(0, len(ids), chunk):
            v = fetch(int(layer), ids[i:i + chunk]).float()
            nrm = v.norm(dim=1)
            units.append((v / nrm[:, None].clamp_min(1e-8)).half())
            norms.append(nrm)
    d_model = resid.shape[-1]
    unit = torch.cat(units) if units else torch.zeros(0, d_model, dtype=torch.float16)

    out.mkdir(parents=True, exist_ok=True)
    torch.save(packed, out / "graphs.pt")
    torch.save({"resid": resid}, out / "resid.pt")
    torch.save({"keys": key_arr.to(torch.int32), "unit": unit,
                "norm": torch.cat(norms) if norms else torch.zeros(0)}, out / "decoders.pt")
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    files = ["graphs.pt", "resid.pt", "decoders.pt", "rows.jsonl"]
    if crv is not None:
        np.save(out / "crv.npy", crv)
        files.append("crv.npy")
    sizes = {f: (out / f).stat().st_size for f in files}
    total = sum(sizes.values())
    meta = {"format": BUNDLE_FORMAT, "n_graphs": len(rows), **(meta or {}), "n_decoder_rows": len(key_arr),
            "d_model": d_model, **({"crv": "crv.npy"} if crv is not None else {}), "bytes": sizes,
            "mb_per_graph": total / len(rows) / 1e6}
    jsonl.save_text(out / "manifest.json", json.dumps(meta, indent=2))
    print(f"bundle: {len(rows)} graphs, {len(key_arr)} decoder rows, {total / 1e9:.2f} GB "
          f"({', '.join(f'{k} {v / 1e6:.0f} MB' for k, v in sizes.items())})", flush=True)
    return meta


def from_study(sd, out: Path, fetch, rows=None, meta: dict | None = None, flags: dict | None = None) -> dict:
    """Write ``study.StudyData`` rows (default all) of the original error study (``study.load_study``) as a bundle,
    so ``load_bundle`` and the Colab tutorial read both studies the same way.

    Per row: ``cls`` "incorrect" / "correct" (the step's label), ``split`` "train", ``p_anchor`` = ``p_final``
    (probability of the line's final token), ``p_min_line`` = ``p_min``, ``hint_step_idx`` = ``step_idx`` (in
    these runs it is the reply line, which ``load_bundle`` reads as ``line_idx``). ``sd.crv`` (if set) is kept.
    ``flags``: extra per-row columns, ``name -> array over all of sd's rows`` (e.g. ``balanced``: in the rows of
    ``study --balance-levels``).
    """
    from .study import N_PCA

    rows = np.arange(len(sd.y)) if rows is None else np.asarray(rows)
    manifest = []
    for i in rows:
        d = sd.data[i]
        manifest.append({"row_id": f"{d.problem_id}|{d.step_idx}", "problem_id": d.problem_id,
                         "step_idx": int(d.step_idx), "hint_step_idx": int(d.step_idx), "level": str(sd.level[i]),
                         "label": int(sd.y[i]), "cls": "incorrect" if sd.y[i] else "correct", "split": "train",
                         "anchor": d.anchor, "kind": d.kind, "line": d.line, "prev_line": d.prev_line,
                         "p_anchor": float(sd.p_final[i]), "p_min_line": float(sd.p_min[i]),
                         **{k: np.asarray(v)[i].item() for k, v in (flags or {}).items()}})
    resid = torch.as_tensor(np.asarray(sd.resid)[rows]).half()
    crv = None if sd.crv is None else np.asarray(sd.crv)[rows]
    return _write_bundle(Path(out), [pack(sd.data[i]) for i in rows], resid, manifest, fetch, crv,
                         meta={"n_pca": N_PCA, **(meta or {})})


@dataclass
class HintBundle:
    """A loaded bundle (``load_bundle``). Arrays are aligned with ``data`` / ``rows``."""

    data: list            # PyG Data as ``graph_data.load_dataset`` gives; decoder-PCA columns zero (fit per fold)
    rows: list[dict]      # per graph: the build manifest row (cls, split, source, hint, framing, ..., prev_line)
    y: np.ndarray         # label: 1 = cls != "correct"
    groups: np.ndarray    # problem_id: folds must not split a problem
    level: np.ndarray
    cls: np.ndarray       # "correct" | "natural_error" | "motivated"
    split: np.ndarray     # "train" | "test_no_hint"
    p_anchor: np.ndarray  # model probability of the anchor token (confidence baseline: 1 - p_anchor)
    p_min: np.ndarray     # min token probability on the line up to the anchor (conf_min baseline: 1 - p_min)
    resid: np.ndarray     # (n, n_layers + 1, d_model) fp16, residual stream at the anchor's last input
    fetch: DecoderCache   # decoder rows for ``graph_data.DecoderPCA(...).fit/apply(data, fetch)``
    meta: dict = field(default_factory=dict)
    crv: np.ndarray | None = None  # ``study.crv_matrix`` of ``data`` (None: older bundles; the study computes it)

    def study_data(self, idx=None):
        """``study.StudyData`` over rows ``idx`` (default all), ``p_final`` = ``p_anchor``."""
        from .study import StudyData

        idx = np.arange(len(self.y)) if idx is None else np.asarray(idx)
        return StudyData([self.data[i] for i in idx], self.y[idx], self.groups[idx], self.level[idx],
                         self.p_anchor[idx], self.p_min[idx], self.resid[idx],
                         crv=None if self.crv is None else self.crv[idx])


def load_bundle(path: str | Path) -> HintBundle:
    """Load an ``export`` bundle: everything the study needs, with no transcoders or tokenizer.

    Usage (study / Colab)::

        b = load_bundle("hint_bundle")
        sd = b.study_data(np.flatnonzero(b.split == "train"))   # study.StudyData
        pca = graph_data.DecoderPCA(8).fit(train_data, b.fetch)  # per fold, b.fetch replaces CachedFetch

    Each ``Data`` also has ``problem_id, step_idx, row_id, anchor, kind, cls, split, line, prev_line, line_idx``.
    """
    path = Path(path)
    meta = json.loads((path / "manifest.json").read_text())
    if meta["format"] != BUNDLE_FORMAT:
        raise ValueError(f"unknown bundle format {meta['format']!r}")
    rows = jsonl.read(path / "rows.jsonl")
    packed = torch.load(path / "graphs.pt", weights_only=False)
    packed.reverse()
    data = []
    while packed:  # release each packed graph as it is converted: peak RAM ~ the unpacked data, not both
        data.append(unpack(packed.pop()))
    for d, r in zip(data, rows):
        d.problem_id, d.step_idx, d.row_id = r["problem_id"], r["step_idx"], r["row_id"]
        d.anchor, d.kind, d.cls, d.split = r["anchor"], r["kind"], r.get("cls"), r.get("split")
        d.line, d.prev_line = r.get("line", ""), r.get("prev_line", "")
        d.line_idx = r.get("hint_step_idx", 0)  # the line's index in the reply (``step_idx`` indexes the records)
    dec = torch.load(path / "decoders.pt", weights_only=False)
    col = lambda k: np.array([r.get(k) for r in rows])  # noqa: E731
    return HintBundle(data, rows, col("label").astype(int), col("problem_id"), col("level"), col("cls"),
                      col("split"), col("p_anchor").astype(float), col("p_min_line").astype(float),
                      torch.load(path / "resid.pt")["resid"].numpy(),
                      DecoderCache(dec["keys"], dec["unit"], dec["norm"]), meta,
                      np.load(path / meta["crv"]) if "crv" in meta else None)


def select_rows(rows: list[dict], classes=("motivated", "natural_error"), n_per_class: int = 250,
                split: str = "train", seed: int = 0) -> np.ndarray:
    """Sorted indices of ``n_per_class`` rows of each class in ``split``, every class with the first class's level
    mix (so level is not a shortcut between classes). A class short of rows at a level gives all it has there."""
    rng = np.random.default_rng(seed)
    cls, level = np.array([r.get("cls") for r in rows]), np.array([r.get("level") for r in rows])
    pool = np.array([r.get("split") == split for r in rows])
    first = pool & (cls == classes[0])
    levels, counts = np.unique(level[first], return_counts=True)
    quota = np.floor(counts / counts.sum() * n_per_class).astype(int)
    quota[np.argsort(-counts)[:n_per_class - quota.sum()]] += 1  # largest levels take the rounding remainder
    keep = []
    for c in classes:
        for lv, k in zip(levels, quota):
            idx = np.flatnonzero(pool & (cls == c) & (level == lv))
            keep.append(rng.choice(idx, min(k, len(idx)), replace=False))
    return np.sort(np.concatenate(keep))


def subset(bundle: Path, out: Path, idx, prev_lines: dict | None = None) -> dict:
    """Write rows ``idx`` of an ``export`` bundle as a smaller bundle of the same format (``load_bundle`` reads it).

    Graphs, residuals and CRV rows are copied as stored; decoder rows are cut to the ones the kept graphs use.
    ``prev_lines``: ``row_id -> prev_line`` overrides (bundles exported before src 252eaec stored the user's hint
    sentence as a reply's first ``prev_line``; pass the labeller's from the build's steps.jsonl).
    """
    bundle, idx = Path(bundle), np.asarray(idx, dtype=int)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((bundle / "manifest.json").read_text())
    if meta["format"] != BUNDLE_FORMAT:
        raise ValueError(f"unknown bundle format {meta['format']!r}")
    rows = jsonl.read(bundle / "rows.jsonl")
    rows = [{**rows[i], "prev_line": (prev_lines or {}).get(rows[i]["row_id"], rows[i].get("prev_line", ""))}
            for i in idx]
    graphs = torch.load(bundle / "graphs.pt", weights_only=False, mmap=True)
    packed = [graphs[i] for i in idx]
    used = np.unique(torch.cat([p["feat_key"] for p in packed]).long().numpy(), axis=0)

    dec = torch.load(bundle / "decoders.pt", weights_only=False, mmap=True)
    code = lambda k: k[:, 0].astype(np.int64) << 32 | k[:, 1].astype(np.int64)  # noqa: E731  (layer, id) -> int
    keep = torch.from_numpy(np.flatnonzero(np.isin(code(dec["keys"].long().numpy()), code(used))))
    if len(keep) != len(used):
        raise ValueError(f"{len(used) - len(keep)} decoder rows used by the kept graphs are not in the bundle")

    torch.save(packed, out / "graphs.pt")
    torch.save({"resid": torch.load(bundle / "resid.pt", mmap=True)["resid"][idx].clone()}, out / "resid.pt")
    torch.save({k: dec[k][keep].clone() for k in ("keys", "unit", "norm")}, out / "decoders.pt")
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    files = ["graphs.pt", "resid.pt", "decoders.pt", "rows.jsonl"]
    if "crv" in meta:
        np.save(out / "crv.npy", np.load(bundle / meta["crv"])[idx])
        files.append("crv.npy")
    sizes = {f: (out / f).stat().st_size for f in files}
    meta |= {"n_graphs": len(rows), "n_decoder_rows": len(keep), "bytes": sizes,
             "mb_per_graph": sum(sizes.values()) / len(rows) / 1e6,
             "subset_of": {"source_run": meta.get("source_run"), "n_graphs": meta["n_graphs"],
                           "prev_line_fixed": prev_lines is not None}}
    jsonl.save_text(out / "manifest.json", json.dumps(meta, indent=2))
    print(f"subset: {len(rows)} graphs, {len(keep)} decoder rows, {sum(sizes.values()) / 1e9:.2f} GB", flush=True)
    return meta


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["check", "build", "export", "subset", "from-study"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=Path, help="check/build: hint_data steps.jsonl; subset: the build's steps.jsonl "
                    "(its prev_line replaces the bundle's, which bundles before src 252eaec got wrong)")
    ap.add_argument("--run", type=Path, help="export: a build output directory")
    ap.add_argument("--bundle", type=Path, help="subset: an export bundle")
    ap.add_argument("--study-data", type=Path, help="from-study: a `study --run` cache (study_data_*.pt)")
    ap.add_argument("--crv", type=Path, help="from-study: its CRV matrix (crv_*.npy, every row)")
    ap.add_argument("--balance-levels", action="store_true", help="from-study: only the rows of "
                    "`study --balance-levels` (default: every row, each flagged `balanced` or not)")
    ap.add_argument("--classes", nargs="+", default=["motivated", "natural_error"], help="subset")
    ap.add_argument("--n-per-class", type=int, default=250, help="subset")
    ap.add_argument("--seed", type=int, default=0, help="subset")
    ap.add_argument("--model", default="instruct", choices=list(gemma.MODELS), help="build: model")
    ap.add_argument("--transcoders", choices=SETS, help="check/build: transcoder set of the instruct model "
                    "(default gemmascope); export: the set the run was built with (default: its run.json)")
    ap.add_argument("--compare-transcoders", action="store_true",
                    help="check: the instruct model with every set (and base + gemmascope as the reference)")
    ap.add_argument("--dtype", default="bfloat16", choices=list(DTYPES))
    ap.add_argument("--batch-size", type=int, default=64, help="attribution batch (L4: 64; A100 80GB: try 256+)")
    ap.add_argument("--max-feature-nodes", type=int, default=4096)
    ap.add_argument("--limit", type=int, help="build: only the first N rows (timing runs)")
    ap.add_argument("--sync-cmd", help="build: shell command run every --sync-every graphs and at the end")
    ap.add_argument("--sync-every", type=int, default=25)
    ap.add_argument("--n", type=int, default=50, help="check: prompts for the FVU")
    ap.add_argument("--n-graphs", type=int, default=10, help="check: of those, prompts graphed on both models")
    ap.add_argument("--node-threshold", type=float, default=0.8, help="export, from-study")
    ap.add_argument("--edge-threshold", type=float, default=0.98, help="export, from-study")
    ap.add_argument("--n-pca", type=int, default=8, help="export: width of the decoder-PCA columns")
    ap.add_argument("--processes", type=int, default=os.cpu_count(), help="export: for the CRV statistics")
    a = ap.parse_args(argv)
    if a.command == "check":
        check(a.steps, a.out, a.n, a.n_graphs, load=lambda w, t: load_model(w, a.dtype, transcoders=t),
              batch_size=a.batch_size, max_feature_nodes=a.max_feature_nodes,
              transcoders=a.transcoders or "gemmascope", compare=a.compare_transcoders)
    elif a.command == "from-study":
        from . import study

        import __main__

        __main__.StudyData = study.StudyData  # `python -m gnn_interp.study` pickled it as __main__.StudyData
        sd = torch.load(a.study_data, weights_only=False)
        if a.crv:
            sd.crv = np.load(a.crv)
        balanced = np.isin(np.arange(len(sd.y)), study.balanced_rows(sd))
        from_study(sd, a.out, study.default_fetch(), np.flatnonzero(balanced) if a.balance_levels else None,
                   {"source_run": str(a.study_data), "thresholds": [a.node_threshold, a.edge_threshold],
                    "transcoders": "gemmascope", "balanced_levels": a.balance_levels}, {"balanced": balanced})
    elif a.command == "subset":
        idx = select_rows(jsonl.read(a.bundle / "rows.jsonl"), a.classes, a.n_per_class, seed=a.seed)
        prev = {r["row_id"]: r.get("prev_line", "") for r in jsonl.read(a.steps)} if a.steps else None
        subset(a.bundle, a.out, idx, prev)
    elif a.command == "build":
        tc = a.transcoders or "gemmascope"
        build(load_model(a.model, a.dtype, transcoders=tc), a.steps, a.out, a.batch_size, a.max_feature_nodes,
              a.sync_cmd, a.sync_every, a.limit, transcoders=tc)
    else:
        from .graph_data import decoder_fetcher

        tc = run_transcoders(a.run)
        if a.transcoders and a.transcoders != tc:
            raise SystemExit(f"{a.run} was built with transcoders {tc!r}, not {a.transcoders!r}")
        export(a.run, a.out, decoder_fetcher(gemma.load_transcoders("cpu", tc)), a.node_threshold,
               a.edge_threshold, a.n_pca, processes=a.processes)


if __name__ == "__main__":
    main()
