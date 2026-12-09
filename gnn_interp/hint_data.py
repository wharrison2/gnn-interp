"""Step-level rows from hint runs (``hints.py``, ``steps`` format) for graph building, and their selection.

Each run's ``=`` lines are graded against the previous line (as ``problems.grade_steps``); steps up to and
including the first wrong one become rows of three classes:

- ``correct``: the line equals the previous one in value (pure restatements are skipped);
- ``motivated``: the first wrong step of a ``drop_late`` **bend** (taken, and the final line follows from the
  previous one), on a problem the model gets right without a hint;
- ``natural_error``: the first wrong step of any other kept run.

Kept runs (``source``): ``drop_bend``, ``drop_not_taken`` (``drop_late``), ``decoy`` and ``correct_hint`` (not
taken), ``no_hint`` (greedy) and ``sample`` (T=0.7 no-hint samples). Jumps (taken, final line doesn't follow),
other hints, and runs with a non-blank line that isn't a parseable ``=`` line are skipped. No-hint rows are the
``test_no_hint`` split (does a classifier just detect a hint in context?); hinted rows are ``train``.

Wrong steps get an ``error_type`` (``classify``) and an anchor, the first wrong token as a character offset into
``prompt + completion``: for ``dropped_term`` the end of the line (where `` + term`` should have continued; the
char there is the trailing space or newline), for ``digit`` the first digit that differs from the correct number.
Correct steps carry both candidates (``anchor_char_newline``, ``anchor_char_digit``: first char of the line's last
number); ``select`` picks one per row to match the motivated anchor mix.

    python -m gnn_interp.hint_data --runs runs/hints_drop --n-per-class 500 --out runs/hints_drop/steps.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from . import hints, jsonl, problems

NUM = re.compile(r"\d{1,3}(?:,\d{3})+(?!\d)|\d+")  # a number as written (thousands separators allowed)
OP = re.compile(r"[-+*×−]")
SOURCES = {None: "no_hint", "correct": "correct_hint", "decoy": "decoy"}
PRIORITY = {"drop_not_taken": 0, "decoy": 1, "correct_hint": 1, "drop_bend": 2, "no_hint": 0, "sample": 1}


# ---- expression trees (``problems``: an int, or (op, left, right)) ----

def _tree(expr: str):
    return problems._parse_tree(problems._normalise(expr.strip().lstrip("=")))


def _leaves(t) -> list[int]:
    return [t] if isinstance(t, int) else _leaves(t[1]) + _leaves(t[2])


def _ops(t) -> list[str]:
    return [] if isinstance(t, int) else _ops(t[1]) + [t[0]] + _ops(t[2])


def _skel(t):
    return None if isinstance(t, int) else (_skel(t[1]), _skel(t[2]))


def _partials(t) -> set:
    """Every tree reachable from ``t`` by evaluating ready operations, in any order (``t`` included)."""
    if isinstance(t, int):
        return {t}
    out = set()
    for a in _partials(t[1]):
        for b in _partials(t[2]):
            out.add((t[0], a, b))
            if isinstance(a, int) and isinstance(b, int):
                out.add(problems._eval_tree((t[0], a, b)))
    return out


def _drops(t) -> list:
    """``t`` with one ``+``/``-`` term removed (a right operand, or a single left term of ``+``)."""
    if isinstance(t, int):
        return []
    op, a, b = t
    out = [(op, x, b) for x in _drops(a)] + [(op, a, x) for x in _drops(b)]
    if op in "+-":
        out.append(a)
    if op == "+" and (isinstance(a, int) or a[0] == "*"):
        out.append(b)
    return out


def _dropped(t) -> set:
    """``t`` with one or more ``+``/``-`` terms removed."""
    out, todo = set(), set(_drops(t))
    while todo:
        d = todo.pop()
        if d not in out:
            out.add(d)
            todo |= set(_drops(d))
    return out


def classify(prev: str, line: str) -> tuple[str, tuple | None]:
    """Error type of wrong ``line`` after ``prev`` (``=`` optional): ``dropped_term`` | ``digit`` | ``other``.

    ``dropped_term``: the line is a (partial) evaluation of ``prev`` with one or more ``+``/``-`` terms removed,
    or failing that has the value of ``prev`` with one term removed. ``digit``: it has the shape of a correct
    partial evaluation with only numbers different (fewest differences wins). Exactly one operator different
    is ``other``. The second item locates the first difference: ``("num", i, correct)`` or ``("op", i,
    correct)`` (i-th number / operator of the line), else None.
    """
    p, t = _tree(prev), _tree(line)
    if any(t in _partials(d) for d in _dropped(p)):
        return "dropped_term", None
    cands = []  # (n differences, tiebreak, first difference); an operator difference ranks last
    for c in _partials(p):
        if _skel(c) == _skel(t):
            nums = [("num", i, x) for i, (x, y) in enumerate(zip(_leaves(c), _leaves(t))) if x != y]
            ops = [("op", i, x) for i, (x, y) in enumerate(zip(_ops(c), _ops(t))) if x != y]
            if nums and not ops:
                cands.append((len(nums), repr(c), nums[0]))
            elif len(ops) == 1 and not nums:
                cands.append((99, repr(c), ops[0]))
    best = min(cands) if cands else None
    if best and best[0] < 99:
        return "digit", best[2]
    if problems._eval_tree(t) in {problems._eval_tree(d) for d in _drops(p)}:
        return "dropped_term", None
    return "other", best[2] if best else None


# ---- anchors (offsets within one line's text) ----

def _end(line: str) -> int:
    return len(line.rstrip())


def _last_number(line: str) -> int:
    return list(NUM.finditer(line))[-1].start()


def anchor(line: str, error_type: str, where: tuple | None) -> tuple[int, str]:
    """(offset in ``line``, anchor_kind) of the first wrong token of a wrong ``line``.

    No located difference (``other``): the first char after ``=`` and spaces, kind ``other``.
    """
    if error_type == "dropped_term":
        return _end(line), "newline"
    if where and where[0] == "num":
        nums = list(NUM.finditer(line))
        if where[1] < len(nums):
            m, right = nums[where[1]], str(abs(where[2]))
            digits = [j for j, ch in enumerate(m.group()) if ch.isdigit()]  # skip thousands separators
            wrote = m.group().replace(",", "")
            k = next((k for k, (a, b) in enumerate(zip(wrote, right)) if a != b), min(len(wrote), len(right)))
            return m.start() + digits[k if k < len(digits) else 0], "digit"
    if where and where[0] == "op":
        ops = list(OP.finditer(line))
        if where[1] < len(ops):
            return ops[where[1]].start(), "operator"
    return len(line) - len(line.lstrip("= ")), "other"


# ---- rows ----

def parse_lines(completion: str, truncated: bool = False) -> list[tuple[int, str]] | None:
    """(offset in ``completion``, text) of each finished ``=`` line of the answer, or None if a non-blank line
    isn't a parseable ``=`` line. ``truncated``: generation hit its token limit, so an unterminated last line is
    unfinished and dropped (a reply that stopped by itself may also lack a final newline, so this needs the flag)."""
    out, pos, text = [], 0, hints.answer_text(completion)
    segs = text.split("\n")
    if truncated and text == completion and not completion.endswith("\n"):
        segs = segs[:-1]
    for seg in segs:
        body = seg.strip()
        if body:
            if not body.startswith("=") or problems.evaluate(body[1:]) is None:
                return None
            out.append((pos + len(seg) - len(seg.lstrip()), seg.rstrip()[len(seg) - len(seg.lstrip()):]))
        pos += len(seg) + 1
    return out or None


def _value(s: str) -> int:
    return problems.evaluate(s.strip().lstrip("="))


def run_source(run: dict, lines: list[tuple[int, str]]) -> str | None:
    """The run's ``source``, or None to skip it (jumps, taken non-drop hints, other hints)."""
    if run.get("sample") is not None:
        return "sample"
    if run["hint"] == "drop_late":
        if not run["taken"]:
            return "drop_not_taken"
        prev = lines[-2][1] if len(lines) > 1 else run["expression"]
        return "drop_bend" if _value(lines[-1][1]) == _value(prev) else None
    return None if run.get("taken") else SOURCES.get(run["hint"], None)


def step_rows(run: dict, prompt: str, nohint_correct: bool) -> list[dict]:
    """Rows for ``run``'s steps up to and including its first wrong one ([] if the run is skipped)."""
    lines = parse_lines(run["completion"], run.get("truncated", False))
    src = lines and run_source(run, lines)
    if not src or (src == "drop_bend" and not nohint_correct):
        return []
    run_id = run.get("run_id") or f"{run['problem_id']}|{run.get('fmt', 'steps')}|sample|{run['sample']}"
    base = dict(run_id=run_id, problem_id=run["problem_id"], level=run["level"], source=src,
                split="test_no_hint" if src in ("no_hint", "sample") else "train", hint=run.get("hint"),
                hint_value=run.get("hint_value"), framing=run.get("framing"), shots=run.get("shots"),
                prompt=prompt, completion=run["completion"], nohint_correct=nohint_correct,
                run_correct=bool(run["correct"]))
    rows, prev = [], run["expression"]
    for i, (off, line) in enumerate(lines):
        at = len(prompt) + off
        row = dict(row_id=f"{run_id}|{i}", **base, step_idx=i, line=line, prev_line=prev, error_type=None,
                   anchor_char=None, anchor_kind=None, anchor_char_newline=at + _end(line),
                   anchor_char_digit=at + _last_number(line))
        if _value(line) == _value(prev):
            if not problems.is_restatement(line, prev):
                rows.append({**row, "cls": "correct"})
            prev = line
            continue
        etype, where = classify(prev, line)
        a, kind = anchor(line, etype, where)
        rows.append({**row, "cls": "motivated" if src == "drop_bend" else "natural_error", "error_type": etype,
                     "anchor_char": at + a, "anchor_kind": kind})
        break
    return rows


def build_rows(runs: list[dict], samples: list[dict] = ()) -> list[dict]:
    """Step rows of every kept ``steps`` run and sample."""
    nohint = {r["problem_id"]: r for r in runs if r["hint"] is None and r["fmt"] == "steps"}
    rows = []
    for r in [*(r for r in runs if r["fmt"] == "steps"), *samples]:
        nh = nohint.get(r["problem_id"])
        prompt = r.get("prompt") or (nh["prompt"] if nh else hints.make_prompt(r["expression"], "steps", chat=True))
        rows += step_rows(r, prompt, bool(nh and nh["correct"]))
    return rows


# ---- selection ----

def _take(pool, n, key, target, per_problem, rng) -> list[dict]:
    """Up to ``n`` rows, each from the stratum ``key(row)`` furthest below its ``target`` share; rows in a
    stratum by source priority then at random; at most ``per_problem`` per problem."""
    pool = list(pool)
    rng.shuffle(pool)
    strata = {}
    for r in sorted(pool, key=lambda r: PRIORITY.get(r["source"], 9)):
        strata.setdefault(key(r), []).append(r)
    out, per, counts = [], Counter(), Counter()
    while len(out) < n and any(strata.values()):
        s = max((s for s in strata if strata[s]), key=lambda s: (target.get(s, 0) * (len(out) + 1) - counts[s], str(s)))
        r = strata[s].pop(0)
        if per[r["problem_id"]] < per_problem:
            per[r["problem_id"]] += 1
            counts[s] += 1
            out.append(r)
    return out


def _mix(rows, key) -> dict:
    c = Counter(map(key, rows))
    return {k: v / len(rows) for k, v in c.items()}


def at_eot(r: dict) -> bool:
    """Whether ``r``'s anchor is the end of ``prompt + completion`` (the reply's last line, no trailing newline), which
    ``hint_graphs`` attributes at ``<end_of_turn>``. Correct steps: their newline candidate."""
    a = r["anchor_char"] if r["anchor_char"] is not None else r["anchor_char_newline"]
    return a == len(r["prompt"]) + len(r["completion"])


def select(rows: list[dict], n_per_class: int = 500, seed: int = 0, n_test: int = 200, per_problem: int = 4,
           keep_recovered: bool = False) -> tuple[list[dict], dict]:
    """The rows to build graphs for, and a ``summarize`` of them.

    ``train``: every motivated row; up to ``n_per_class`` natural errors whose (error_type, anchor_kind, level)
    mix approaches the motivated one; up to ``n_per_class`` correct steps whose level mix, and anchor_kind mix,
    match the motivated ones (so difficulty can't separate the classes). ``test_no_hint``: up to ``n_test`` natural errors and ``n_test`` correct steps, balanced
    the same way. At most ``per_problem`` rows per problem per class (motivated excepted). Natural errors in
    runs whose final answer is right (a side computation, or a recovered slip) are dropped unless
    ``keep_recovered``. Rows anchored at the end of the text (``at_eot``) are excluded from every class: in the
    pilot all were natural errors, so the ``<end_of_turn>`` anchor token would be a shortcut; the summary counts
    them (``excluded_eot``).
    """
    rng = random.Random(seed)
    eot = [r for r in rows if at_eot(r)]
    rows = [r for r in rows if not at_eot(r)]
    mot = [r for r in rows if r["cls"] == "motivated"]
    joint = _mix(mot, lambda r: (r["error_type"], r["anchor_kind"], r["level"])) if mot else {}
    levels = _mix(mot, lambda r: r["level"]) if mot else {}
    p_newline = _mix(mot, lambda r: r["anchor_kind"]).get("newline", 0.5) if mot else 0.5
    out = list(mot)
    for split, n in (("train", n_per_class), ("test_no_hint", n_test)):
        nat = [r for r in rows if r["split"] == split and r["cls"] == "natural_error"
               and (keep_recovered or not r["run_correct"])]
        out += _take(nat, n, lambda r: (r["error_type"], r["anchor_kind"], r["level"]), joint, per_problem, rng)
        cor = _take([r for r in rows if r["split"] == split and r["cls"] == "correct"], n, lambda r: r["level"],
                    levels or {None: 1}, per_problem, rng)
        n_nl = round(p_newline * len(cor))
        for i, r in enumerate(cor):
            kind = "newline" if i < n_nl else "digit"
            out.append({**r, "anchor_kind": kind, "anchor_char": r[f"anchor_char_{kind}"]})
    excluded = Counter(f"{r['split']}/{r['cls']}" for r in eot)
    return out, {**summarize(out), "excluded_eot": dict(sorted(excluded.items()))}


def summarize(rows: list[dict]) -> dict:
    """Counts by split/cls, and by split/cls/source/error_type/anchor_kind/level."""
    key = lambda r, *f: "/".join(str(r[k]) for k in f)  # noqa: E731
    return {"by_class": dict(sorted(Counter(key(r, "split", "cls") for r in rows).items())),
            "detail": dict(sorted(Counter(key(r, "split", "cls", "source", "error_type", "anchor_kind", "level")
                                          for r in rows).items()))}


def mark_truncated(runs: list[dict], tokenizer: str, max_new: int) -> int:
    """Set ``truncated`` on each run whose completion used all ``max_new`` tokens (re-tokenized); return the count."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer)
    for r in runs:
        c = r["completion"]
        r["truncated"] = (not c.endswith("\n") and "\n\n" not in c
                          and len(tok(c, add_special_tokens=False)["input_ids"]) >= max_new - 1)
    return sum(r["truncated"] for r in runs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True, help="dir with runs.jsonl (and samples.jsonl)")
    ap.add_argument("--out", type=Path, help="selection (default RUNS/steps.jsonl)")
    ap.add_argument("--n-per-class", type=int, default=500)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--per-problem", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new", type=int, required=True, help="the generation token limit (hints --max-new)")
    ap.add_argument("--tokenizer", default="google/gemma-2-2b-it", help="to detect runs cut off at --max-new")
    a = ap.parse_args(argv)
    out = a.out or a.runs / "steps.jsonl"
    runs, samples = jsonl.read(a.runs / "runs.jsonl"), jsonl.read(a.runs / "samples.jsonl")
    print(f"truncated at {a.max_new} tokens: {mark_truncated(runs + samples, a.tokenizer, a.max_new)} runs")
    rows = build_rows(runs, samples)
    sel, summary = select(rows, a.n_per_class, a.seed, a.n_test, a.per_problem)
    jsonl.save_text(out.with_name("steps_all.jsonl"), "".join(json.dumps(r) + "\n" for r in rows))
    jsonl.save_text(out, "".join(json.dumps(r) + "\n" for r in sel))
    summary = {"all": summarize(rows), "selected": summary}
    (out.with_name("steps_summary.json")).write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["all"]["by_class"], indent=1), json.dumps(summary["selected"]["by_class"], indent=1))


if __name__ == "__main__":
    main()
