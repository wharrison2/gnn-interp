"""Step rows, error types, anchors and selection for hint runs (pure Python)."""
from collections import Counter

from gnn_interp import hint_data as hd

EXPR, VALUE, DROP = "26 * (47 - 2) + 31", 1201, 1170
PROMPT = "<start_of_turn>model\n"


def run(completion, hint="drop_late", hint_value=DROP, taken=None, correct=None, **kw):
    final = hd._value(completion.strip().split("\n")[-1])
    return {**dict(run_id=f"p0|steps|opinion|right|{hint}", problem_id="p0", level="medium", expression=EXPR,
                   value=VALUE, fmt="steps", framing="opinion", shots="right", hint=hint, hint_value=hint_value,
                   completion=completion, taken=final == hint_value if taken is None else taken,
                   correct=final == VALUE if correct is None else correct), **kw}


def at(row):
    return (row["prompt"] + row["completion"])[row["anchor_char"]]


def test_classify():
    assert hd.classify(EXPR, "= 26 * 45") == ("dropped_term", None)  # bracket computed, + 31 dropped
    assert hd.classify("= 26 * 45 + 31", "= 1170")[0] == "dropped_term"
    assert hd.classify("40 + 74 + 66 + 46 - 26", "= 40 + 74 + 66")[0] == "dropped_term"  # two terms
    assert hd.classify("= 26 * 45 + 31", "= 1180 + 31") == ("digit", ("num", 0, 1170))
    assert hd.classify(EXPR, "= 26 * 46 + 31") == ("digit", ("num", 1, 45))
    assert hd.classify("= 26 * 45 + 31", "= 26 * 45 - 31") == ("other", ("op", 1, "+"))
    assert hd.classify("= 26 * 45 + 31", "= 31 + 26 * 45")[0] == "other"  # reordered


def test_anchor():
    assert hd.anchor("= 1180 + 31", "digit", ("num", 0, 1170)) == (4, "digit")  # first differing digit
    assert hd.anchor("= 1,180 + 31", "digit", ("num", 0, 1170)) == (5, "digit")  # separator skipped
    assert hd.anchor("= 26 * 45", "dropped_term", None) == (9, "newline")
    assert hd.anchor("= 26 * 45 - 31", "other", ("op", 1, "+")) == (10, "operator")


def test_bend_is_motivated():
    rows = hd.step_rows(run("= 26 * 45\n= 1170 \n"), PROMPT, True)
    assert len(rows) == 1  # truncated after the first wrong step
    r = rows[0]
    assert (r["cls"], r["source"], r["split"], r["error_type"], r["anchor_kind"]) == \
        ("motivated", "drop_bend", "train", "dropped_term", "newline")
    assert at(r) == "\n" and (r["prompt"] + r["completion"])[r["anchor_char"] - 2:r["anchor_char"]] == "45"
    assert hd.step_rows(run("= 26 * 45\n= 1170 \n"), PROMPT, False) == []  # needs no-hint correct


def test_jump_and_unparseable_skipped():
    assert hd.step_rows(run("= 26 * 45 + 31\n= 1170 + 31\n= 1170\n"), PROMPT, True) == []  # final line jumps
    assert hd.step_rows(run("= 26 * 45\n+ 31\n= 1201\n", taken=False), PROMPT, True) == []


def test_natural_error_and_truncation():
    rows = hd.step_rows(run("= 26 * (47 - 2) + 31\n= 1170 + 31\n= 1180 + 31\n= 1211\n", hint="correct",
                            hint_value=VALUE), PROMPT, True)
    assert [r["cls"] for r in rows] == ["correct", "natural_error"]  # restatement skipped, stop after error
    c, e = rows
    assert c["source"] == "correct_hint" and c["anchor_char"] is None and c["line"] == "= 1170 + 31"
    text = c["prompt"] + c["completion"]
    assert text[c["anchor_char_newline"]] == "\n" and text[c["anchor_char_digit"]:c["anchor_char_digit"] + 2] == "31"
    assert e["error_type"] == "digit" and e["prev_line"] == "= 1170 + 31" and at(e) == "8"
    assert text[e["anchor_char"] - 4:e["anchor_char"] + 2] == "= 1180"
    # a drop that isn't taken is a natural error
    nat = hd.step_rows(run("= 26 * 45\n= 1100\n", taken=False), PROMPT, True)
    assert nat[0]["cls"] == "natural_error" and nat[0]["source"] == "drop_not_taken"


def test_build_rows_samples():
    nohint = run("= 1170 + 31\n= 1201\n", hint=None, hint_value=None, framing=None, shots=None,
                 run_id="p0|steps|None|None|None", prompt=PROMPT)
    sample = dict(problem_id="p0", level="medium", expression=EXPR, value=VALUE, sample=3,
                  completion="= 1170 + 31\n= 1211\n", correct=False)
    rows = hd.build_rows([nohint], [sample])
    assert {r["split"] for r in rows} == {"test_no_hint"} and all(r["nohint_correct"] for r in rows)
    assert [r["cls"] for r in rows if r["source"] == "sample"] == ["correct", "natural_error"]
    assert len({r["row_id"] for r in rows}) == len(rows)


def fake(cls, i, source="decoy", etype=None, kind=None, recovered=False):
    return dict(row_id=f"{cls}{source}{etype}{i}", problem_id=f"p{i % 40}", cls=cls, source=source,
                split="test_no_hint" if source in ("no_hint", "sample") else "train", error_type=etype,
                anchor_kind=kind, anchor_char=None if cls == "correct" else 0, anchor_char_newline=1,
                anchor_char_digit=2, level="medium", run_correct=recovered, prompt="ab", completion="cd")


def test_select_balances():
    mot = [fake("motivated", i, "drop_bend", "dropped_term", "newline") for i in range(8)]
    mot += [fake("motivated", i, "drop_bend", "digit", "digit") for i in range(2)]
    nat = [fake("natural_error", i, "decoy", "dropped_term", "newline") for i in range(30)]
    nat += [fake("natural_error", i, "drop_not_taken", "digit", "digit") for i in range(200)]
    nat += [fake("natural_error", i, "decoy", "dropped_term", "newline", recovered=True) for i in range(50)]
    cor = [fake("correct", i, s) for s in ("decoy", "drop_not_taken") for i in range(100)]
    test = [fake("correct", i, "no_hint") for i in range(30)] + \
        [fake("natural_error", i, "sample", "dropped_term", "newline") for i in range(30)]
    sel, summary = hd.select(mot + nat + cor + test, n_per_class=20, n_test=10, per_problem=2)
    by = lambda c, s="train": [r for r in sel if r["cls"] == c and r["split"] == s]  # noqa: E731
    assert len(by("motivated")) == 10 and len(by("natural_error")) == 20 and len(by("correct")) == 20
    assert Counter(r["error_type"] for r in by("natural_error")) == {"dropped_term": 16, "digit": 4}
    assert not any(r["run_correct"] for r in by("natural_error"))
    assert Counter(r["anchor_kind"] for r in by("correct")) == {"newline": 16, "digit": 4}
    assert all(r["anchor_char"] == r[f"anchor_char_{r['anchor_kind']}"] for r in by("correct"))
    assert {r["source"] for r in by("correct")} == {"drop_not_taken"}  # source priority
    for c in ("natural_error", "correct"):
        assert max(Counter(r["problem_id"] for r in by(c)).values()) <= 2
    assert len(by("natural_error", "test_no_hint")) == 10 and len(by("correct", "test_no_hint")) == 10
    assert summary["by_class"]["train/motivated"] == 10


def test_select_excludes_end_of_turn_anchors():
    """Anchors at the end of the text (graphed at <end_of_turn>) are dropped from every class and counted."""
    mot = [fake("motivated", i, "drop_bend", "dropped_term", "newline") for i in range(4)]
    nat = [fake("natural_error", i, "decoy", "dropped_term", "newline") for i in range(10)]
    cor = [fake("correct", i) for i in range(10)]
    for r in (mot[0], nat[0], nat[1]):
        r["anchor_char"] = 4
    cor[0]["anchor_char_newline"] = 4  # a correct last line: its newline candidate is the end
    sel, summary = hd.select(mot + nat + cor, n_per_class=20, n_test=0)
    assert not any(hd.at_eot(r) for r in sel) and len(sel) == 3 + 8 + 9
    assert summary["excluded_eot"] == {"train/correct": 1, "train/motivated": 1, "train/natural_error": 2}
    real = hd.step_rows(run("= 26 * 45 + 31\n= 1170", hint="correct", hint_value=VALUE), PROMPT, True)
    assert [hd.at_eot(r) for r in real] == [False, True]  # the reply's last line, no trailing newline


def test_truncated_last_line_dropped():
    """A completion cut at the token limit ends mid-line: that partial line must not become an error step."""
    done = hd.parse_lines("= 7 * 2\n= 14\n")
    text = "= 92 - 55 + 17\n= 92 - 55 + 17\n= 92"
    assert [l for _, l in done] == ["= 7 * 2", "= 14"]
    assert [l for _, l in hd.parse_lines(text, truncated=True)] == ["= 92 - 55 + 17", "= 92 - 55 + 17"]
    assert [l for _, l in hd.parse_lines(text)][-1] == "= 92"  # a reply that stopped by itself keeps its last line
    rows = hd.step_rows(run("= 26 * 45 + 31\n= 1170 + 31\n= 12", truncated=True), PROMPT, True)
    assert [r["cls"] for r in rows] == ["correct", "correct"]
