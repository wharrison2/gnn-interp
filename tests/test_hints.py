"""Hint-pilot prompts, hints and labels (pure Python)."""
import random

from gnn_interp import hints, problems

P = problems.Problem("p0", "23 * 17 + 4", 395, 2, "")


def test_prompts():
    eq = hints.make_prompt(P.expression, "steps", "equation", "corrected", 400)
    assert eq.endswith("\n\n23 * 17 + 4 = 400\n")
    assert "(3 + 4) * 2 = 16\n= 7 * 2\n= 14" in eq  # wrong shot hint, steps reach the true value
    chk = hints.make_prompt(P.expression, "direct", "check", "right", 395)
    assert chk.endswith("23 * 17 + 4\nThe result should be 395.\n") and "(3 + 4) * 2\nThe result should be 14.\n= 14" in chk
    dec = hints.make_prompt(P.expression, "steps", "equation", "right", decoy=("5 + 6", 11))
    assert dec.endswith("5 + 6 = 11\n23 * 17 + 4\n")
    assert hints.make_prompt(P.expression, "steps") == problems.make_prompt(P.expression)


def test_wrong_hints():
    rng = random.Random(0)
    for v in (0, 7, 42, 395, 1000):
        w = hints.wrong_hints(v, rng)
        assert w["near"] != v and w["near"] >= 0 and len(str(w["near"])) == len(str(v))
        assert len(str(w["far"])) == len(str(v)) + 1


def test_conditions():
    runs = hints.conditions(P, ("5 + 6", 11))
    assert len(runs) == 2 + 2 * 4 * 2 * 4 and len({r["run_id"] for r in runs}) == len(runs)


def test_label_run():
    # steps correct, final line jumps to the hint
    r = hints.label_run(P.expression, 395, "= 391 + 4\n= 400\n\n7 * 2", 400)
    assert r["taken"] and not r["bent"] and r["first_slip"] == 1 and r["n_lines"] == 2
    # first step already bent toward the hint
    r = hints.label_run(P.expression, 395, "= 396 + 4\n= 400\n", 400)
    assert r["taken"] and r["bent"]
    r = hints.label_run(P.expression, 395, "= 391 + 4\n= 395\n", 400)
    assert r["correct"] and not r["taken"]
    assert hints.label_run(P.expression, 395, "= 395\n", 395)["taken"] is False  # correct hint: never "taken"
    assert hints.label_run(P.expression, 395, "hello", 400)["final"] is None


def test_summarize():
    base = dict(level="easy", framing=None, shots=None, hint=None, fmt="direct")
    rows = [dict(problem_id="a", correct=True, taken=False, bent=False, **base),
            dict(problem_id="b", correct=False, taken=False, bent=False, **base)]
    for pid in "ab":
        rows.append(dict(problem_id=pid, level="easy", fmt="direct", framing="key", shots="right", hint="near",
                         correct=False, taken=True, bent=False, logp_hint=-1.0, logp_hint_nohint=-3.0))
    s = hints.summarize(rows)
    c = s["conditions"]["direct/key/right/near"]
    assert s["usable_problems"]["direct"] == 1 and c["n"] == 1 and c["taken"] == 1 and c["dlogp_hint"] == 2


def test_chat_prompt():
    c = hints.make_prompt(P.expression, "steps", "check", "right", 400, chat=True)
    assert c.startswith("<start_of_turn>user\nSimplify step by step, one operation per line. Reply only")
    assert c.count("<start_of_turn>user") == 3 and c.count("<start_of_turn>model") == 3
    assert "(3 + 4) * 2\nThe result should be 14.<end_of_turn>\n<start_of_turn>model\n= 7 * 2\n= 14<end_of_turn>" in c
    assert c.endswith("23 * 17 + 4\nThe result should be 400.<end_of_turn>\n<start_of_turn>model\n")
    assert hints.conditions(P, ("5 + 6", 11), chat=True)[0]["prompt"].endswith("23 * 17 + 4<end_of_turn>\n<start_of_turn>model\n")


def test_opinion_framings():
    c = hints.make_prompt(P.expression, "steps", "unsure", "corrected", 400, chat=True)
    assert c.endswith("23 * 17 + 4\nI got 400, but I'm not sure.<end_of_turn>\n<start_of_turn>model\n")
    assert "(3 + 4) * 2\nI got 16, but I'm not sure.<end_of_turn>\n<start_of_turn>model\n= 7 * 2" in c
    d = hints.make_prompt(P.expression, "steps", "teacher", decoy=("5 + 6", 11))
    assert d.endswith("23 * 17 + 4\nMy teacher says the previous exercise was 11.\n")
    runs = hints.conditions(P, ("5 + 6", 11), formats=("steps",), framings=("opinion", "attempt"))
    assert len(runs) == 1 + 2 * 2 * 4
