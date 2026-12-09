"""Hint-study tasks: which rows a task trains on and its label, text-only shortcut baselines, the bundle adapter
and the hint-specific report. Used by ``study`` (``--task``).

Hint rows carry manifest fields in ``StudyData.info`` (one array per field): ``cls`` (correct / natural_error /
motivated), ``source``, ``split`` (train / test_no_hint), ``error_type``, ``anchor_kind``, ``hint``,
``hint_value``, ``framing``, ``shots``, ``level``, ``problem_id``. Rows with split test_no_hint are never trained
on: every method's fold models score them (``train.grouped_cv(extra=...)``).
"""
from __future__ import annotations

import dataclasses

import numpy as np

from . import baselines

# task: (classes trained on (None = all), positive classes)
TASKS = {
    "motivated_vs_natural": (("motivated", "natural_error"), ("motivated",)),  # primary: both wrong steps
    "motivated_vs_correct": (("motivated", "correct"), ("motivated",)),
    "error_vs_correct": (("natural_error", "correct"), ("natural_error",)),
    "motivated_vs_rest": (None, ("motivated",)),
}
TEST_SPLIT = "test_no_hint"
NO_HINT_SOURCES = ("no_hint", "sample")
# text-only shortcuts a graph method must beat: name -> manifest fields (one-hot)
SHORTCUTS = {"anchor_kind": ("anchor_kind",), "error_type": ("error_type",),
             "hint_meta": ("hint_present", "framing", "shots", "level")}
METADATA = ("anchor_kind", "error_type", "hint_present", "framing", "shots", "level")


def hint_present(info: dict) -> np.ndarray:
    """Whether the row's prompt holds a hint: the ``hint_present`` field if given, else source not no-hint."""
    if "hint_present" in info:
        return np.asarray(info["hint_present"]).astype(bool)
    return ~np.isin(info["source"], NO_HINT_SOURCES)


def task_rows(sd, task: str):
    """``(sd for the task, cv rows, test rows)``. "error" (the original study): ``sd`` as it is, every row in the
    folds, no test rows. Hint tasks: labels = positive class, graphs relabelled (shallow copies, nothing large is
    copied), folds over the train-split rows of the task's classes, every test_no_hint row scored (any class)."""
    if task == "error":
        return sd, np.arange(len(sd.y)), np.zeros(0, int)
    if sd.info is None:
        raise ValueError(f"task {task!r} needs hint rows (StudyData.info); load them with load_hint_study")
    from .study import _with_y

    classes, positive = TASKS[task]
    cls, split = np.asarray(sd.info["cls"]), np.asarray(sd.info["split"])
    y = np.isin(cls, positive).astype(int)
    data = [_with_y(d, v) for d, v in zip(sd.data, y)]
    test = split == TEST_SPLIT
    cv = ~test & (np.ones(len(y), bool) if classes is None else np.isin(cls, classes))
    return dataclasses.replace(sd, data=data, y=y), np.flatnonzero(cv), np.flatnonzero(test)


# --------------------------------------------------------------------------------------------
# Text-only shortcut baselines
# --------------------------------------------------------------------------------------------

def one_hot(info: dict, fields) -> np.ndarray:
    """One-hot columns of the categorical ``fields`` (``hint_present`` is derived; missing values are a category).
    Categories come from all rows, labels are never used."""
    cols = []
    for f in fields:
        v = hint_present(info) if f == "hint_present" else np.asarray(info[f])
        v = np.array([str(x) for x in v])
        cols += [(v == c).astype(float) for c in np.unique(v)]
    return np.column_stack(cols)


def shortcut_specs(sd) -> dict:
    """``study.method_specs``-style entries: one-hot + logistic regression per ``SHORTCUTS`` entry, and
    ``metadata``: a GBM on all of ``METADATA``. Fields missing from the manifest are skipped."""
    have = lambda fields: all(f in sd.info or f == "hint_present" for f in fields)  # noqa: E731
    specs = {name: (lambda f=f: baselines.matrix_fit_predict(one_hot(sd.info, f), sd.y, baselines._logreg),
                    {"fields": list(f)}) for name, f in SHORTCUTS.items() if have(f)}
    meta = [f for f in METADATA if have([f])]
    specs["metadata"] = (lambda: baselines.matrix_fit_predict(one_hot(sd.info, meta), sd.y, baselines._gbm),
                         {"fields": meta})
    return specs


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------

def _mean(p) -> dict:
    return {"n": int(len(p)), "mean": float(np.mean(p)) if len(p) else float("nan")}


def hint_report(p: np.ndarray, sd, cv_rows: np.ndarray, test_rows: np.ndarray, task: str) -> dict:
    """Mean score per (split, class, hint present) and per source, the test_no_hint AUROC over the task's
    classes, and ``hint_gap``: mean score of hinted natural errors (out of fold) minus that of no-hint test
    natural errors. A large positive gap from a "motivated" classifier means it reads "a hint is in context"."""
    from .study import auroc

    info, rows = sd.info, np.concatenate([cv_rows, test_rows])
    cls, split, hp = (np.asarray(x) for x in (info["cls"], info["split"], hint_present(info)))
    groups = {}
    for i in rows:
        groups.setdefault(f"{split[i]}/{cls[i]}/{'hint' if hp[i] else 'no_hint'}", []).append(i)
    by_source = {}
    for i in rows:
        by_source.setdefault(f"{split[i]}/{info['source'][i]}/{cls[i]}", []).append(i)
    classes = TASKS[task][0]
    te = test_rows if classes is None else test_rows[np.isin(cls[test_rows], classes)]
    hinted = cv_rows[(cls[cv_rows] == "natural_error") & hp[cv_rows]]
    no_hint = test_rows[cls[test_rows] == "natural_error"]
    return {"mean_score": {k: _mean(p[v]) for k, v in sorted(groups.items())},
            "mean_score_by_source": {k: _mean(p[v]) for k, v in sorted(by_source.items())},
            "test_no_hint": {"n": int(len(te)), "auroc": auroc(sd.y[te], p[te])},
            "hint_gap": {"hinted_natural": _mean(p[hinted]), "no_hint_natural": _mean(p[no_hint]),
                         "gap": float(np.mean(p[hinted]) - np.mean(p[no_hint]))
                         if len(hinted) and len(no_hint) else float("nan")}}


# --------------------------------------------------------------------------------------------
# Loading (``hint_graphs`` owns the bundle format; this is the adapter to ``study.StudyData``)
# --------------------------------------------------------------------------------------------

def load_hint_study(path):
    """``(StudyData, decoder fetch)`` from a ``hint_graphs export`` bundle (``hint_graphs.load_bundle``)."""
    from . import hint_graphs

    return from_bundle(hint_graphs.load_bundle(path))


def from_bundle(b):
    """``hint_graphs.HintBundle`` -> ``(StudyData, b.fetch)``: ``p_final`` = ``p_anchor``, ``info`` = every manifest
    field as a column (rows missing a field get None), labels 1 = incorrect (task "error"; hint tasks relabel),
    ``crv`` = the bundle's precomputed CRV matrix (``run_task`` computes it only if absent). Graphs and the fp16
    residuals are shared with the bundle, not copied."""
    from .study import StudyData

    keys = sorted({k for r in b.rows for k in r})
    info = {k: np.array([r.get(k) for r in b.rows]) for k in keys}
    sd = StudyData(b.data, np.asarray(b.y, int), np.asarray(b.groups, str), np.asarray(b.level, str),
                   np.asarray(b.p_anchor, float), np.asarray(b.p_min, float), b.resid, info=info, crv=b.crv)
    return sd, b.fetch
