"""Write-up figures, shared by both studies (arithmetic errors; motivated reasoning). No captions or titles
beyond panel names: the text around each figure explains it.

A result set is a ``Study`` (a ``study`` output directory: ``summary.json``, ``oof.jsonl``, ``cv/*.jsonl``; the
arithmetic-error study) or a ``Results`` (estimates and intervals only: the matched test of motivated reasoning, from
``figures/data/results.json``). Both expose ``methods`` (name -> estimate
and 95% interval), ``metric`` and ``deltas`` (ablations), so ``methods`` and ``ablations`` draw either study, or both
side by side, with the same code. ``roc`` and ``by_level`` need per-row scores (``Study`` only).

    python -m gnn_interp.figures --runs <runs dir with the study outputs> --hint figures/data/results.json \
        --out figures
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

# --------------------------------------------------------------------------------------------
# Names and colours (one colour per method family, the same in every figure)
# --------------------------------------------------------------------------------------------

TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
FAMILIES = {  # fixed order = colour slot order (validated categorical palette, adjacent pairs CVD-safe)
    "Ours (GNN)": "#257de0",
    "Graph statistics": "#f47230",
    "Activations": "#00b894",
    "Model confidence": "#f2a600",
    "Text only": "#ee7fac",
}
METHODS = {  # study method name -> (label, family)
    "graphconv": ("GraphConv (ours)", "Ours (GNN)"),
    "conf_min+graphconv": ("GraphConv + confidence (stacked)", "Ours (GNN)"),
    "crv": ("CRV, gradient boosting", "Graph statistics"),
    "crv_rf": ("CRV, random forest", "Graph statistics"),
    "crv_lr": ("CRV, logistic regression", "Graph statistics"),
    "crv_no_logit": ("CRV without logit statistics", "Graph statistics"),
    "graph_size": ("Graph size", "Graph statistics"),
    "probe": ("Linear probe, layer 18", "Activations"),
    "probe_sweep": ("Linear probe, best layer per fold", "Activations"),
    "probe_concat": ("Linear probe, layers 6-24", "Activations"),
    "conf_min": ("Least confident token", "Model confidence"),
    "conf_final": ("Final token confidence", "Model confidence"),
    "operands": ("Operands", "Text only"),
    "metadata": ("Prompt metadata", "Text only"),
    "hint_meta": ("Hint framing", "Text only"),
    "error_type": ("Error type", "Text only"),
    "anchor_kind": ("Anchor token kind", "Text only"),
    "text_gbm": ("Visible context (line + prompt variant)", "Text only"),
    "line_gbm": ("Written line", "Text only"),
    "eq": ("Line equals hinted number", "Text only"),
}
ABLATIONS = {  # method name -> label; each is compared with graphconv on the same fold seeds
    "deepsets": "No message passing (DeepSets)",
    "graphconv_shuffled_edges": "Shuffled edges",
    "deepsets_no_pca": "No message passing, no decoder PCA",
    "graphconv_no_pca": "No decoder PCA",
    "graphconv_random_pca": "Random decoder directions",
    "graphconv_no_logits": "No logit nodes",
    "graphconv_no_influence": "No influence features",
    "graphconv_no_position": "No layer / position embeddings",
    "graphconv_conv1": "1 layer",
    "graphconv_conv3": "3 layers",
    "graphconv_conv4": "4 layers",
    "graphconv_vn": "Virtual node",
}
KEY_METHODS = ("graphconv", ("crv", "crv_rf"), ("probe_sweep", "probe"), "operands", "conf_min")  # tuple: first present
LEVELS = ("easy", "medium", "hard", "xhard")


def style():
    """Quiet axes: no top/right spines, light grid, text in the text inks."""
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
        "lines.linewidth": 2, "lines.markersize": 7})


def _family_legend(ax, families, **kw):
    handles = [plt.Line2D([], [], marker="o", ls="", color=FAMILIES[f], label=f) for f in FAMILIES if f in families]
    ax.legend(handles=handles, **kw)


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------

def auroc(y, p) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def _read_jsonl(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def balanced_subset(full_oof: list[dict]) -> list[dict]:
    """The rows ``study --balance-levels`` keeps (``study.balanced_rows``, seed 0) of the full error study's rows:
    rebuilds an unfinished balanced run's labels, which only its final ``oof.jsonl`` would hold."""
    from types import SimpleNamespace

    from .study import balanced_rows

    sd = SimpleNamespace(level=np.array([r["level"] for r in full_oof]), y=np.array([r["y"] for r in full_oof]))
    return [full_oof[i] for i in balanced_rows(sd)]


@dataclass
class Study:
    """One ``study`` output directory. ``oof`` rows follow the study's order: the cross-validated rows, then any
    held-out test rows (hint tasks). A study still running has no ``oof.jsonl``: pass ``rows`` (its cross-validated
    rows' ``y``, ``problem_id`` and ``level``, e.g. ``balanced_subset``); scores then come from the fold checkpoints
    and ``summary.json`` covers only the methods that finished."""
    name: str
    path: Path
    summary: dict = field(repr=False)
    oof: list[dict] = field(repr=False)
    complete: bool = True
    metric = "AUROC"

    @classmethod
    def load(cls, name: str, path, rows: list[dict] | None = None) -> "Study":
        path = Path(path)
        summary = json.loads((path / "summary.json").read_text())
        if (path / "oof.jsonl").exists():
            return cls(name, path, summary, _read_jsonl(path / "oof.jsonl"))
        if rows is None:
            raise FileNotFoundError(f"{path}/oof.jsonl (unfinished study: pass rows)")
        assert len(rows) == summary["meta"]["n_rows"], (len(rows), summary["meta"]["n_rows"])
        return cls(name, path, summary, rows, complete=False)

    @property
    def n_cv(self) -> int:
        return self.summary["meta"]["n_rows"]

    @property
    def y(self) -> np.ndarray:
        return np.array([r["y"] for r in self.oof[:self.n_cv]])

    @property
    def groups(self) -> np.ndarray:
        return np.array([r["problem_id"] for r in self.oof[:self.n_cv]])

    @property
    def methods(self) -> dict:
        return self.summary["methods"]

    def has(self, name: str) -> bool:
        return name in self.methods

    def first(self, names) -> str | None:
        """``names`` if a string, else its first method this study has."""
        names = (names,) if isinstance(names, str) else names
        return next((n for n in names if self.has(n)), None)

    def deltas(self, names=None) -> list[dict]:
        return ablation_deltas(self, names)

    def scores(self, name: str) -> np.ndarray:
        """Out-of-fold scores of the cross-validated rows, averaged over every fold seed the method ran."""
        if self.complete:
            return np.array([r[name] for r in self.oof[:self.n_cv]])
        return np.mean(list(self.seed_scores(name).values()), 0)

    def seed_scores(self, name: str) -> dict[int, np.ndarray]:
        """Out-of-fold scores per fold seed, rebuilt from the method's fold checkpoint (``cv/<name>-<hash>.jsonl``;
        if several configurations exist, the largest file)."""
        files = sorted(self.path.glob(f"cv/{name}-*.jsonl"), key=lambda p: p.stat().st_size)
        if not files:
            raise FileNotFoundError(f"{self.path}/cv/{name}-*.jsonl")
        with open(files[-1]) as f:
            rows = [json.loads(line) for line in f]
        cv_rows = np.unique(np.concatenate([r["te"] for r in rows]))
        pos = {int(i): j for j, i in enumerate(cv_rows)}
        out = {}
        for r in rows:
            p = out.setdefault(r["seed"], np.full(len(cv_rows), np.nan))
            p[[pos[i] for i in r["te"]]] = r["p"]
        return {s: p for s, p in sorted(out.items()) if not np.isnan(p).any()}  # complete seeds only


def paired_bootstrap(y, a, b, groups, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """AUROC(a) - AUROC(b) and its 95% interval, resampling problems (not rows) with replacement."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    rows = {g: np.flatnonzero(groups == g) for g in uniq}
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([rows[g] for g in rng.choice(uniq, len(uniq))])
        diffs.append(auroc(y[idx], a[idx]) - auroc(y[idx], b[idx]))
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    return auroc(y, a) - auroc(y, b), float(lo), float(hi)


def ablation_deltas(study: Study, names=None, reference: str = "graphconv") -> list[dict]:
    """Each ablation's AUROC minus ``reference``'s, both averaged over the ablation's fold seeds (seed-matched),
    with a paired problem-bootstrap interval. ``names``: default every ``ABLATIONS`` entry the study ran."""
    names = [n for n in (names or ABLATIONS) if study.has(n) or list(study.path.glob(f"cv/{n}-*.jsonl"))]
    ref = study.seed_scores(reference)
    out = []
    for n in names:
        abl = study.seed_scores(n)
        seeds = sorted(set(abl) & set(ref))
        if not seeds:
            continue
        a, b = np.mean([abl[s] for s in seeds], 0), np.mean([ref[s] for s in seeds], 0)
        d, lo, hi = paired_bootstrap(study.y, a, b, study.groups)
        out.append({"method": n, "label": ABLATIONS.get(n, n), "seeds": seeds, "delta": d, "lo": lo, "hi": hi,
                    "auroc": auroc(study.y, a), "reference_auroc": auroc(study.y, b)})
    return out


@dataclass
class Results:
    """Estimates with 95% intervals but no per-row scores. ``methods``: name -> {"auroc", "auroc_ci95"} (interval
    None if not reported); ``_deltas``: ablation rows as ``ablation_deltas`` gives them (``seeds`` None)."""
    name: str
    methods: dict
    metric: str = "Within-problem AUROC"
    _deltas: list = field(default_factory=list, repr=False)

    def has(self, name: str) -> bool:
        return name in self.methods

    def deltas(self, names=None) -> list[dict]:
        return [d for d in self._deltas if names is None or d["method"] in names]


def _est(v) -> dict:
    """``{"value", "lo", "hi"}`` or ``{"concordance", "ci"}`` (results.json) -> ``{"auroc", "auroc_ci95"}``."""
    if "concordance" in v:
        return {"auroc": v["concordance"], "auroc_ci95": v["ci"]}
    return {"auroc": v["value"], "auroc_ci95": [v["lo"], v["hi"]]}


def _methods(block: dict, suffix: str = "/train") -> dict:
    """Method estimates of a results.json block: ``<method><suffix>`` keys (and ``eq``), differences skipped."""
    out = {}
    for k, v in block.items():
        if isinstance(v, dict) and " - " not in k and (k.endswith(suffix) or k == "eq"):
            out[k.split("/")[0]] = _est(v.get("conc", v))
    return out


def hint_results(path, phase2: Study | None = None) -> dict[str, Results]:
    """The matched test of motivated reasoning (``results.json``) as panels: "matched" (every natural error, within
    problem, detectors retrained on matched rows; with the no-PCA ablation), "same_prompt", "phase2_within"
    (phase-2-trained detectors scored within problem), "other" (bends vs non-restored natural errors), "strict" / "strict_framing" (bends vs
    restored natural errors whose dropped term reappears, within problem / within problem and framing) and "phase2_pooled" (pooled AUROC of the phase-2 study; intervals from ``phase2``'s
    summary if given). ``differences``: GraphConv - visible context per design, for ``differences``."""
    r = json.loads(Path(path).read_text())
    line, strict = r["written_line_baseline"], r["restored_term_reappears"]
    nopca = r["no_decoder_pca"]["same_problem"]["graphconv_no_pca/train - graphconv/train"]
    out = {
        "matched": Results("All natural errors", _methods(r["matched_within_problem"]) | _methods(line["same_problem"]),
                           _deltas=[{"method": "graphconv_no_pca", "seeds": None, "delta": nopca["value"],
                                     "lo": nopca["lo"], "hi": nopca["hi"]}]),
        "same_prompt": Results("Identical prompts", _methods(r["matched_same_prompt"]) | _methods(line["same_prompt"]),
                               "Within-prompt AUROC"),
        "phase2_within": Results("Phase-2-trained, within problem",
                                 {k.split("/")[0]: _est(v) for k, v in r["phase2_trained_on_matched"].items()
                                  if k.endswith("/test/same_problem")}),
        "other": Results("Non-restored natural errors", _methods(r["restored_vs_other_natural_errors"]["other"])),
        "strict": Results("Restored natural errors", _methods(strict["problem"])),
        "strict_framing": Results("Restored natural errors, same framing", _methods(strict["problem x framing"]),
                                  "Within-problem-and-framing AUROC"),
    }
    pooled = {k: {"auroc": v, "auroc_ci95": phase2.methods[k]["auroc_ci95"] if phase2 and phase2.has(k) else None}
              for k, v in r["phase2_pooled_auroc"].items() if isinstance(v, (int, float))}
    out["phase2_pooled"] = Results("Phase 2, across problems", pooled, "AUROC, pooled across problems")
    rob = r["excluding_problems_reached_without_hint"]
    diffs = [("All matched rows", r["matched_within_problem"]["graphconv/train - text_gbm/train"]),
             ("Identical prompts only", r["matched_same_prompt"]["graphconv/train - text_gbm/train"]),
             ("Excluding problems solved to the hint without one", rob["clean"]["same_problem"]["graphconv - text"]),
             ("Bends vs restored errors", strict["problem"]["graphconv - text"]),
             ("Bends vs restored errors, same framing", strict["problem x framing"]["graphconv - text"])]
    out["differences"] = [(label, _est(v)) for label, v in diffs]
    return out


# --------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------

def _main_methods(study) -> list[str]:
    return [n for n in study.methods if n in METHODS]


def methods(studies: list, names=None, panel_titles: bool = True) -> plt.Figure:
    """AUROC with its 95% problem-bootstrap interval for every baseline and our GNN, one panel per study, methods in
    the same rows across panels: grouped by family (ours on top), then by AUROC in the first study that ran them.
    Dashed line: chance."""
    names = names or list(dict.fromkeys(n for s in studies for n in _main_methods(s)))
    fam = list(FAMILIES)
    first_auroc = lambda n: next(s.methods[n]["auroc"] for s in studies if s.has(n))  # noqa: E731
    names = sorted(names, key=lambda n: (-fam.index(METHODS[n][1]), first_auroc(n)))  # bottom-up
    fig, axes = plt.subplots(1, len(studies), sharey=True, sharex=True, squeeze=False,
                             figsize=(3.4 * len(studies) + 2.4, 0.32 * len(names) + 1.1))
    for ax, s in zip(axes[0], studies):
        for i, n in enumerate(names):
            if not s.has(n):
                continue
            m, color = s.methods[n], FAMILIES[METHODS[n][1]]
            if m["auroc_ci95"] is not None:
                ax.plot(m["auroc_ci95"], [i, i], color=color, solid_capstyle="round")
            ax.plot(m["auroc"], i, "o", color=color, mec="white", mew=1)
        ax.axvline(0.5, color=MUTED, ls="--", lw=1)
        ax.set_xlabel(s.metric)
        ax.grid(axis="y", visible=False)
        if panel_titles and len(studies) > 1:
            ax.set_title(s.name, fontsize=10, loc="left")
    ax0 = axes[0][0]
    ax0.set_yticks(range(len(names)), [METHODS[n][0] for n in names])
    for t, n in zip(ax0.get_yticklabels(), names):
        t.set_color(TEXT)
        t.set_fontweight("bold" if n == "graphconv" else "normal")
    _family_legend(fig, {METHODS[n][1] for n in names}, loc="upper center", ncol=5,  # below the x-axis labels (0.6 in under the axes)
                   bbox_to_anchor=(0.5, axes[0][0].get_position().y0 - 0.6 / fig.get_figheight()),
                   fontsize=9, handletextpad=0.2, columnspacing=1.2)
    return fig


def ablations(studies: list, names=None) -> plt.Figure:
    """Change in AUROC from GraphConv for each ablation, seed-matched, with paired 95% intervals; one panel per study.
    Filled marker: interval excludes zero."""
    deltas = {s.name: {d["method"]: d for d in s.deltas(names)} for s in studies}
    rows = list(dict.fromkeys(m for d in deltas.values() for m in d))
    first = deltas[studies[0].name]
    rows.sort(key=lambda m: -first[m]["delta"] if m in first else 0)
    fig, axes = plt.subplots(1, len(studies), sharey=True, sharex=True, squeeze=False,
                             figsize=(3.4 * len(studies) + 2.4, 0.34 * len(rows) + 1.1))
    color = FAMILIES["Ours (GNN)"]
    for ax, s in zip(axes[0], studies):
        for i, m in enumerate(rows):
            if (d := deltas[s.name].get(m)) is None:
                continue
            sig = d["lo"] > 0 or d["hi"] < 0
            ax.plot([d["lo"], d["hi"]], [i, i], color=color, solid_capstyle="round")
            ax.plot(d["delta"], i, "o", color=color, mfc=color if sig else "white", mew=2)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_xlabel(f"{s.metric} change from GraphConv")
        ax.grid(axis="y", visible=False)
        if len(studies) > 1:
            ax.set_title(s.name, fontsize=10, loc="left")
    counts = [len(d["seeds"]) for v in deltas.values() for d in v.values() if d["seeds"]]
    most = max(set(counts), key=counts.count) if counts else None  # the usual seed count; others are flagged
    n_seeds = {m: min([len(v[m]["seeds"]) for v in deltas.values() if m in v and v[m]["seeds"]], default=most)
               for m in rows}
    axes[0][0].set_yticks(range(len(rows)), [ABLATIONS.get(m, m) + (f", {n_seeds[m]} seed{'s' * (n_seeds[m] > 1)}"
                                                                     if n_seeds[m] != most else "") for m in rows],
                          color=TEXT)
    return fig


def roc(studies: list[Study], names=KEY_METHODS) -> plt.Figure:
    """ROC curves of GraphConv and the strongest baseline of each family, one panel per study."""
    fig, axes = plt.subplots(1, len(studies), figsize=(3.6 * len(studies), 3.6), squeeze=False)
    for ax, s in zip(axes[0], studies):
        for n in filter(None, (s.first(k) for k in names)):
            fpr, tpr, _ = roc_curve(s.y, s.scores(n))
            ax.plot(fpr, tpr, color=FAMILIES[METHODS[n][1]], lw=2 if n == "graphconv" else 1.5,
                    label=f"{METHODS[n][0]} ({s.methods[n]['auroc']:.2f})")
        ax.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1)
        ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1), aspect="equal")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8, handlelength=1.2)
        if len(studies) > 1:
            ax.set_title(s.name, fontsize=10, loc="left")
    return fig


def by_level(studies: list[Study], names=KEY_METHODS) -> plt.Figure:
    """AUROC within each difficulty level (number of operators), one panel per study."""
    fig, axes = plt.subplots(1, len(studies), sharey=True, figsize=(3.4 * len(studies) + 1.6, 3.2), squeeze=False)
    for ax, s in zip(axes[0], studies):
        for n in filter(None, (s.first(k) for k in names)):
            lv = s.methods[n]["by_level"]
            levels = [x for x in LEVELS if x in lv]
            ax.plot(levels, [lv[x] for x in levels], "o-", color=FAMILIES[METHODS[n][1]], mec="white", mew=1.5,
                    label=METHODS[n][0])
        ax.axhline(0.5, color=MUTED, ls="--", lw=1)
        ax.set_xlabel("Difficulty level")
        ax.grid(axis="x", visible=False)
        if len(studies) > 1:
            ax.set_title(s.name, fontsize=10, loc="left")
    axes[0][0].set_ylabel("AUROC within level")
    axes[0][-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8.5)
    return fig


def differences(rows: list[tuple[str, dict]], xlabel: str) -> plt.Figure:
    """One paired difference per row (label, {"auroc", "auroc_ci95"}), with its 95% interval; filled: excludes 0."""
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(rows) + 1.0))
    color = FAMILIES["Ours (GNN)"]
    for i, (_, d) in enumerate(rows):
        lo, hi = d["auroc_ci95"]
        ax.plot([lo, hi], [i, i], color=color, solid_capstyle="round")
        ax.plot(d["auroc"], i, "o", color=color, mfc=color if lo > 0 or hi < 0 else "white", mew=2)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(rows)), [label for label, _ in rows], color=TEXT)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    return fig


# --------------------------------------------------------------------------------------------
# All figures
# --------------------------------------------------------------------------------------------

STUDIES = {  # key -> (panel name, directory under --runs)
    "error": ("Arithmetic errors", "gnn-full/study_balanced"),
    "error_full": ("Arithmetic errors (all rows)", "gnn-full/study"),
}
PHASE2 = "runpod/gnn-hg-full/phase2/hint_study2/motivated_vs_natural"  # only for the phase-2 pooled intervals
HINT_DETECTORS = ("graphconv", "crv_rf", "probe", "text_gbm", "line_gbm")


def write_all(runs: Path, out: Path, hint: Path | None = None, fmt: str = "png") -> list[Path]:
    """Every figure for the error studies found under ``runs`` and the hint ``results.json``; returns the paths."""
    style()
    out.mkdir(parents=True, exist_ok=True)
    st = {}
    for k, (name, d) in STUDIES.items():
        if (runs / d / "summary.json").exists():
            rows = None
            if k == "error" and not (runs / d / "oof.jsonl").exists():  # balanced run still going
                rows = balanced_subset(_read_jsonl(runs / STUDIES["error_full"][1] / "oof.jsonl"))
            st[k] = Study.load(name, runs / d, rows)
    figs = {}
    if hint and Path(hint).exists():
        phase2 = Study.load("phase 2", runs / PHASE2) if (runs / PHASE2 / "oof.jsonl").exists() else None
        h = hint_results(hint, phase2)
        st["hint"] = dataclasses.replace(h["matched"], name="Motivated reasoning")
        retrained = dataclasses.replace(h["matched"], name="Retrained on matched rows, within problem")
        figs["hint_collapse"] = methods([h["phase2_pooled"], h["phase2_within"], retrained], HINT_DETECTORS)
        figs["hint_all"] = methods([h["matched"]], HINT_DETECTORS)
        figs["hint_subsets"] = methods([h["matched"], h["other"], h["strict"]], HINT_DETECTORS)
        figs["hint_strict"] = methods([h["strict"], h["strict_framing"]], HINT_DETECTORS)
        figs["hint_differences"] = differences(h["differences"], "GraphConv minus visible context (within-group AUROC)")
    both = [st[k] for k in ("error", "hint") if k in st]
    figs |= {"methods": methods(both), "ablations": ablations(both)}
    for k, s in st.items():
        figs[f"methods_{k}"] = methods([s])
        if s.deltas():
            figs[f"ablations_{k}"] = ablations([s])
        if isinstance(s, Study):
            figs[f"roc_{k}"], figs[f"by_level_{k}"] = roc([s]), by_level([s])
    paths = []
    for name, fig in figs.items():
        paths.append(out / f"{name}.{fmt}")
        fig.savefig(paths[-1])
        plt.close(fig)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True, help="directory holding the study outputs (see STUDIES)")
    ap.add_argument("--hint", type=Path, help="the matched hint test's results.json (figures/data)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--format", default="png", choices=["png", "pdf", "svg"])
    a = ap.parse_args(argv)
    for p in write_all(a.runs, a.out, a.hint, a.format):
        print(p)


if __name__ == "__main__":
    main()
