"""Synthetic builders shared by the tests (no circuit-tracer or model needed)."""
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch_geometric.data import Data

from gnn_interp import graph_data
from gnn_interp.graph_data import ERROR, FEATURE, LOGIT, TOKEN

N_LAYERS, N_POS, N_LOGIT, N_PCA, MAX_POS, VOCAB, D_MODEL = 3, 4, 3, 4, 8, 10, 16
TOKEN_CLASSES = torch.arange(VOCAB) % graph_data.N_TOKEN_CLASSES


def make_graph(rng: np.random.Generator, shift: float = 0.0, n_feat: int = 12,
               n_pos: int = N_POS) -> SimpleNamespace:
    """Lightweight fake of ``circuit_tracer.graph.Graph`` with the attributes graph_data reads.

    Node order: features | errors (n_layers x n_pos) | tokens | logits. Edges go from lower to
    higher node index (rows = targets). Feature activations are shifted by ``shift``.
    """
    n = n_feat + N_LAYERS * n_pos + n_pos + N_LOGIT
    adj = torch.from_numpy(rng.normal(size=(n, n)) * (rng.random((n, n)) < 0.15)).float().tril(-1)
    active = torch.stack([torch.from_numpy(rng.integers(0, N_LAYERS, n_feat)),
                          torch.from_numpy(rng.integers(0, n_pos, n_feat)),
                          torch.from_numpy(rng.integers(0, 20, n_feat))], 1)
    probs = torch.tensor(np.sort(rng.dirichlet(np.ones(N_LOGIT)))[::-1].copy()).float()
    return SimpleNamespace(
        adjacency_matrix=adj, cfg=SimpleNamespace(n_layers=N_LAYERS), n_pos=n_pos,
        selected_features=torch.arange(n_feat), logit_targets=list(range(N_LOGIT)),
        active_features=active, activation_values=torch.from_numpy(rng.normal(shift, 1, n_feat)).float(),
        input_tokens=torch.from_numpy(rng.integers(0, VOCAB, n_pos)), logit_probabilities=probs,
        logit_token_ids=torch.arange(N_LOGIT))


def make_layered_graph(rng: np.random.Generator, n_feat: int = 200, density: float = 0.3,
                       n_pos: int = N_POS) -> SimpleNamespace:
    """``make_graph`` with real attribution-graph structure: tokens feed features/errors/logits, and a
    feature or error at (layer l, pos p) feeds features at a later layer and position >= p, and the logits."""
    g = make_graph(rng, n_feat=n_feat, n_pos=n_pos)
    feat_layer, feat_pos = g.active_features[:, 0], g.active_features[:, 1]
    err_layer, err_pos = torch.arange(N_LAYERS).repeat_interleave(n_pos), torch.arange(n_pos).repeat(N_LAYERS)
    layer = torch.cat([feat_layer, err_layer, torch.full((n_pos,), -1), torch.full((N_LOGIT,), N_LAYERS)])
    pos = torch.cat([feat_pos, err_pos, torch.arange(n_pos), torch.full((N_LOGIT,), n_pos - 1)])
    is_feat_tgt = torch.arange(len(layer)) < n_feat
    is_logit = torch.arange(len(layer)) >= len(layer) - N_LOGIT
    allowed = ((is_feat_tgt | is_logit)[:, None] & (layer[:, None] > layer[None, :])
               & (pos[:, None] >= pos[None, :]) & ~is_logit[None, :])
    w = torch.from_numpy(rng.normal(size=allowed.shape) * (rng.random(allowed.shape) < density)).float()
    g.adjacency_matrix = w * allowed
    return g


def to_data(graph, label: int, rng: np.random.Generator, **kw):
    errs = torch.from_numpy(rng.random((N_LAYERS, N_POS))).float()
    return graph_data.graph_to_data(graph, label, errs, TOKEN_CLASSES, N_PCA, max_pos=MAX_POS, **kw)


def make_dataset(n_problems: int = 24, steps: int = 4, seed: int = 0) -> list:
    """``n_problems`` problem groups of ``steps`` graphs; incorrect steps (y=1) have higher activations."""
    rng = np.random.default_rng(seed)
    out = []
    for pid in range(n_problems):
        for s in range(steps):
            label = int(rng.random() < 0.5) if s else pid % 2  # both classes appear across problems
            d = to_data(make_graph(rng, shift=3.0 * label), label, rng)
            d.problem_id, d.step_idx = pid, s
            out.append(d)
    return out


def make_crv_data(i: int, label: int, rng) -> Data:
    """Hand-built graph: 3 feature, 2 error, 2 token, 1 logit nodes. Wrong steps are noisier."""
    types = torch.tensor([FEATURE] * 3 + [ERROR] * 2 + [TOKEN] * 2 + [LOGIT])
    n = len(types)
    src, dst = torch.randint(0, n - 1, (12,)), torch.randint(0, n, (12,))
    top = 0.9 - 0.4 * label + 0.05 * rng.standard_normal()
    a, b = int(rng.integers(10, 50)), int(rng.integers(10, 50))
    c = a + b + (int(rng.integers(1, 5)) if label else 0)
    return Data(
        x=torch.randn(n, 5), edge_index=torch.stack([src, dst]), edge_weight=torch.randn(12),
        node_type=types, layer_idx=torch.tensor([1, 5, 5, 2, 3, 0, 0, 27]), pos_idx=torch.zeros(n).long(),
        logit_probs=torch.tensor([[top, 0.05, 0.02, 0.01, 0.01]]), y=torch.tensor([float(label)]),
        problem_id=f"p{i // 2}", line=f"{a} + {b} = {c}", prev_line=f"{a} + 1 = {a + 1}",
        anchor_index=torch.tensor([n - 1]), w_scale=torch.tensor([2.0]),
    )


def make_crv_dataset(n: int = 60, seed: int = 0) -> list:
    """``n`` hand-built graphs, alternating labels, two per problem."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    return [make_crv_data(i, i % 2, rng) for i in range(n)]


# --------------------------------------------------------------------------------------------
# A fake calibration run and a fake model, for end-to-end tests of the dataset pipeline
# --------------------------------------------------------------------------------------------

# Token ids index this vocab (all < VOCAB, so TOKEN_CLASSES applies). Every problem is "2 + 3 + 1" = 6.
CALIB_VOCAB = ["<bos>", "2 + 3 + 1", "\n", "=", " 5", " +", " 1", " 7", " 6", "\n\n"]
SOLUTIONS = {"wrong": [3, 4, 5, 6, 2, 3, 7, 9],    # = 5 + 1 / = 7   (second step incorrect)
             "right": [3, 4, 5, 6, 2, 3, 8, 9],    # = 5 + 1 / = 6
             "restate": [3, 1, 2, 3, 8, 9]}        # =2 + 3 + 1 / = 6   (first step restates the problem)


def fake_tokenizer(vocab=CALIB_VOCAB) -> SimpleNamespace:
    return SimpleNamespace(decode=lambda ids: "".join(vocab[int(i)] for i in torch.as_tensor(ids).reshape(-1)))


class FakeLM:
    """Fake model: ``model(tokens)`` returns logits under which the token at position ``i`` has probability
    ``prob(i)`` (the rest spread evenly), so ``gemma.token_probs`` and ``experiments.step_confidence`` run
    unchanged on it."""

    cfg = SimpleNamespace(device="cpu")

    def __init__(self, vocab=CALIB_VOCAB):
        self.tokenizer, self.n_vocab = fake_tokenizer(vocab), len(vocab)

    @staticmethod
    def prob(i: int) -> float:
        return 0.3 + 0.6 * ((7 * i) % 5) / 4

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(1, x.shape[1], self.n_vocab)
        for i in range(1, x.shape[1]):
            p = self.prob(i)
            logits[0, i - 1] = math.log((1 - p) / (self.n_vocab - 1))
            logits[0, i - 1, int(x[0, i])] = math.log(p)
        return logits


def make_calibration_dir(root: Path, spec: dict[str, tuple[str, str]]) -> Path:
    """A ``class_balance``-style directory (``records/``, ``steps.jsonl``, ``generations.jsonl``) for problems
    ``{problem_id: (level, solution)}``, ``solution`` a key of ``SOLUTIONS``."""
    from gnn_interp import attribution, gemma, jsonl
    from gnn_interp.problems import Problem

    tok = fake_tokenizer()
    (root / "records").mkdir(parents=True)
    for pid, (level, solution) in spec.items():
        tokens = torch.tensor([0, 1, 2] + SOLUTIONS[solution])
        steps = [{"pos": s.pos, "line": s.line, "prev_line": s.prev_line, "error_norms": torch.rand(N_LAYERS, s.pos)}
                 for s in gemma.step_final_positions(tokens, tok, n_prompt=3)]
        rec = {"problem_id": pid, "prompt": "2 + 3 + 1\n", "tokens": tokens, "n_prompt": 3, "complete": True,
               "steps": steps}
        torch.save(rec, root / "records" / f"{pid}.pt")
        grades = attribution.label_record(rec, Problem(pid, "2 + 3 + 1", 6, 2, ""), tok)
        jsonl.append(root / "steps.jsonl", *({"problem_id": pid, "level": level, "step_idx": g.step_idx,
                                               "line": g.line, "label": g.label, "pos": s["pos"]}
                                              for g, s in zip(grades, steps)))
        jsonl.append(root / "generations.jsonl", {"problem_id": pid, "level": level, "expression": "2 + 3 + 1",
                                                   "answer": 6, "completion": tok.decode(tokens[3:]),
                                                   "complete": True})
    return root


def fake_build_graph(seed: int = 0, bad_positions=()):
    """Stand-in for ``attribution.build_graph``: a layered synthetic graph over ``tokens[:pos]`` whose rank-1
    logit is ``tokens[pos]`` (another token for ``pos`` in ``bad_positions``). ``.calls`` lists the positions."""
    rng = np.random.default_rng(seed)

    def build(model, tokens, pos, **kw):
        build.calls.append(pos)
        g = make_layered_graph(rng, n_feat=30, n_pos=pos)
        g.input_tokens = tokens[:pos].clone()
        top1 = (int(tokens[pos]) + 1) % VOCAB if pos in bad_positions else int(tokens[pos])
        g.logit_token_ids = torch.tensor([(top1 + k) % VOCAB for k in range(N_LOGIT)])
        return g

    build.calls = []
    return build
