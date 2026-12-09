"""transcoders: key/layout mapping (threshold included), the prepared set loading through circuit-tracer's own
loader, and the verify maths, on tiny fake safetensors / npz files (no downloads)."""
import json
import shutil

import numpy as np
import pytest
import torch

from gnn_interp import transcoders as T

pytest.importorskip("circuit_tracer")
from safetensors.torch import load_file, save_file  # noqa: E402

D_MODEL, D_SAE, N = 4, 6, 3
BASE_REPO = "google/gemma-scope-2b-pt-transcoders"


def raw(seed: int, enc_t: bool = False) -> dict[str, torch.Tensor]:
    """A raw layer; ``enc_t``: GemmaScope npz orientation (W_enc is (d_model, d_sae))."""
    g = torch.Generator().manual_seed(seed)
    p = {"W_enc": torch.randn(D_SAE, D_MODEL, generator=g), "W_dec": torch.randn(D_SAE, D_MODEL, generator=g),
         "b_enc": torch.randn(D_SAE, generator=g), "b_dec": torch.randn(D_MODEL, generator=g),
         "threshold": torch.rand(D_SAE, generator=g) + 0.5}
    if enc_t:
        p["W_enc"] = p["W_enc"].T.contiguous()
    return p


@pytest.fixture
def hub(tmp_path):
    """Fake hub: the alt repo (a fine-tune: base + small noise, layer 2 scrambled) and the base npz files."""
    alt, base = tmp_path / "hub_alt", tmp_path / "hub_base"
    alt.mkdir(), base.mkdir()
    init = [f"hf://{BASE_REPO}/layer_{i}/width_16k/average_l0_7{i}/params.npz" for i in range(N)]
    (alt / T.ALT_CONFIG).write_text(json.dumps({"transcoders": init, **T.HOOKS, "model_kind": "transcoder_set"}))
    for i in range(N):
        b = raw(i, enc_t=True)
        path = base / f"layer_{i}/width_16k/average_l0_7{i}/params.npz"
        path.parent.mkdir(parents=True)
        np.savez(path, **{k: v.numpy() for k, v in b.items()})
        a = {k: v + 0.01 * torch.randn_like(v) for k, v in b.items()}
        a["W_enc"] = a["W_enc"].T.contiguous()  # the alt set stores (d_sae, d_model)
        if i == 2:
            a["W_dec"], a["W_enc"] = torch.randn_like(a["W_dec"]), torch.randn_like(a["W_enc"])
        save_file(a, str(alt / T.alt_filename(i)))
    calls = []

    def download(repo, filename, revision, local_dir):
        calls.append((repo, filename, revision))
        src = (alt if repo == T.ALT_REPO else base) / filename
        dst = local_dir / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst)
        return dst

    download.calls = calls
    return download


def test_to_circuit_tracer_maps_keys_and_orientation():
    p = raw(0)
    out = T.to_circuit_tracer(p)
    assert set(out) == {"W_enc", "W_dec", "b_enc", "b_dec", "activation_function.threshold"}
    assert torch.equal(out["activation_function.threshold"], p["threshold"])
    assert torch.equal(T.to_circuit_tracer(raw(0, enc_t=True))["W_enc"], out["W_enc"])  # npz layout transposed
    with pytest.raises(ValueError):
        T.to_circuit_tracer({k: v for k, v in p.items() if k != "threshold"})
    with pytest.raises(ValueError):
        T.to_circuit_tracer({**p, "W_dec": p["W_dec"].T})


def test_prepare_is_idempotent_and_loads_as_jumprelu_via_circuit_tracer(hub, tmp_path):
    from circuit_tracer.transcoder.activation_functions import JumpReLU

    out = T.prepare_alt_set(tmp_path / "set", download=hub)
    assert sorted(p.name for p in out.iterdir()) == ["config.yaml"] + [f"layer_{i}.safetensors" for i in range(N)]
    assert all(rev == T.ALT_REVISION for repo, _, rev in hub.calls)
    n = len(hub.calls)
    assert T.prepare_alt_set(out, download=hub) == out and len(hub.calls) == n  # nothing downloaded again
    with pytest.raises(ValueError):
        T.prepare_alt_set(out, revision="other", download=hub)

    ts = T.load_local_set(out, torch.device("cpu"))
    assert len(ts) == N and ts.feature_input_hook == "ln2.hook_normalized"
    assert ts.feature_output_hook == "hook_mlp_out" and ts.scan_name == f"{T.ALT_REPO}@{T.ALT_REVISION}"
    stored = load_file(str(out / "layer_1.safetensors"))
    tc = ts[1]
    assert isinstance(tc.activation_function, JumpReLU)
    torch.testing.assert_close(tc.activation_function.threshold.data, stored["activation_function.threshold"])
    x = torch.randn(5, D_MODEL)
    pre = x @ stored["W_enc"].T + stored["b_enc"]
    torch.testing.assert_close(tc.encode(x), pre * (pre > stored["activation_function.threshold"]))
    torch.testing.assert_close(tc.W_dec, stored["W_dec"])  # lazy decoder reads the converted file


def test_prepare_resumes_after_a_partial_run(hub, tmp_path):
    out = T.prepare_alt_set(tmp_path / "set", download=hub)
    (out / "config.yaml").unlink()
    (out / "layer_2.safetensors").unlink()
    hub.calls.clear()
    T.prepare_alt_set(out, download=hub)
    assert [f for _, f, _ in hub.calls] == [T.ALT_CONFIG, T.alt_filename(2)]


def test_compare_layer_maths():
    b = T.to_circuit_tracer(raw(0))
    same = T.compare_layer(b, b)
    assert same["dec_cos_mean"] == pytest.approx(1) and same["enc_frac_cos_below_0.5"] == 0
    assert same["dec_rel_change"] == 0 and same["threshold_rel_change"] == 0 and not same["flag"]
    a = {**b, "W_dec": 2 * b["W_dec"], "activation_function.threshold": b["activation_function.threshold"] + 0.1}
    a["W_enc"] = b["W_enc"].clone()
    a["W_enc"][:3] *= -1  # half the encoder directions flipped
    r = T.compare_layer(a, b)
    assert r["dec_cos_mean"] == pytest.approx(1) and r["dec_rel_change"] == pytest.approx(1)
    assert r["dec_norm_ratio_median"] == pytest.approx(2)
    assert r["enc_cos_mean"] == pytest.approx(0) and r["enc_frac_cos_below_0.5"] == 0.5 and r["flag"]
    assert r["threshold_mean_abs_change"] == pytest.approx(0.1)


def test_verify_flags_the_scrambled_layer(hub, tmp_path):
    rep = T.verify(tmp_path / "verify.json", download=hub)
    assert rep["flagged"] == [2] and not rep["ok"]
    assert all(r["dec_cos_mean"] > 0.99 and r["enc_cos_mean"] > 0.99 for r in rep["layers"][:2])
    assert json.loads((tmp_path / "verify.json").read_text())["flagged"] == [2]
    assert (BASE_REPO, "layer_1/width_16k/average_l0_71/params.npz", None) in hub.calls
    assert T.verify(layers=[0], download=hub)["ok"]


def test_load_set_rejects_unknown_names():
    with pytest.raises(ValueError):
        T.load_set("nope")
