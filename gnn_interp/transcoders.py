"""Transcoder sets by name, and the instruct-fine-tuned GemmaScope set for ``gemma-2-2b-it``.

    gemmascope   ``mntss/gemma-scope-transcoders``: GemmaScope 2B transcoders, trained on the base model
    instruct_ft  GemmaScope 2B transcoders re-fit on ``gemma-2-2b-it`` activations (JumpReLU), ``ALT_REPO`` at
                 ``ALT_REVISION``; only its ``finetuned_layer_{L}.safetensors`` weights and ``gemmascope_config.json``
                 are downloaded (no code, no pickle)

    python -m gnn_interp.transcoders prepare [--dir DIR]                     # convert once (idempotent)
    python -m gnn_interp.transcoders verify  [--out verify.json] [--layers 0 5]  # vs the GemmaScope init, CPU

``prepare_alt_set`` rewrites each layer in the layout circuit-tracer's generic ``load_transcoder`` reads: keys
``W_enc, W_dec`` (both ``(d_sae, d_model)``), ``b_enc, b_dec`` and ``activation_function.threshold`` (without that
key circuit-tracer silently uses ReLU), plus a ``config.yaml``. ``load_set`` loads either set as a ``TranscoderSet``.
Note: for some layers the alt set started from a different GemmaScope L0 variant than ``mntss`` (its
``gemmascope_config.json``), so feature ids are not comparable between the sets.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

GEMMASCOPE = "mntss/gemma-scope-transcoders"
ALT_REPO = "siddharthmb/2026.TA.gemma2_2b_gemmascope_transcoders_instruct_ft_all"
ALT_REVISION = "f7a9f6e2d1954de3bac92a05727142cc66229d86"
ALT_CONFIG = "gemmascope_config.json"
SETS = ("gemmascope", "instruct_ft")
HOOKS = {"feature_input_hook": "ln2.hook_normalized", "feature_output_hook": "hook_mlp_out"}
RAW_KEYS = {"W_enc", "W_dec", "b_enc", "b_dec", "threshold"}
MIN_COSINE = 0.8  # verify flags a layer whose mean encoder or decoder cosine to its init is below this


def default_dir(name: str = "instruct_ft") -> Path:
    """Where ``prepare_alt_set`` writes: ``$GNN_TRANSCODERS_DIR/<name>`` (default ``~/.cache/gnn_interp/transcoders``)."""
    return Path(os.environ.get("GNN_TRANSCODERS_DIR", Path.home() / ".cache" / "gnn_interp" / "transcoders")) / name


def alt_filename(layer: int) -> str:
    return f"finetuned_layer_{layer}.safetensors"


def _download(repo: str, filename: str, revision: str | None, local_dir: Path) -> Path:
    """One file of ``repo`` at ``revision`` into ``local_dir`` (tests replace this)."""
    from huggingface_hub import snapshot_download

    snapshot_download(repo, revision=revision, allow_patterns=[filename], local_dir=local_dir)
    path = Path(local_dir) / filename
    if not path.exists():
        raise FileNotFoundError(f"{filename} not in {repo}@{revision}")
    return path


def to_circuit_tracer(params: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Raw ``{W_enc, W_dec, b_enc, b_dec, threshold}`` -> circuit-tracer's ``load_transcoder`` state dict (float32).

    ``W_enc`` may be ``(d_sae, d_model)`` (as stored by the alt set) or GemmaScope's ``(d_model, d_sae)``; both
    come out ``(d_sae, d_model)`` (``encode`` is ``F.linear(x, W_enc)``). ``threshold`` becomes
    ``activation_function.threshold``.
    """
    if set(params) != RAW_KEYS:
        raise ValueError(f"expected keys {sorted(RAW_KEYS)}, got {sorted(params)}")
    d_sae, d_model = len(params["b_enc"]), len(params["b_dec"])
    enc = params["W_enc"]
    if d_sae != d_model and tuple(enc.shape) == (d_model, d_sae):
        enc = enc.T
    out = {"W_enc": enc, "W_dec": params["W_dec"], "b_enc": params["b_enc"], "b_dec": params["b_dec"],
           "activation_function.threshold": params["threshold"]}
    shapes = {"W_enc": (d_sae, d_model), "W_dec": (d_sae, d_model), "activation_function.threshold": (d_sae,)}
    for k, s in shapes.items():
        if tuple(out[k].shape) != s:
            raise ValueError(f"{k}: shape {tuple(out[k].shape)}, expected {s}")
    return {k: v.float().contiguous() for k, v in out.items()}


def prepare_alt_set(out_dir: str | Path | None = None, repo: str = ALT_REPO, revision: str = ALT_REVISION,
                    download=None) -> Path:
    """Download (pinned) and convert the alt set into ``out_dir`` (``layer_{L}.safetensors`` + ``config.yaml``);
    return ``out_dir``. Idempotent and resumable: converted layers are kept, ``config.yaml`` is written last. Peak
    disk: the converted set (~7.7 GB) + one raw layer."""
    import yaml
    from safetensors.torch import load_file, save_file

    download = download or _download
    out_dir = Path(out_dir or default_dir())
    if (out_dir / "config.yaml").exists():
        cfg = yaml.safe_load((out_dir / "config.yaml").read_text())
        if cfg["source"] != {"repo": repo, "revision": revision}:
            raise ValueError(f"{out_dir} holds {cfg['source']}, not {repo}@{revision}; use another directory")
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        src = json.loads(download(repo, ALT_CONFIG, revision, Path(tmp)).read_text())
        if {k: src.get(k) for k in HOOKS} != HOOKS:
            raise ValueError(f"unexpected hooks in {ALT_CONFIG}: {[src.get(k) for k in HOOKS]}")
        for layer in range(len(src["transcoders"])):
            dst = out_dir / f"layer_{layer}.safetensors"
            if dst.exists():
                continue
            raw = download(repo, alt_filename(layer), revision, Path(tmp))
            save_file(to_circuit_tracer(load_file(raw)), str(out_dir / f".{dst.name}.part"))
            os.replace(out_dir / f".{dst.name}.part", dst)
            raw.unlink()
            print(f"instruct_ft: layer {layer} converted", flush=True)
    cfg = {"model_name": "google/gemma-2-2b-it", "model_kind": "transcoder_set", **HOOKS,
           "scan_name": f"{repo}@{revision}", "source": {"repo": repo, "revision": revision},
           "init": src["transcoders"],
           "transcoders": [f"layer_{i}.safetensors" for i in range(len(src["transcoders"]))]}
    (out_dir / "config.yaml.part").write_text(yaml.safe_dump(cfg, sort_keys=False))
    os.replace(out_dir / "config.yaml.part", out_dir / "config.yaml")
    return out_dir


def load_local_set(path: str | Path, device=None, dtype: torch.dtype = torch.float32, lazy_encoder: bool = False,
                   lazy_decoder: bool = True):
    """``TranscoderSet`` from a ``prepare_alt_set`` directory, via circuit-tracer's own config loader."""
    import yaml
    from circuit_tracer.utils.hf_utils import load_transcoders

    path = Path(path)
    cfg = yaml.safe_load((path / "config.yaml").read_text())
    # local paths and no "repo_id": circuit-tracer then uses its generic safetensors loader (no gemma-scope special case)
    cfg = {k: v for k, v in cfg.items() if k not in ("repo_id", "init", "source")}
    cfg["transcoders"] = [str(path / p) for p in cfg["transcoders"]]
    return load_transcoders(cfg, device, dtype, lazy_encoder, lazy_decoder)


def load_set(name: str, device=None, dtype: torch.dtype = torch.float32, lazy_encoder: bool = False,
             lazy_decoder: bool = True):
    """The named ``TranscoderSet`` (``SETS``); ``instruct_ft`` is prepared on first use (``default_dir``)."""
    if name == "gemmascope":
        from circuit_tracer.utils.hf_utils import load_transcoder_from_hub

        return load_transcoder_from_hub(GEMMASCOPE, device, dtype, lazy_encoder, lazy_decoder)[0]
    if name == "instruct_ft":
        return load_local_set(prepare_alt_set(), device, dtype, lazy_encoder, lazy_decoder)
    raise ValueError(f"unknown transcoder set {name!r}; choose from {SETS}")


# --------------------------------------------------------------------------------------------
# Integrity check: the alt set should be a fine-tune of the GemmaScope params it names as its init
# --------------------------------------------------------------------------------------------

def _cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=1, eps=1e-12)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """``||a - b|| / ||b||``."""
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-12))


def compare_layer(alt: dict[str, torch.Tensor], base: dict[str, torch.Tensor]) -> dict:
    """Per-feature agreement of two circuit-tracer state dicts (``to_circuit_tracer`` layout), alt vs base."""
    out = {}
    for k, name in (("W_dec", "dec"), ("W_enc", "enc")):
        c = _cos(alt[k], base[k])
        out[f"{name}_cos_mean"], out[f"{name}_cos_min"] = float(c.mean()), float(c.min())
        out[f"{name}_frac_cos_below_0.5"] = float((c < 0.5).double().mean())
        out[f"{name}_rel_change"] = _rel(alt[k], base[k])
        out[f"{name}_norm_ratio_median"] = float((alt[k].double().norm(dim=1)
                                                  / base[k].double().norm(dim=1).clamp_min(1e-12)).median())
    t, t0 = alt["activation_function.threshold"].double(), base["activation_function.threshold"].double()
    out |= {"b_enc_rel_change": _rel(alt["b_enc"], base["b_enc"]), "b_dec_rel_change": _rel(alt["b_dec"], base["b_dec"]),
            "threshold_rel_change": _rel(t, t0), "threshold_mean_abs_change": float((t - t0).abs().mean()),
            "threshold_mean": float(t.mean()), "threshold_mean_base": float(t0.mean())}
    out["flag"] = min(out["dec_cos_mean"], out["enc_cos_mean"]) < MIN_COSINE
    return out


def _load_npz(path: Path) -> dict[str, torch.Tensor]:
    with np.load(path, allow_pickle=False) as z:
        return {k: torch.from_numpy(z[k]) for k in z.files}


def verify(out: str | Path | None = None, layers=None, repo: str = ALT_REPO, revision: str = ALT_REVISION,
           download=None) -> dict:
    """Compare every alt layer with the GemmaScope params it was initialised from (``gemmascope_config.json``):
    decoder-row / encoder-column cosines (mean, min, share < 0.5), relative changes and threshold shift. A layer is
    flagged if its mean encoder or decoder cosine is < ``MIN_COSINE``. One layer at a time on CPU (~1.2 GB RAM);
    downloads go to a temporary directory and are deleted per layer. Writes ``out`` (JSON) if given."""
    from circuit_tracer.utils.hf_utils import parse_hf_uri
    from safetensors.torch import load_file

    download = download or _download
    report = {"repo": repo, "revision": revision, "min_cosine": MIN_COSINE, "layers": []}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        init = json.loads(download(repo, ALT_CONFIG, revision, tmp).read_text())["transcoders"]
        for layer in range(len(init)) if layers is None else layers:
            base_uri = parse_hf_uri(init[layer])
            a = download(repo, alt_filename(layer), revision, tmp / "alt")
            b = download(base_uri.repo_id, base_uri.file_path, base_uri.revision, tmp / "base")
            row = {"layer": layer, "init": init[layer],
                   **compare_layer(to_circuit_tracer(load_file(a)), to_circuit_tracer(_load_npz(b)))}
            for d in ("alt", "base"):
                shutil.rmtree(tmp / d)
            report["layers"].append(row)
            print(f"layer {layer}: dec cos {row['dec_cos_mean']:.3f}, enc cos {row['enc_cos_mean']:.3f}, "
                  f"threshold rel change {row['threshold_rel_change']:.3f}{'  FLAG' if row['flag'] else ''}",
                  flush=True)
    report["flagged"] = [r["layer"] for r in report["layers"] if r["flag"]]
    report["ok"] = not report["flagged"]
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(report, indent=2))
    print(f"verify: {'OK' if report['ok'] else 'FLAGGED layers ' + str(report['flagged'])}", flush=True)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["prepare", "verify"])
    ap.add_argument("--dir", type=Path, help="prepare: output directory (default: default_dir())")
    ap.add_argument("--out", type=Path, help="verify: JSON report path")
    ap.add_argument("--layers", type=int, nargs="+", help="verify: only these layers")
    a = ap.parse_args(argv)
    if a.command == "prepare":
        print(prepare_alt_set(a.dir))
    else:
        verify(a.out, a.layers)


if __name__ == "__main__":
    main()
