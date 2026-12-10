# gnn-interp

Predict whether an arithmetic step written by Gemma 2 2B is correct, from its attribution graph
(circuit-tracer + GemmaScope transcoders), using graph neural networks.

## Modules (`gnn_interp/`)
- `gemma`: load the model, greedy generation, step localisation, transcoder error norms.
- `graph_data`: circuit-tracer graphs to PyG `Data`, features, dataset and splits.
- `models`: GNN graph classifiers.
- `baselines`: non-graph baselines for comparison.
- `train`: training and evaluation loops.
- `metrics`: classification metrics (positive class = incorrect step).
- `problems`: arithmetic problem generation, few-shot prompts, step grading (labels).
- `attribution`: build + prune attribution graphs per labelled step (at its final and least-confident token),
  write the dataset manifest.
- `experiments`: calibration runs that size the real run (memory, class balance + residual stream, attribution
  batch size, fp32 vs bf16, attribution time and graph size/quality, GNN epoch time, CV dry run, residual probe),
  and `dataset` (graphs at both anchors for problems selected from a calibration run); `python -m
  gnn_interp.experiments --help`.
- `study`: the main comparison: GNNs vs confidence, probe, text and CRV baselines, ablations and a
  medium+hard -> xhard transfer test, all on the same problem-grouped folds; `python -m gnn_interp.study --help`.
- `jsonl`, `analysis`: interruption-safe jsonl files; text-only error analysis and trivial baselines.
- `hint_tasks`: hint-study tasks for `study --task` (labels and rows from the manifest's `cls`/`split`; the
  `test_no_hint` slice is never trained on), text-only shortcut baselines, the `hint_graphs` bundle adapter.

## Install
```
pip install -r requirements.txt
```

## Testing
Run from `src/` (or the parent repo: `pytest src`); config and `pythonpath` are in `pytest.ini`, no `.venv` needed.
```
python -m pytest                # everything
python -m pytest -m "not slow"  # fast subset (~1 s)
```
Layout: `tests/test_<module>.py` mirrors `gnn_interp/` (baselines split into `_text`, `_crv`, `_cv`);
`tests/synthetic.py` holds the fake-graph builders, `tests/conftest.py` the shared fixtures.
Markers: `slow` (training / cross-validation), `needs_circuit_tracer` (real `circuit_tracer`; skipped if not
installed), `gpu` (CUDA device; skipped if unavailable). Tests need no network or model downloads.
`conftest.py` sets `OMP_NUM_THREADS=1` (sklearn GBM + torch segfault workaround; harmless on Colab).

## Colab
```
!git clone https://github.com/wharrison2/gnn-interp && cd gnn-interp && pip install -r requirements.txt
```
Then run from the repo root (`from gnn_interp import ...`).
`notebooks/gnn_tutorial.ipynb`: self-contained tutorial (free T4, only `torch_geometric` installed): downloads a
public `hint_graphs subset` bundle, defines the signed GraphConv classifier in PyG (checked against
`models.GraphClassifier`), problem-grouped CV vs a residual probe, graph statistics and ablations, and
gradient-based saliency.
`notebooks/hint_study.ipynb`: the full hint study on a `hint_graphs export` bundle copied from a bucket (paths in its
config cell); results go back to the bucket.

## GPU VM (Google Cloud)
`scripts/`: `create_vm.sh` (local; 1x L4 VM, needs `PROJECT`), `setup_vm.sh` (on the VM from the repo root; needs
`HF_TOKEN` in the environment or `.env`, which is gitignored), `run_experiments.sh` (experiment steps in order,
default `STEPS="fetch batch dataset"`; optional `BUCKET` to sync `runs/`). Usage is in each script's header.

Spot VMs (`SPOT=1 create_vm.sh`): a preempted VM stops with its disk; a Cloud Scheduler job (`autostart.sh`)
restarts it every 5 min, and `vm_startup.sh` re-enables swap and relaunches the interrupted step from
`runs/.resume`. Steps resume from their jsonl rows (truncated last lines are dropped) and CV from finished folds.
Delete with `delete_vm.sh` (removes the restart job first; otherwise it restarts a VM stopped on purpose).

## GPU pod (RunPod)
`scripts/runpod/pod.py` (laptop): `launch --name NAME [--auto-down] -- <command>` provisions an A100/H100 pod,
runs `setup_pod.sh` at the pushed local HEAD, then `run_job.sh` (detached; syncs `runs/` to
`$BUCKET/runs/NAME/`, writes status/synced markers, and with `--auto-down` deletes the pod after a verified final
sync). Also `gpus`, `list`, `status`, `ssh`, `run`, `watch`, `down`. Credentials (`RUNPOD_API_KEY`, `HF_TOKEN`,
`GCS_SA_KEY_FILE`, `BUCKET`) come from the environment or a `.env` found walking up from the current directory;
see the docstrings. Without a GCS key (or `--no-bucket`) nothing is synced: `--push LOCAL:POD_PATH` uploads
inputs, `--pull DEST` copies text outputs + `runs/hint_bundle/` (`--pull-graphs DEST2`: `runs/hint_graphs/`) to
the laptop when the job ends, verifies sizes, and only then `--auto-down` deletes the pod (`pod.py pull` retries).
Billing runs while a pod exists: check `pod.py list`.
