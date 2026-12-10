#!/usr/bin/env bash
# Experiment steps (gnn_interp.experiments) in order, from the repo root. Each step logs to runs/<step>.log
# (appended on resume); if BUCKET is set, runs/ is synced to $BUCKET/runs/<short hostname> every SYNC_MINUTES
# (default 10) during a step and after it. Rerunning resumes (balance/sizes/store/dataset skip finished rows, cv
# reuses finished folds). Run inside tmux. DTYPE (default bfloat16) is the model precision.
# STEPS picks the steps. Default "fetch batch dataset", the first dataset run: fetch copies the calibration
# run's generations and confidence numbers from $CALIB (default $BUCKET/runs/gnn-vm) into runs/; batch times
# attribution batch sizes; dataset builds the graphs. The calibration run (2026-11-15) used
# STEPS="memory balance batch sizes store confidence gnn cv probe". The full run: STEPS="fetch balance_full
# dataset_full" (extends the fetched calibration problems to 155 per level without easy, then graphs at the
# final token for every labelled step); then STEPS=study trains and compares every model on them, and
# STEPS=study_balanced does it on the rows with as many incorrect as correct steps per level, with every
# ablation and variant at 3 seeds (copy runs/study/{study_data,crv}_*.pt|npy into runs/study_balanced first
# to skip rebuilding them).
# Also written: runs/pip_freeze.txt (installed versions) and runs/gpu_util.csv (GPU use every 30 s).
# Preemption: runs/.resume records the current step and settings; scripts/vm_startup.sh relaunches from it
# on boot. It is removed when the run finishes or a step fails (kept if the step was killed by a signal).
# Usage: BUCKET=gs://my-bucket [STEPS="step ..."] [SKIP="step ..."] bash scripts/run_experiments.sh [first_step]
set -euo pipefail
DTYPE=${DTYPE:-bfloat16}  # float32 does not fit an L4 (24 GB): attribution OOMs
STEPS=${STEPS:-fetch batch dataset}
CALIB=${CALIB:-${BUCKET:-}/runs/gnn-vm}
SYNC_MINUTES=${SYNC_MINUTES:-10}
# Fewer CUDA out-of-memory errors from fragmentation (long prefixes need large blocks); see build_graph_retrying.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
read -ra steps <<< "$STEPS"
# step name -> experiment + args. *_it steps (instruct model): with the current prompt the instruct model
# ignores the step format (2026-11-16); run them explicitly if the prompt changes.
# precision (fp32 vs bf16) needs > 24 GB: fp32 OOMs even in generation on an L4; run it on a larger GPU.
# the study's methods, then the ablations and variants, cheapest questions first
BALANCED_METHODS="conf_final conf_min operands probe graph_size crv crv_rf crv_lr crv_no_logit graphconv deepsets
conf_min+graphconv graphconv_no_pca deepsets_no_pca graphconv_shuffled_edges graphconv_no_influence
graphconv_no_position graphconv_no_logits graphconv_random_pca graphconv_vn graphconv_conv1 graphconv_conv3
graphconv_conv4 graphconv_shuffled_labels"
declare -A cmd=(
  [memory]="memory --out runs/memory"
  [balance]="balance --out runs/balance --n 70 --dtype $DTYPE"
  [balance_it]="balance --out runs/balance_it --n 70 --dtype $DTYPE --model instruct"
  [batch]="batch --out runs/batch --steps runs/balance --n 3 --batch-sizes 64 96 128 --dtype $DTYPE"
  [precision]="precision --out runs/precision --steps runs/balance --n 10"
  [store]="store --out runs/store --steps runs/balance --keys runs/sizes/sizes.jsonl --caps 4096 --dtype $DTYPE"
  [confidence]="confidence --out runs/confidence --steps runs/balance --dtype $DTYPE"
  [sizes]="sizes --out runs/sizes --steps runs/balance --n 40 --caps 4096 2048 --dtype $DTYPE"  # ~34 s/graph at 4096
  [sizes_it]="sizes --out runs/sizes_it --steps runs/balance_it --n 30 --caps 4096 --dtype $DTYPE --model instruct"
  [gnn]="gnn --out runs/gnn --data runs/sizes/data.pt"
  [cv]="cv --out runs/cv --data runs/sizes/data.pt"
  [probe]="probe --out runs/probe --steps runs/balance"
  [probe_it]="probe --out runs/probe_it --steps runs/balance_it"
  [dataset]="dataset --out runs/dataset --steps runs/balance --confidence runs/confidence/confidence.jsonl --dtype $DTYPE"
  # generation is prefix-stable and skips finished problems, so this adds problems 70-154 to the fetched 70
  [balance_full]="balance --out runs/balance --n 155 --levels medium hard xhard --dtype $DTYPE"
  [dataset_full]="dataset --out runs/dataset_full --steps runs/balance --all-problems --levels medium hard xhard --anchors final --confidence runs/confidence/confidence.jsonl --dtype $DTYPE"
  # study steps run gnn_interp.study instead (GNNs vs baselines on the same folds; see its docstring)
  [study]="--run runs/dataset_full --out runs/study --transfer"
  [study_balanced]="--run runs/dataset_full --out runs/study_balanced --balance-levels --ablation-seeds 3 --methods $BALANCED_METHODS"
)
fetch() {  # the calibration generations (records, steps, generations; no residuals) and confidence numbers
  [[ "$CALIB" == gs://* ]] || { echo "fetch needs BUCKET or CALIB (got '$CALIB')"; return 2; }
  mkdir -p runs/balance runs/confidence
  gcloud storage rsync -r "$CALIB/balance" runs/balance --exclude='^resid/' --quiet
  gcloud storage cp "$CALIB/confidence/confidence.jsonl" runs/confidence/ --quiet
}
push() { if [[ -n "${BUCKET:-}" ]]; then gcloud storage rsync -r runs "$BUCKET/runs/$(hostname -s)" --quiet; fi; }
marker=runs/.resume
mkdir -p runs
for s in "${steps[@]}"; do  # validate everything before running anything
  [[ $s == fetch || -n "${cmd[$s]:-}" ]] || { echo "unknown step '$s' in STEPS"; rm -f "$marker"; exit 2; }
done
first="${1:-${steps[0]}}"
[[ " ${steps[*]} " == *" $first "* ]] || { echo "first step '$first' not in STEPS (${steps[*]})"; rm -f "$marker"; exit 2; }
.venv/bin/python -m pip freeze > runs/pip_freeze.txt 2>/dev/null || true
if command -v nvidia-smi > /dev/null; then
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 30 >> runs/gpu_util.csv &
  gpumon=$!; trap 'kill $gpumon 2>/dev/null || true' EXIT
fi
started=0
for s in "${steps[@]}"; do
  [[ "$s" == "$first" ]] && started=1; [[ $started == 1 ]] || continue
  [[ " ${SKIP:-} " == *" $s "* ]] && { echo "=== skip $s"; continue; }
  echo "=== $s ($(date))"
  printf 'STEP=%q\nSTEPS=%q\nBUCKET=%q\nSKIP=%q\nDTYPE=%q\nCALIB=%q\nSYNC_MINUTES=%q\n' \
    "$s" "$STEPS" "${BUCKET:-}" "${SKIP:-}" "$DTYPE" "$CALIB" "$SYNC_MINUTES" > "$marker"
  (while sleep $(( SYNC_MINUTES * 60 )); do push || true; done) & syncer=$!
  set +e
  if [[ $s == fetch ]]; then fetch 2>&1 | tee -a "runs/$s.log"; rc=${PIPESTATUS[0]}
  else mod=gnn_interp.experiments; [[ $s == study* ]] && mod=gnn_interp.study
    .venv/bin/python -m $mod ${cmd[$s]} 2>&1 | tee -a "runs/$s.log"; rc=${PIPESTATUS[0]}; fi
  set -e
  kill $syncer 2>/dev/null || true
  push || true
  if (( rc != 0 )); then
    (( rc < 128 )) && rm -f "$marker"  # >= 128: killed by a signal (e.g. preemption): keep the marker
    echo "=== $s failed (exit $rc)"; exit "$rc"
  fi
done
rm -f "$marker"; push
echo "all done. Delete the VM when finished (scripts/delete_vm.sh)."
