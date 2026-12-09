#!/usr/bin/env bash
# Run one command detached on a RunPod pod (after setup_pod.sh), from the repo root, and sync runs/ to the bucket.
# Usage: [JOB=id] [AUTO_DOWN=1] [MAX_HOURS=h] [SYNC_MINUTES=10] [SYNC_EXCLUDE=regex] \
#          bash scripts/runpod/run_job.sh <command...>
# Detaches with setsid + nohup (survives the ssh session; containers have no unattended-upgrades or tmux reaper)
# and returns at once. Job files go to runs/_jobs/$JOB/: cmd, pid, job.log, gpu_util.csv, pip_freeze.txt,
# status (RUNNING, then DONE, TIMEOUT (MAX_HOURS hit) or "FAILED <exit code>") and synced (written last: "ok
# ..." once every local file is in the bucket with the same size, else "FAILED ..."). runs/ is synced to
# $BUCKET/runs/$RUN_NAME/ every SYNC_MINUTES and at the end; the bucket gets _jobs/$JOB/synced only after
# verification, so its presence there means the outputs are safe. AUTO_DOWN=1 then deletes this pod (only after
# a verified sync). One job at a time (flock). BUCKET, RUN_NAME, HF_TOKEN come from /root/.pod.env.
# No-bucket mode (NO_BUCKET=1 in /root/.pod.env): no syncs and never a self-delete; synced = "local <status>",
# written last, tells the laptop (pod.py --pull) the job has finished writing.
set -euo pipefail
self=$(realpath "$0")
cd "$(dirname "$self")/../.."
set -a; . /root/.pod.env; set +a
NO_BUCKET=${NO_BUCKET:-0}
[[ $NO_BUCKET == 1 ]] || : "${BUCKET:?}"
: "${RUN_NAME:?}"
export HF_HOME=/root/hf PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
[[ -x .venv/bin/python ]] && export PATH="$PWD/.venv/bin:$PATH"
export OUT=${OUT:-runs} JOB=${JOB:-$(date -u +%Y%m%d-%H%M%S)} SYNC_MINUTES=${SYNC_MINUTES:-10} \
  MAX_HOURS=${MAX_HOURS:-0} AUTO_DOWN=${AUTO_DOWN:-0}
JD=$OUT/_jobs/$JOB
DEST=${BUCKET:-}/runs/$RUN_NAME

if [[ ${1:-} != --inner ]]; then
  (( $# )) || { sed -n '2,3p' "$self"; exit 2; }
  exec 9> /root/.job.lock
  flock -n 9 || { echo "another job is running (/root/job -> $(readlink /root/job))"; exit 1; }
  [[ ! -e $JD ]] || { echo "job $JOB already exists"; exit 1; }
  mkdir -p "$JD"
  printf '%q ' "$@" > "$JD/cmd"
  echo RUNNING > "$JD/status"
  ln -sfn "$PWD/$JD" /root/job
  setsid nohup bash "$self" --inner "$@" > "$JD/job.log" 2>&1 < /dev/null &  # inherits fd 9: holds the lock
  echo $! > "$JD/pid"
  echo "started job $JOB (pid $!): $*"
  echo "log: $PWD/$JD/job.log; outputs: $([[ $NO_BUCKET == 1 ]] && echo "pod only (no bucket)" || echo "$DEST/")"
  exit 0
fi
shift

excl=(); [[ -n ${SYNC_EXCLUDE:-} ]] && excl=(--exclude="$SYNC_EXCLUDE")
push() { gcloud storage rsync -r "$OUT" "$DEST" --quiet "${excl[@]+"${excl[@]}"}"; }
verify() {  # every local file under $OUT (but the live log and excluded paths) in the bucket with the same size
  gcloud storage ls -l -r "$DEST" > /tmp/remote_ls || return 1
  python3 - "$OUT" "$DEST" /tmp/remote_ls "${SYNC_EXCLUDE:-}" "$JD/job.log" <<'PY'
import os, re, sys
out, dest, listing, excl, live = sys.argv[1:6]
remote = {}
for line in open(listing):
    f = line.split()
    if len(f) >= 3 and f[0].isdigit() and f[-1].startswith(dest + "/"):
        remote[f[-1][len(dest) + 1:]] = int(f[0])
n, bad = 0, []
for root, _, files in os.walk(out):
    for fn in files:
        p = os.path.join(root, fn)
        rel = os.path.relpath(p, out)
        if os.path.samefile(p, live) or (excl and re.search(excl, rel)):
            continue
        n += 1
        if remote.get(rel) != os.path.getsize(p):
            bad.append(rel)
print(f"verify: {n} files, {len(bad)} missing or different in the bucket {bad[:5] if bad else ''}")
sys.exit(1 if bad else 0)
PY
}

echo "=== job $JOB: $* | commit $(git rev-parse HEAD) | $(date -u +%FT%TZ)"
python -m pip freeze > "$JD/pip_freeze.txt" 2>/dev/null || true
if [[ $NO_BUCKET == 1 ]]; then  # outputs stay here for the laptop to pull; the pod is never deleted from here
  echo "=== no-bucket mode: no syncs, no self-delete; MAX_HOURS=$MAX_HOURS"
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 30 >> "$JD/gpu_util.csv" 9>&- &
  gpumon=$!
  set +e
  if [[ $MAX_HOURS != 0 ]]; then timeout --kill-after=10m "${MAX_HOURS}h" "$@"; else "$@"; fi
  rc=$?
  set -e
  kill "$gpumon" 2>/dev/null || true
  case $rc in 0) status=DONE ;; 124|137) status=TIMEOUT ;; *) status="FAILED $rc" ;; esac
  [[ $rc == 137 && $MAX_HOURS == 0 ]] && status="FAILED 137"
  echo "=== command ended: $status ($(date -u +%FT%TZ)); outputs on the pod, waiting for a pull"
  echo "$status" > "$JD/status"
  echo "local $status $(date -u +%FT%TZ)" > "$JD/synced"
  exit 0
fi
echo "=== syncing $OUT -> $DEST every ${SYNC_MINUTES} min; MAX_HOURS=$MAX_HOURS AUTO_DOWN=$AUTO_DOWN"
# helpers close fd 9 so a leftover one cannot hold the job lock; the syncer's trap also kills its sleep
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 30 >> "$JD/gpu_util.csv" 9>&- &
gpumon=$!
(trap 'kill $! 2>/dev/null; exit 0' TERM
 while :; do sleep $(( SYNC_MINUTES * 60 )) & wait $!; push || echo "=== periodic sync failed $(date -u +%T)"; done
) 9>&- &
syncer=$!
set +e
if [[ $MAX_HOURS != 0 ]]; then timeout --kill-after=10m "${MAX_HOURS}h" "$@"; else "$@"; fi
rc=$?
set -e
kill "$syncer" "$gpumon" 2>/dev/null || true; wait "$syncer" 2>/dev/null || true
case $rc in 0) status=DONE ;; 124|137) status=TIMEOUT ;; *) status="FAILED $rc" ;; esac
[[ $rc == 137 && $MAX_HOURS == 0 ]] && status="FAILED 137"  # SIGKILL (e.g. OOM), not the timeout
echo "=== command ended: $status ($(date -u +%FT%TZ)); final sync"
echo "$status" > "$JD/status"

ok=0
for attempt in 1 2 3; do
  if push && verify; then ok=1; break; fi
  echo "=== final sync attempt $attempt failed"; sleep 60
done
if (( ok )) && echo "ok $status $(date -u +%FT%TZ)" > /tmp/synced \
    && gcloud storage cp --quiet /tmp/synced "$DEST/_jobs/$JOB/synced"; then
  cp /tmp/synced "$JD/synced"
  echo "=== final sync verified: $DEST/"
else
  echo "FAILED final sync not verified ($(date -u +%FT%TZ))" > "$JD/synced"
  echo "=== FINAL SYNC NOT VERIFIED: outputs are only on this pod; not deleting it"
  exit 1
fi
gcloud storage cp --quiet "$JD/job.log" "$DEST/_jobs/$JOB/job.log" || true
if [[ $AUTO_DOWN == 1 ]]; then
  # RunPod puts RUNPOD_POD_ID and a pod-scoped RUNPOD_API_KEY in the container env (PID 1; ssh shells may lack it)
  penv() { tr '\0' '\n' < /proc/1/environ | sed -n "s/^$1=//p"; }
  id=${RUNPOD_POD_ID:-$(penv RUNPOD_POD_ID)}
  echo "=== AUTO_DOWN: deleting pod $id"
  # REST v2 first (curl is in the image); then runpodctl, new (`pod delete`) or old (`remove pod`) syntax
  key=$(penv RUNPOD_API_KEY)
  curl -fsS -X DELETE -H "Authorization: Bearer $key" "https://api.runpod.io/v2/pods/$id" \
    || RUNPOD_API_KEY=$key runpodctl pod delete "$id" || RUNPOD_API_KEY=$key runpodctl remove pod "$id" \
    || echo "=== self-delete failed: the laptop watcher (pod.py watch --auto-down) or you must delete it"
fi
