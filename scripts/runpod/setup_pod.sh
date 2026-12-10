#!/usr/bin/env bash
# One-time RunPod pod setup (run as root on the pod; pod.py launch streams it over ssh):
# clone the repo at COMMIT and verify the checkout, install deps on the image's CUDA torch, rsync (for laptop
# pulls), gcloud + bucket write check (bucket mode only), model + transcoder download, fast tests. Writes
# /root/.setup_done (with the commit) on success. Needs /root/.pod.env (HF_TOKEN, RUN_NAME, and BUCKET or
# NO_BUCKET=1; written by pod.py from the laptop .env). Bucket mode also needs /root/.gcs_key.json
# (service-account key with write access to the bucket); without it (or with NO_BUCKET=1) gcloud is skipped.
# Usage: bash setup_pod.sh COMMIT   (MODELS="repo ..." overrides the downloads; SKIP_TESTS=1 skips pytest)
set -euo pipefail
COMMIT=${1:?usage: setup_pod.sh FULL_COMMIT_SHA}
REPO_URL=${REPO_URL:-https://github.com/wharrison2/gnn-interp.git}
DIR=${REPO_DIR:-/root/gnn-interp}
MODELS=${MODELS:-google/gemma-2-2b google/gemma-2-2b-it mntss/gemma-scope-transcoders}  # ~10.5 + 5.3 + 4.0 GB
set -a; . /root/.pod.env; set +a
[[ -f /root/.gcs_key.json ]] || NO_BUCKET=1
: "${HF_TOKEN:?}" "${RUN_NAME:?}"
export HF_HOME=/root/hf  # unconditionally: RunPod injects its own HF_HOME, which defeats ${HF_HOME:-...}
echo "HF_HOME=$HF_HOME"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
free -g | head -2; df -h /root | tail -1
# No swap on a pod (no privileges); the bf16 load spike needs > 32 GB host RAM (pod.py asks for 64).
(( $(free -g | awk '/^Mem:/{print $2}') >= 40 )) || echo "WARNING: < 40 GB RAM; the model load may be OOM-killed"

# Checkout. git over https can hang forever with no tty: no prompts, and a timeout.
export GIT_TERMINAL_PROMPT=0
[[ -d $DIR/.git ]] || timeout 600 git clone -q "$REPO_URL" "$DIR"
timeout 300 git -C "$DIR" fetch -q origin
git -C "$DIR" checkout -q --detach "$COMMIT"
head=$(git -C "$DIR" rev-parse HEAD)
[[ $head == "$COMMIT" ]] || { echo "checkout is $head, expected $COMMIT (pass the full sha)"; exit 1; }
[[ -z $(git -C "$DIR" status --porcelain --untracked-files=no) ]] || { echo "pod checkout is modified"; exit 1; }
echo "checkout verified: $head (tree $(git -C "$DIR" rev-parse 'HEAD^{tree}'))"
cd "$DIR"

command -v rsync > /dev/null || { apt-get update -qq && apt-get install -y -qq rsync; } \
  || echo "WARNING: no rsync; laptop pulls fall back to tar over ssh"

# Bucket mode: gcloud, authenticated as the bucket-only service account; prove we can write where runs will go.
if [[ ${NO_BUCKET:-0} == 1 ]]; then
  echo "no-bucket mode: skipping gcloud (outputs stay on the pod until pulled)"
else
  : "${BUCKET:?}"
  if ! command -v gcloud > /dev/null; then
    curl -fsSL https://dl.google.com/dl/cloudsdk/channels/rapid/downloads/google-cloud-cli-linux-x86_64.tar.gz | tar -xz -C /opt
    /opt/google-cloud-sdk/install.sh --quiet --usage-reporting=false --path-update=false > /dev/null
    ln -sf /opt/google-cloud-sdk/bin/gcloud /usr/local/bin/gcloud
  fi
  gcloud auth activate-service-account --key-file=/root/.gcs_key.json --quiet
  probe="$BUCKET/runs/$RUN_NAME/_jobs/.write_probe"
  date -u > /tmp/write_probe && gcloud storage cp -q /tmp/write_probe "$probe" && gcloud storage rm -q "$probe"
  echo "bucket write ok: $BUCKET/runs/$RUN_NAME/"
fi

# Python deps on the image's CUDA torch. A venv with system site-packages if python3 is the system
# interpreter (as setup_vm.sh); if python3 is itself a venv, a nested venv would lose torch, so install into it.
if python3 -c 'import sys; sys.exit(sys.prefix != sys.base_prefix)'; then
  python3 -c "import ensurepip" 2>/dev/null || { apt-get update -qq && apt-get install -y -qq python3-venv; }
  python3 -m venv --system-site-packages .venv
  PY=.venv/bin/python
else
  PY=$(command -v python3)
fi
"$PY" -m pip install -q -r requirements.txt
"$PY" -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, 'cuda ok')"

"$PY" - $MODELS <<'PY'
import sys
from huggingface_hub import snapshot_download
for repo in sys.argv[1:]:
    print(snapshot_download(repo))  # HF_TOKEN from the environment (gated Gemma)
PY
du -sh "$HF_HOME"
# cap threads: on many-core hosts (e.g. 252 cores) torch oversubscribes and the tests crawl for 30+ min
[[ ${SKIP_TESTS:-0} == 1 ]] || OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 "$PY" -m pytest -q -m "not slow"
"$PY" -m pip freeze > /root/pip_freeze.txt
echo "$head $(date -u +%FT%TZ)" > /root/.setup_done
echo "setup done"
