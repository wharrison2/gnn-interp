#!/usr/bin/env python3
"""Run a GPU job on a RunPod pod from the laptop: provision, set up, run detached, watch, tear down.

    python pod.py gpus                        # A100-80GB / H100 types with stock, cheapest first
    python pod.py launch --name NAME [--auto-down] [--max-hours H] -- <command...>
    python pod.py run    POD_ID [--auto-down] [--max-hours H] -- <command...>   # another job, same pod
    python pod.py watch  POD_ID --job JOB [--auto-down]
    python pod.py list | status POD_ID | ssh POD_ID | down POD_ID...

launch = up -> wait for ssh -> copy secrets over ssh stdin -> setup_pod.sh at the local HEAD commit (must be
pushed) -> run_job.sh (detached) -> watch. Outputs (the repo's runs/) sync to $BUCKET/runs/NAME/ every
SYNC_MINUTES and at the end; NAME is also the pod name, so use a fresh one per run.

BILLING RUNS WHILE THE POD EXISTS, busy or not. With --auto-down the pod deletes itself after the final sync is
verified (run_job.sh), and the watcher here deletes it too (after checking the bucket marker). Without it:
`python pod.py down POD_ID`. `python pod.py list` finds forgotten pods.

Credentials come from the environment, filled from a .env file (--env-file, else the nearest .env walking up
from the current directory; existing variables win): RUNPOD_API_KEY, HF_TOKEN, GCS_SA_KEY_FILE (path to a
service-account JSON key) or GCS_SA_KEY_B64, and BUCKET (gs://...). Secrets are never printed, passed on a
command line, or put in the pod's env (the API and console show pod env).
"""
import argparse, base64, json, os, pathlib, re, shlex, shutil, subprocess, sys, time, urllib.error, urllib.request

API = "https://rest.runpod.io/v1"
GQL = "https://api.runpod.io/graphql"
UA = "curl/8.4.0"  # Cloudflare 403s (error 1010) the default Python-urllib User-Agent on both APIs
REPO = pathlib.Path(__file__).resolve().parents[2]
REPO_URL = "https://github.com/wharrison2/gnn-interp.git"
POD_REPO = "/root/gnn-interp"  # where setup_pod.sh clones on the pod
# torch 2.9.1 + CUDA 12.9 on Ubuntu 24.04 (Python 3.12; numpy 2.5 needs >= 3.12), like the GCP VM image.
IMAGE = "runpod/pytorch:3.0.0-cu1290-torch291-ubuntu2404"
TERMINAL = ("DONE", "FAILED", "TIMEOUT")


# ---------------------------------------------------------------- environment

def parse_env(text):
    """KEY=VALUE lines of a .env file (optional `export `, quotes, # comments)."""
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$", line)
        if not m:
            continue
        v = m.group(2).strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
            v = v[1:-1]
        else:
            v = re.sub(r"\s+#.*$", "", v)
        out[m.group(1)] = v
    return out


def find_env_file(start):
    for d in [start, *start.parents]:
        if (d / ".env").is_file():
            return d / ".env"
    return None


def load_env(path=None):
    """Fill os.environ from the .env file (variables already set win). Returns the file used."""
    path = pathlib.Path(path) if path else find_env_file(pathlib.Path.cwd().resolve())
    if path:
        for k, v in parse_env(path.read_text()).items():
            os.environ.setdefault(k, v)
    return path


def need(*names):
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        sys.exit(f"missing {', '.join(missing)} (set them in the outer .env; see cloud/runpod.md)")


def gcs_key_b64():
    """The service-account key as base64, from GCS_SA_KEY_FILE or GCS_SA_KEY_B64; checked, never printed."""
    if os.environ.get("GCS_SA_KEY_FILE"):
        raw = pathlib.Path(os.path.expanduser(os.environ["GCS_SA_KEY_FILE"])).read_bytes()
    elif os.environ.get("GCS_SA_KEY_B64"):
        raw = base64.b64decode(os.environ["GCS_SA_KEY_B64"])
    else:
        sys.exit("missing GCS_SA_KEY_FILE or GCS_SA_KEY_B64 (see cloud/runpod.md)")
    try:
        ok = json.loads(raw).get("type") == "service_account"
    except ValueError:
        ok = False
    if not ok:
        sys.exit("the GCS key is not a service-account JSON key")
    return base64.b64encode(raw).decode()


def secrets_script(hf_token, bucket, name, key_b64):
    """Shell script (sent as ssh stdin, so nothing shows in ps or history) writing /root/.pod.env and the key."""
    env = {"HF_TOKEN": hf_token, "BUCKET": bucket, "RUN_NAME": name, "HF_HOME": "/root/hf",
           "GOOGLE_APPLICATION_CREDENTIALS": "/root/.gcs_key.json"}
    body = "".join(f"{k}={shlex.quote(v)}\n" for k, v in env.items())
    key = "\n".join(key_b64[i:i + 76] for i in range(0, len(key_b64), 76))
    return (f"set -e\numask 077\ncat > /root/.pod.env <<'EOF_ENV'\n{body}EOF_ENV\n"
            f"base64 -d > /root/.gcs_key.json <<'EOF_KEY'\n{key}\nEOF_KEY\necho secrets written\n")


# ---------------------------------------------------------------- RunPod API

class ApiError(Exception):
    def __init__(self, code, msg):
        super().__init__(f"{code}: {msg}")
        self.code = code


def api(method, path, body=None):
    req = urllib.request.Request(
        f"{API}{path}", method=method, data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {os.environ['RUNPOD_API_KEY']}",
                 "Content-Type": "application/json", "User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        raise ApiError(e.code, f"{method} {path}: {e.read().decode()[:600]}") from None


def get_pod(pod_id):
    """The pod's JSON, or None once it no longer exists."""
    try:
        return api("GET", f"/pods/{pod_id}")
    except ApiError as e:
        if e.code == 404:
            return None
        raise


def gpu_types():
    """GPU types with live prices (GraphQL only: REST v1 has no GPU-types endpoint). Null price = no stock."""
    q = ("query{ gpuTypes { id memoryInGb secureCloud communityCloud "
         "lowestPrice(input:{gpuCount:1}){ uninterruptablePrice stockStatus } } }")
    req = urllib.request.Request(GQL, method="POST", data=json.dumps({"query": q}).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        d = json.load(r)
    if d.get("errors"):
        raise RuntimeError(f"GraphQL: {d['errors']}")
    return (d.get("data") or {}).get("gpuTypes") or []


def price(g):
    return (g.get("lowestPrice") or {}).get("uninterruptablePrice")


def pick_gpus(types, min_vram=80, match="A100|H100", cloud="SECURE"):
    """NVIDIA types with >= min_vram GB, id matching `match`, offered in `cloud`, with stock; cheapest first."""
    flag = "secureCloud" if cloud == "SECURE" else "communityCloud"
    ok = [g for g in types if (g.get("memoryInGb") or 0) >= min_vram and price(g) is not None
          and "NVIDIA" in g.get("id", "") and re.search(match, g["id"]) and g.get(flag)]
    return sorted(ok, key=price)


def pod_body(name, gpu_ids, cloud="SECURE", disk=150, image=IMAGE, min_ram=64, pubkey=None, cuda=None):
    """POST /pods body. Pod env is visible in the API and console: never put secrets in it."""
    env = {"HF_HOME": "/root/hf"}
    if pubkey:
        env["PUBLIC_KEY"] = pubkey  # the image's sshd authorises it (no console step needed)
    body = {"name": name, "imageName": image, "gpuCount": 1, "gpuTypeIds": gpu_ids,
            "gpuTypePriority": "availability", "cloudType": cloud, "containerDiskInGb": disk,
            "minRAMPerGPU": min_ram, "ports": ["22/tcp"], "supportPublicIp": True, "env": env}
    if cuda:
        body["allowedCudaVersions"] = cuda.split(",")
    return body


def ssh_target(pod):
    """(ip, port) of the pod's public ssh port, or None while it is starting."""
    pod = pod or {}
    pm = pod.get("portMappings") or {}  # a dict {"22": 29278}; older responses: a list of dicts
    port = pm.get("22") if isinstance(pm, dict) else next(
        (x.get("publicPort") for x in pm if str(x.get("privatePort")) == "22"), None)
    return (pod["publicIp"], int(port)) if pod.get("publicIp") and port else None


def summary(p):
    gpu = (p.get("gpu") or {}).get("displayName") or (p.get("machine") or {}).get("gpuTypeId") or "?"
    return (f"{p.get('id', '?'):16} {str(p.get('name')):24} {str(p.get('desiredStatus')):9} "
            f"{gpu:24} ${p.get('costPerHr', '?')}/h")


# ---------------------------------------------------------------- ssh

def ssh_base(target, key):
    ip, port = target
    return ["ssh", "-p", str(port), "-i", key, "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR",
            "-o", "ServerAliveInterval=30", f"root@{ip}"]


def ssh_run(target, key, remote, stdin=None, capture=False, check=True):
    r = subprocess.run(ssh_base(target, key) + [remote], input=stdin, text=True,
                       capture_output=capture)
    if check and r.returncode:
        raise RuntimeError(f"ssh command failed (exit {r.returncode}): {remote[:120]}")
    return r


def wait_ready(pod_id, key, timeout_s=900):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        t = ssh_target(get_pod(pod_id))
        if t and ssh_run(t, key, "true", capture=True, check=False).returncode == 0:
            return t
        time.sleep(10)
    raise RuntimeError(f"pod {pod_id} not reachable over ssh after {timeout_s}s")


def target_of(pod_id):
    p = get_pod(pod_id)
    if p is None:
        sys.exit(f"pod {pod_id} does not exist")
    t = ssh_target(p)
    if not t:
        sys.exit(f"no public ssh port yet (status {p.get('desiredStatus')}); retry shortly")
    return t


# ---------------------------------------------------------------- git

def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True).stdout.strip()


def pushed_commit():
    """Local HEAD, which the pod checks out. It must be on a remote branch (the pod clones from GitHub)."""
    sha = git("rev-parse", "HEAD")
    if not git("branch", "-r", "--contains", sha):
        sys.exit(f"HEAD {sha[:10]} is not pushed; push it first (the pod clones from GitHub)")
    if git("status", "--porcelain", "--", "gnn_interp", "scripts", "requirements.txt"):
        print("WARNING: uncommitted changes in gnn_interp/, scripts/ or requirements.txt are NOT on the pod",
              file=sys.stderr)
    return sha


# ---------------------------------------------------------------- commands

def cmd_gpus(a):
    for g in pick_gpus(gpu_types(), a.min_vram, a.match, a.cloud):
        print(f"  {g['id']:36} {g.get('memoryInGb')}GB  ${price(g)}/h  {g['lowestPrice'].get('stockStatus')}")


def cmd_list(a):
    pods = api("GET", "/pods")
    pods = pods if isinstance(pods, list) else pods.get("data", [])
    print("\n".join(summary(p) for p in pods) if pods else "(no pods)")
    if pods:
        print(f"\n{len(pods)} pod(s) billing. Delete with: python pod.py down ID ...", file=sys.stderr)


def cmd_status(a):
    p = get_pod(a.pod_id)
    print("gone (404)" if p is None else (json.dumps(p, indent=1) if a.json else summary(p)))


def cmd_ssh(a):
    cmd = ssh_base(target_of(a.pod_id), a.key)
    print(shlex.join(cmd))
    if a.exec:
        os.execvp("ssh", cmd)


def down(pod_id):
    """Delete the pod and confirm it is gone. True on success."""
    try:
        api("DELETE", f"/pods/{pod_id}")
    except ApiError as e:
        if e.code != 404:
            print(f"DELETE failed: {e}", file=sys.stderr)
    for _ in range(12):
        if get_pod(pod_id) is None:
            print(f"pod {pod_id} deleted (confirmed 404)")
            return True
        time.sleep(5)
    print(f"!!! pod {pod_id} STILL EXISTS: check `python pod.py list` and the console", file=sys.stderr)
    return False


def cmd_down(a):
    if not all([down(p) for p in a.pod_ids]):
        sys.exit(1)


def up(a):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,40}", a.name):
        sys.exit("--name: lowercase letters, digits and dashes (it names the bucket folder runs/NAME/)")
    if a.gpu:
        ids = [a.gpu]
    else:
        gs = pick_gpus(gpu_types(), a.min_vram, a.match, a.cloud)
        if not gs:
            sys.exit(f"no {a.match} GPU >= {a.min_vram} GB with stock in {a.cloud}; try --cloud COMMUNITY")
        ids = [g["id"] for g in gs]  # all of them: "availability" lets RunPod take whichever is free
        print("candidates: " + ", ".join(f"{g['id']} ${price(g)}/h" for g in gs), file=sys.stderr)
    pub = pathlib.Path(a.key + ".pub")
    body = pod_body(a.name, ids, a.cloud, a.disk, a.image, a.min_ram,
                    pub.read_text().strip() if pub.exists() else None, a.cuda)
    pod = api("POST", "/pods", body)
    pid = pod.get("id")
    print(f"POD_ID={pid}  ({pod.get('costPerHr', '?')}/h)\n"
          f"  TEAR DOWN:  python {sys.argv[0]} down {pid}    <-- billing runs until you do", file=sys.stderr)
    return pid


def start_job(pod_id, target, a, job):
    env = f"JOB={job} AUTO_DOWN={int(a.auto_down)} MAX_HOURS={a.max_hours:g} SYNC_MINUTES={a.sync_minutes}"
    ssh_run(target, a.key, f"cd {POD_REPO} && {env} bash scripts/runpod/run_job.sh {shlex.join(a.command)}")
    d = f"{POD_REPO}/runs/_jobs/{job}"
    for _ in range(36):  # "launched" is not "running": wait for the command's first output (after 2 header lines)
        r = ssh_run(target, a.key, f"cat {d}/status; wc -l < {d}/job.log", capture=True, check=False)
        words = r.stdout.split()
        if (words and words[0] != "RUNNING") or (words[-1:] and words[-1].isdigit() and int(words[-1]) > 2):
            break
        time.sleep(5)
    ssh_run(target, a.key, f"tail -n 5 {d}/job.log", check=False)
    print(f"\njob {job} on pod {pod_id}\n"
          f"  watch:  python {sys.argv[0]} watch {pod_id} --job {job}{' --auto-down' if a.auto_down else ''}\n"
          f"  log:    python {sys.argv[0]} ssh {pod_id} --exec, then: tail -f {d}/job.log\n"
          f"  bucket: $BUCKET/runs/<name>/\n  DOWN:   python {sys.argv[0]} down {pod_id}", file=sys.stderr)


def cmd_launch(a):
    need("RUNPOD_API_KEY", "HF_TOKEN", "BUCKET")
    if not a.command:
        sys.exit("give the command after --")
    key_b64, sha = gcs_key_b64(), pushed_commit()
    pod_id = up(a)
    try:
        target = wait_ready(pod_id, a.key)
        ssh_run(target, a.key, "bash -s",
                stdin=secrets_script(os.environ["HF_TOKEN"], os.environ["BUCKET"], a.name, key_b64))
        setup = (pathlib.Path(__file__).parent / "setup_pod.sh").read_text()
        # copy, then run: a script fed to `bash -s` can have its rest eaten by any command reading stdin
        ssh_run(target, a.key, "cat > /root/setup_pod.sh", stdin=setup)
        ssh_run(target, a.key, f"set -o pipefail; bash /root/setup_pod.sh {sha} < /dev/null 2>&1 "
                               "| tee /root/setup.log")
        ssh_run(target, a.key, f"test -f /root/.setup_done && grep -q {sha} /root/.setup_done")
        job = time.strftime("%Y%m%d-%H%M%S")
        start_job(pod_id, target, a, job)
    except BaseException as e:  # incl. Ctrl-C: never leave a half-set-up pod behind silently
        print(f"\nlaunch failed: {e}", file=sys.stderr)
        if a.auto_down:
            down(pod_id)
        else:
            print(f"!!! pod {pod_id} is still billing: python {sys.argv[0]} down {pod_id}", file=sys.stderr)
        sys.exit(1)
    if a.auto_down or a.watch:
        watch(pod_id, job, a)


def cmd_run(a):
    if not a.command:
        sys.exit("give the command after --")
    job = time.strftime("%Y%m%d-%H%M%S")
    start_job(a.pod_id, target_of(a.pod_id), a, job)
    if a.auto_down or a.watch:
        watch(a.pod_id, job, a)


def bucket_marker(name, job):
    """The verified-sync marker as uploaded to the bucket (read with the laptop's gcloud), or None."""
    if not shutil.which("gcloud") or not os.environ.get("BUCKET") or not name:
        return None
    r = subprocess.run(["gcloud", "storage", "cat", f"{os.environ['BUCKET']}/runs/{name}/_jobs/{job}/synced"],
                       capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def watch(pod_id, job, a):
    """Poll the job; once it ends and its final sync is verified, delete the pod if --auto-down."""
    d = f"{POD_REPO}/runs/_jobs/{job}"
    name = (get_pod(pod_id) or {}).get("name")
    fails = 0
    while True:
        try:
            p = get_pod(pod_id)
        except Exception as e:  # a transient API error must not kill the watcher (it is the teardown)
            print(f"[{time.strftime('%H:%M')}] API error: {e}", file=sys.stderr)
            time.sleep(a.poll)
            continue
        if p is None:  # run_job.sh deleted it (AUTO_DOWN) or someone else did
            m = bucket_marker(name, job)
            print(f"pod {pod_id} is gone; bucket sync marker: {m or 'NOT FOUND (check the bucket)'}")
            return
        t = ssh_target(p)
        r = ssh_run(t, a.key, f"cat {d}/status; echo; cat {d}/synced 2>/dev/null; echo; tail -n 1 {d}/job.log",
                    capture=True, check=False) if t else None
        if not r or r.returncode:
            fails += 1
            print(f"[{time.strftime('%H:%M')}] ssh failed ({fails})", file=sys.stderr)
            time.sleep(a.poll)
            continue
        fails = 0
        status, synced, last = (r.stdout.split("\n", 2) + ["", ""])[:3]
        print(f"[{time.strftime('%H:%M')}] {status.strip()} | {last.strip()[:150]}", flush=True)
        if status.startswith(TERMINAL) and synced.strip():
            if not synced.startswith("ok"):
                ssh_run(t, a.key, f"tail -n 30 {d}/job.log", check=False)
                sys.exit(f"!!! final sync NOT verified ({synced.strip()}); pod {pod_id} kept so nothing is lost."
                         f" Fix, then: python {sys.argv[0]} down {pod_id}")
            if status.startswith("FAILED"):
                ssh_run(t, a.key, f"tail -n 30 {d}/job.log", check=False)
            if not a.auto_down:
                print(f"job ended ({status.strip()}), synced: {synced.strip()}. "
                      f"POD STILL BILLING: python {sys.argv[0]} down {pod_id}")
                return
            m = bucket_marker(name, job)
            if m is None and shutil.which("gcloud"):
                print("WARNING: could not read the sync marker from the bucket with local gcloud; "
                      "trusting the pod's verification", file=sys.stderr)
            sys.exit(0 if down(pod_id) else 1)
        time.sleep(a.poll)


def cmd_watch(a):
    watch(a.pod_id, a.job, a)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--env-file", help="default: nearest .env walking up from the current directory")
    ap.add_argument("--key", default=os.path.expanduser("~/.ssh/id_ed25519"), help="ssh private key")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def gpu_args(p):
        p.add_argument("--min-vram", type=int, default=80)
        p.add_argument("--match", default="A100|H100", help="regex on the GPU type id")
        p.add_argument("--cloud", choices=["SECURE", "COMMUNITY"], default="SECURE")

    def job_args(p):
        p.add_argument("--auto-down", action="store_true", help="delete the pod after the verified final sync")
        p.add_argument("--watch", action="store_true", help="watch without deleting the pod")
        p.add_argument("--max-hours", type=float, default=0, help="kill the job after this long (0 = no limit)")
        p.add_argument("--sync-minutes", type=int, default=10)
        p.add_argument("--poll", type=int, default=60, help="watch interval, seconds")
        p.add_argument("command", nargs=argparse.REMAINDER, help="-- then the command, run from the repo root")

    gpu_args(g := sub.add_parser("gpus"))
    g.set_defaults(fn=cmd_gpus)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    s = sub.add_parser("status")
    s.add_argument("pod_id")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_status)
    s = sub.add_parser("ssh", help="print the ssh command (--exec: run it)")
    s.add_argument("pod_id")
    s.add_argument("--exec", action="store_true")
    s.set_defaults(fn=cmd_ssh)
    s = sub.add_parser("down")
    s.add_argument("pod_ids", nargs="+")
    s.set_defaults(fn=cmd_down)
    s = sub.add_parser("launch")
    gpu_args(s)
    s.add_argument("--name", required=True, help="pod name = bucket folder runs/NAME/; fresh per run")
    s.add_argument("--gpu", help="exact GPU type id, skipping discovery")
    s.add_argument("--disk", type=int, default=150, help="container disk GB (models ~21, deps, graph staging)")
    s.add_argument("--min-ram", type=int, default=64, help="host RAM GB (bf16 load spike)")
    s.add_argument("--image", default=IMAGE)
    s.add_argument("--cuda", help="allowed host CUDA versions, e.g. 12.9,13.0 (default: any)")
    job_args(s)
    s.set_defaults(fn=cmd_launch)
    s = sub.add_parser("run", help="start another job on a pod that launch already set up")
    s.add_argument("pod_id")
    job_args(s)
    s.set_defaults(fn=cmd_run)
    s = sub.add_parser("watch")
    s.add_argument("pod_id")
    s.add_argument("--job", required=True)
    s.add_argument("--auto-down", action="store_true")
    s.add_argument("--poll", type=int, default=60)
    s.set_defaults(fn=cmd_watch)

    a = ap.parse_args(argv)
    if getattr(a, "command", None) and a.command[0] == "--":
        a.command = a.command[1:]
    return a


if __name__ == "__main__":
    args = main()
    used = load_env(args.env_file)
    print(f"env: {used or 'no .env found'}", file=sys.stderr)
    if args.cmd != "gpus":
        need("RUNPOD_API_KEY")
    try:
        args.fn(args)
    except ApiError as e:
        sys.exit(f"RunPod API error {e}")
