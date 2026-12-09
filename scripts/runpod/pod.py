#!/usr/bin/env python3
"""Run a GPU job on a RunPod pod from the laptop: provision, set up, run detached, watch, tear down.

    python pod.py gpus                        # A100-80GB / H100 types with pod stock, cheapest first
    python pod.py launch --name NAME [--auto-down] [--max-hours H] -- <command...>
    python pod.py run    POD_ID [--auto-down] [--max-hours H] -- <command...>   # another job, same pod
    python pod.py watch  POD_ID --job JOB [--auto-down]
    python pod.py list | status POD_ID | ssh POD_ID | down POD_ID...

    python pod.py pull   POD_ID --dest DIR [--paths P ...] [--pull-graphs DIR2] [--down]   # retry a pull

launch = up -> wait for ssh -> copy secrets over ssh stdin -> setup_pod.sh at the local HEAD commit (must be
pushed) -> --push LOCAL:POD_PATH files (size-checked) -> run_job.sh (detached) -> watch. NAME is the pod name.

Two modes. Bucket mode (when a GCS key is configured): the repo's runs/ syncs to $BUCKET/runs/NAME/ every
SYNC_MINUTES and at the end (verified). No-bucket mode (no GCS key, or --no-bucket): nothing leaves the pod
until the laptop pulls it: --pull DEST copies text files under runs/ (not graphs/) plus --paths (default
runs/hint_bundle/) and --pull-graphs DEST2 copies runs/hint_graphs/ whole (~42 GB+), by rsync (tar fallback),
then checks every file's size against the pod's listing. Pulls run when the job ends (also FAILED/TIMEOUT).

BILLING RUNS WHILE THE POD EXISTS, busy or not. --auto-down deletes the pod only once the outputs are safe:
after a verified pull if --pull/--pull-graphs is given, else after the verified bucket sync (the pod then also
deletes itself, so this works with the laptop asleep). In no-bucket mode the pod never deletes itself and
--auto-down requires --pull. A failed sync or pull keeps the pod and prints the retry command. Otherwise:
`python pod.py down POD_ID`; `python pod.py list` finds forgotten pods.

Credentials come from the environment, filled from a .env file (--env-file, else the nearest .env walking up
from the current directory; existing variables win): RUNPOD_API_KEY, HF_TOKEN, and for bucket mode
GCS_SA_KEY_FILE (path to a service-account JSON key) or GCS_SA_KEY_B64, and BUCKET (gs://...). Secrets are never
printed, passed on a command line, or put in the pod's env (the API and console show pod env).
"""
import argparse, base64, json, os, pathlib, re, shlex, shutil, subprocess, sys, time
import urllib.error, urllib.parse, urllib.request

API = "https://api.runpod.io/v2"  # REST v2 (v1 at rest.runpod.io was retired 2026-11-15)
UA = "curl/8.4.0"  # Cloudflare has 403'd (error 1010) the default Python-urllib User-Agent
REPO = pathlib.Path(__file__).resolve().parents[2]
REPO_URL = "https://github.com/wharrison2/gnn-interp.git"
POD_REPO = "/root/gnn-interp"  # where setup_pod.sh clones on the pod
# torch 2.9.1 + CUDA 12.9 on Ubuntu 24.04 (Python 3.12; numpy 2.5 needs >= 3.12), like the GCP VM image.
IMAGE = "runpod/pytorch:3.0.0-cu1290-torch291-ubuntu2404"
TERMINAL = ("DONE", "FAILED", "TIMEOUT")
TEXT_EXT = ("json", "jsonl", "txt", "log", "csv", "md", "yaml", "yml")
PULL_PATHS = ["hint_bundle"]  # under runs/: pulled whole with --pull (plus text files)
GRAPH_PATHS = ["hint_graphs"]  # under runs/: the whole build dir (graphs/, records/, resid/), --pull-graphs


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


def has_gcs_key():
    return bool(os.environ.get("GCS_SA_KEY_FILE") or os.environ.get("GCS_SA_KEY_B64"))


def secrets_script(hf_token, name, bucket=None, key_b64=None):
    """Shell script (sent as ssh stdin, so nothing shows in ps or history) writing /root/.pod.env and, in bucket
    mode, the GCS key. Without a bucket it sets NO_BUCKET=1."""
    env = {"HF_TOKEN": hf_token, "RUN_NAME": name, "HF_HOME": "/root/hf"}
    env.update({"BUCKET": bucket, "GOOGLE_APPLICATION_CREDENTIALS": "/root/.gcs_key.json"} if bucket
               else {"NO_BUCKET": "1"})
    body = "".join(f"{k}={shlex.quote(v)}\n" for k, v in env.items())
    out = f"set -e\numask 077\ncat > /root/.pod.env <<'EOF_ENV'\n{body}EOF_ENV\n"
    if bucket:
        key = "\n".join(key_b64[i:i + 76] for i in range(0, len(key_b64), 76))
        out += f"base64 -d > /root/.gcs_key.json <<'EOF_KEY'\n{key}\nEOF_KEY\n"
    return out + "echo secrets written\n"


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
    """The pod's JSON, or None once it no longer exists (404, or status TERMINATED)."""
    try:
        p = api("GET", f"/pods/{pod_id}")
    except ApiError as e:
        if e.code == 404:
            return None
        raise
    return None if p.get("status") == "TERMINATED" else p


def list_pods():
    """Every pod (v2 lists are cursor-paginated)."""
    pods, cursor = [], None
    while True:
        d = api("GET", "/pods" + (f"?cursor={urllib.parse.quote(cursor)}" if cursor else ""))
        pods += d.get("pods") or []
        cursor = (d.get("pagination") or {}).get("nextCursor")
        if not ((d.get("pagination") or {}).get("hasNextPage") and cursor):
            return pods


def gpu_types(cloud="SECURE", min_ram=None, cuda=None):
    """Catalog GPU types with pod stock (`availability`) in `cloud` for 1 GPU, filtered by host RAM and CUDA
    like pod placement."""
    q = {"include": "AVAILABILITY", "product": "POD", "cloud": cloud, "count": 1}
    if min_ram:
        q["minRamPerGpu"] = min_ram
    if cuda:
        q["cudaVersions"] = cuda
    return api("GET", "/catalog/gpus?" + urllib.parse.urlencode(q)).get("gpus") or []


def price(g, cloud="SECURE"):
    return (g.get("price") or {}).get(cloud.lower())


def pick_gpus(types, min_vram=80, match="A100|H100", cloud="SECURE"):
    """NVIDIA types with >= min_vram GB, id matching `match`, offered in `cloud`, with stock; cheapest first."""
    ok = [g for g in types if (g.get("memory") or 0) >= min_vram and g.get("availability", "NONE") != "NONE"
          and price(g, cloud) is not None and "NVIDIA" in g.get("id", "") and re.search(match, g["id"])
          and g.get(cloud.lower())]
    return sorted(ok, key=lambda g: price(g, cloud))


def pod_body(name, gpu_id, cloud="SECURE", disk=150, image=IMAGE, min_ram=64, pubkey=None, cuda=None):
    """POST /pods body (one GPU type: v2 has no fallback list). Pod env is visible in the API and console: never
    put secrets in it. No `mounts`: everything lives on the container disk."""
    env = {"HF_HOME": "/root/hf"}
    if pubkey:
        env["PUBLIC_KEY"] = pubkey  # the image's sshd authorises it (startSsh keeps an explicit PUBLIC_KEY)
    gpu = {"id": gpu_id, "count": 1, "minRamPerGpu": min_ram}
    if cuda:
        gpu["allowedCudaVersions"] = cuda.split(",")
    return {"name": name, "image": image, "cloud": cloud, "disk": disk, "gpu": gpu, "ports": ["22/tcp"],
            "env": env, "startSsh": True}


def ssh_target(pod):
    """(host, port) of the pod's direct (public 22/tcp) ssh, or None until it is RUNNING with a public port."""
    pod = pod or {}
    if pod.get("status") != "RUNNING":
        return None
    d = (pod.get("ssh") or {}).get("direct") or next(  # else the live port map (same data)
        ({"host": x.get("ip"), "port": x.get("public")} for x in (pod.get("runtime") or {}).get("ports") or []
         if x.get("private") == 22 and x.get("type") == "tcp"), {})
    return (d["host"], int(d["port"])) if d.get("host") and d.get("port") else None


def summary(p):
    return (f"{p.get('id', '?'):16} {str(p.get('name')):24} {str(p.get('status')):12} "
            f"{(p.get('gpu') or {}).get('id', '?'):24} ${p.get('cost', '?')}/h")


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


def run_setup(target, key, sha, timeout_s=3600, poll_s=20):
    """Run setup_pod.sh detached (an ssh drop can't kill it), then poll for its exit code; tolerate ssh blips."""
    ssh_run(target, key, "rm -f /root/.setup_exit; setsid nohup bash -c "
                         f"'bash /root/setup_pod.sh {sha} < /dev/null > /root/setup.log 2>&1; "
                         "echo $? > /root/.setup_exit' > /dev/null 2>&1 &")
    t0, seen = time.time(), 0
    while time.time() - t0 < timeout_s:
        time.sleep(poll_s)
        r = ssh_run(target, key, "cat /root/.setup_exit 2>/dev/null; echo ---; cat /root/setup.log",
                    capture=True, check=False)
        if r.returncode:
            continue  # ssh blip: the setup keeps running on the pod
        code, _, rest = r.stdout.partition("---\n")
        lines = rest.splitlines()
        for line in lines[seen:]:
            print(line, file=sys.stderr)
        seen = max(seen, len(lines))
        if code.strip():
            if code.strip() != "0":
                raise RuntimeError(f"setup_pod.sh failed (exit {code.strip()}); see /root/setup.log on the pod")
            ssh_run(target, key, f"test -f /root/.setup_done && grep -q {sha} /root/.setup_done")
            return
    raise RuntimeError(f"setup_pod.sh still running after {timeout_s} s")


def wait_ready(pod_id, key, timeout_s=900):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        p = get_pod(pod_id)
        if p is None or p.get("status") == "ERROR":
            raise RuntimeError(f"pod {pod_id} is {'gone' if p is None else p['status']}")
        t = ssh_target(p)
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
        sys.exit(f"no public ssh port yet (status {p.get('status')}); retry shortly")
    return t


# ---------------------------------------------------------------- push / pull

def parse_push(spec):
    """'LOCAL:POD_PATH' -> (local Path, absolute pod path; relative = under the pod's repo). Local must be a file."""
    local, sep, remote = spec.partition(":")
    if not (sep and local and remote):
        sys.exit(f"--push {spec!r}: expected LOCAL_FILE:POD_PATH")
    path = pathlib.Path(local).expanduser()
    if not path.is_file():
        sys.exit(f"--push {spec!r}: {path} is not a file")
    return path, remote if remote.startswith("/") else f"{POD_REPO}/{remote}"


def push(target, key, local, remote):
    """Copy one file to the pod over ssh stdin and check its size there."""
    q = shlex.quote(remote)
    with open(local, "rb") as f:
        r = subprocess.run(ssh_base(target, key) + [f"mkdir -p $(dirname {q}) && cat > {q} && stat -c %s {q}"],
                           stdin=f, capture_output=True)
    got, want = r.stdout.decode().strip(), str(local.stat().st_size)
    if r.returncode or got != want:
        raise RuntimeError(f"push {local} -> {remote} failed (pod size {got or '?'}, local {want})")
    print(f"pushed {local} -> {remote} ({want} bytes)", file=sys.stderr)


def manifest_cmd(paths, text):
    """Remote command listing '<size>\\t./<path>' (relative to runs/) of the files to pull."""
    finds = []
    if text:
        names = " -o ".join(f"-name '*.{e}'" for e in TEXT_EXT)
        finds.append(f"find . -type f \\( {names} \\) -not -path '*/graphs/*'")
        finds.append("find ./_jobs -type f")  # job markers (status, synced, cmd, pid) have no extension
    finds += [f"find {shlex.quote('./' + p)} -type f" for p in paths]
    listed = "; ".join(f"{x} -printf '%s\\t%p\\n' 2>/dev/null" for x in finds)
    return f"cd {POD_REPO}/runs && {{ {listed}; true; }}"


def parse_manifest(text):
    """{relative path: size} from manifest_cmd output."""
    out = {}
    for line in text.splitlines():
        size, sep, path = line.partition("\t")
        if sep and size.isdigit():
            out[path[2:] if path.startswith("./") else path] = int(size)
    return out


def check_pulled(dest, manifest):
    """Problems (missing or different-size files under dest); empty = verified."""
    bad = []
    for rel, size in sorted(manifest.items()):
        f = pathlib.Path(dest) / rel
        if not f.is_file():
            bad.append(f"missing {rel}")
        elif f.stat().st_size != size:
            bad.append(f"size {rel}: local {f.stat().st_size} != pod {size}")
    return bad


def norm_paths(paths):
    return [p[5:] if p.startswith("runs/") else p for p in paths]


def free_bytes(path):
    p = pathlib.Path(path).expanduser().resolve()
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free


def pull(target, key, dest, paths, text=True):
    """Copy the selected files under the pod's runs/ into dest and verify them. Returns a list of problems."""
    r = ssh_run(target, key, manifest_cmd(paths, text), capture=True, check=False)
    man = parse_manifest(r.stdout or "")
    if r.returncode or not man:
        return [f"nothing to pull (manifest exit {r.returncode}, {len(man)} files)"]
    for p in paths:
        if not any(f == p or f.startswith(p.rstrip("/") + "/") for f in man):
            print(f"WARNING: runs/{p} does not exist on the pod (pulling the rest)", file=sys.stderr)
    total, dest = sum(man.values()), pathlib.Path(dest).expanduser()
    if total > free_bytes(dest) - 2e9:
        return [f"{total / 1e9:.1f} GB to pull but only {free_bytes(dest) / 1e9:.1f} GB free at {dest}"]
    print(f"pulling {len(man)} files, {total / 1e9:.2f} GB -> {dest}", file=sys.stderr)
    dest.mkdir(parents=True, exist_ok=True)
    listing = "".join(f"{p}\n" for p in sorted(man))
    if shutil.which("rsync") and ssh_run(target, key, "command -v rsync", capture=True, check=False).returncode == 0:
        sh = shlex.join(ssh_base(target, key)[:-1])
        subprocess.run(["rsync", "-a", "--partial", "--files-from=-", "-e", sh,
                        f"{ssh_base(target, key)[-1]}:{POD_REPO}/runs/", f"{dest}/"], input=listing, text=True)
    else:  # tar stream over ssh
        ssh_run(target, key, "cat > /tmp/pull.list", stdin=listing)
        src = subprocess.Popen(ssh_base(target, key) + [f"cd {POD_REPO}/runs && tar -cf - -T /tmp/pull.list"],
                               stdout=subprocess.PIPE)
        subprocess.run(["tar", "-xf", "-", "-C", str(dest)], stdin=src.stdout)
        src.wait()
    bad = check_pulled(dest, man)
    print(f"pull verify: {len(man)} files, {total} bytes, {len(bad)} problems", file=sys.stderr)
    return bad


def pull_all(pod_id, target, a):
    """--pull and --pull-graphs. True if every requested pull verified; else prints what failed and the retry."""
    jobs = []
    if a.pull:
        jobs.append((a.pull, norm_paths(a.paths or PULL_PATHS), True))
    if a.pull_graphs:
        jobs.append((a.pull_graphs, GRAPH_PATHS, False))
    bad = []
    for dest, paths, text in jobs:
        bad += [f"{dest}: {b}" for b in pull(target, a.key, dest, paths, text)]
    if bad:
        retry = f"python {sys.argv[0]} pull {pod_id}" + (f" --dest {a.pull}" if a.pull else "") + \
            (f" --paths {' '.join(a.paths)}" if a.paths else "") + \
            (f" --pull-graphs {a.pull_graphs}" if a.pull_graphs else "") + " --down"
        print("\n!!! PULL NOT VERIFIED; pod " + pod_id + " KEPT (still billing):\n  " + "\n  ".join(bad[:20]) +
              f"\n  retry:  {retry}\n  or give up:  python {sys.argv[0]} down {pod_id}", file=sys.stderr)
    return not bad


def cmd_pull(a):
    if not (a.pull or a.pull_graphs):
        sys.exit("give --dest and/or --pull-graphs")
    if not pull_all(a.pod_id, target_of(a.pod_id), a):
        sys.exit(1)
    if a.down and not down(a.pod_id):
        sys.exit(1)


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
    for g in pick_gpus(gpu_types(a.cloud, a.min_ram), a.min_vram, a.match, a.cloud):
        print(f"  {g['id']:36} {g.get('memory')}GB  ${price(g, a.cloud)}/h  {g.get('availability')}")


def cmd_list(a):
    pods = list_pods()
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
    """Delete the pod (204) and confirm it is gone: GET 404 (or TERMINATED) and absent from a fresh list (so a
    404 from a wrong key or account is not taken for success). True on success."""
    try:
        api("DELETE", f"/pods/{pod_id}")
    except ApiError as e:
        if e.code != 404:
            print(f"DELETE failed: {e}", file=sys.stderr)
    for _ in range(12):
        if get_pod(pod_id) is None and not any(p.get("id") == pod_id and p.get("status") != "TERMINATED"
                                               for p in list_pods()):
            print(f"pod {pod_id} deleted (confirmed 404, not listed)")
            return True
        time.sleep(5)
    print(f"!!! pod {pod_id} STILL EXISTS: check `python pod.py list` and the console", file=sys.stderr)
    return False


def cmd_down(a):
    if not all([down(p) for p in a.pod_ids]):
        sys.exit(1)


def create_pod(body_for, gpu_ids):
    """POST /pods with each GPU type in turn (v2 places exactly one type) until one is created. 400 (no capacity
    for this type) and 403 (pool not accessible) try the next; anything else (402 balance, 409 quota, 422) stops."""
    err = None
    for gid in gpu_ids:
        try:
            return api("POST", "/pods", body_for(gid))
        except ApiError as e:
            if e.code not in (400, 403):
                raise
            err = e
            print(f"  {gid}: {e}", file=sys.stderr)
    raise err


def up(a):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,40}", a.name):
        sys.exit("--name: lowercase letters, digits and dashes (it names the bucket folder runs/NAME/)")
    if a.gpu:
        ids = [a.gpu]
    else:
        gs = pick_gpus(gpu_types(a.cloud, a.min_ram, a.cuda), a.min_vram, a.match, a.cloud)
        if not gs:
            sys.exit(f"no {a.match} GPU >= {a.min_vram} GB with stock in {a.cloud}; try --cloud COMMUNITY")
        ids = [g["id"] for g in gs]
        print("candidates: " + ", ".join(f"{g['id']} ${price(g, a.cloud)}/h" for g in gs), file=sys.stderr)
    pub = pathlib.Path(a.key + ".pub")
    pubkey = pub.read_text().strip() if pub.exists() else None
    pod = create_pod(lambda gid: pod_body(a.name, gid, a.cloud, a.disk, a.image, a.min_ram, pubkey, a.cuda), ids)
    pid = pod.get("id")
    print(f"POD_ID={pid}  {(pod.get('gpu') or {}).get('id')} (${pod.get('cost', '?')}/h)\n"
          f"  TEAR DOWN:  python {sys.argv[0]} down {pid}    <-- billing runs until you do", file=sys.stderr)
    return pid


def start_job(pod_id, target, a, job):
    for spec in a.push:
        push(target, a.key, *parse_push(spec))
    # the pod deletes itself (bucket mode only) unless the laptop still has to pull
    self_down = a.auto_down and not (a.pull or a.pull_graphs)
    env = f"JOB={job} AUTO_DOWN={int(self_down)} MAX_HOURS={a.max_hours:g} SYNC_MINUTES={a.sync_minutes}"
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


def check_job_args(a, bucket):
    if not a.command:
        sys.exit("give the command after --")
    for spec in a.push:
        parse_push(spec)
    if not bucket and a.auto_down and not a.pull:
        sys.exit("no-bucket mode: --auto-down needs --pull DEST (else the outputs die with the pod)")


def cmd_launch(a):
    bucket = has_gcs_key() and not a.no_bucket
    need("RUNPOD_API_KEY", "HF_TOKEN", *(["BUCKET"] if bucket else []))
    check_job_args(a, bucket)
    print(f"mode: {'bucket ' + os.environ['BUCKET'] if bucket else 'no bucket (outputs stay on the pod until pulled)'}",
          file=sys.stderr)
    key_b64, sha = gcs_key_b64() if bucket else None, pushed_commit()
    pod_id = up(a)
    try:
        target = wait_ready(pod_id, a.key)
        ssh_run(target, a.key, "bash -s", stdin=secrets_script(
            os.environ["HF_TOKEN"], a.name, os.environ["BUCKET"] if bucket else None, key_b64))
        setup = (pathlib.Path(__file__).parent / "setup_pod.sh").read_text()
        # copy, then run: a script fed to `bash -s` can have its rest eaten by any command reading stdin
        ssh_run(target, a.key, "cat > /root/setup_pod.sh", stdin=setup)
        run_setup(target, a.key, sha)
        job = time.strftime("%Y%m%d-%H%M%S")
        start_job(pod_id, target, a, job)
    except BaseException as e:  # incl. Ctrl-C: never leave a half-set-up pod behind silently
        print(f"\nlaunch failed: {e}", file=sys.stderr)
        if a.auto_down:
            down(pod_id)
        else:
            print(f"!!! pod {pod_id} is still billing: python {sys.argv[0]} down {pod_id}", file=sys.stderr)
        sys.exit(1)
    if a.auto_down or a.watch or a.pull or a.pull_graphs:
        watch(pod_id, job, a)


def cmd_run(a):
    check_job_args(a, bucket=True)  # the pod's own mode decides; run_job.sh never self-deletes without a bucket
    job = time.strftime("%Y%m%d-%H%M%S")
    start_job(a.pod_id, target_of(a.pod_id), a, job)
    if a.auto_down or a.watch or a.pull or a.pull_graphs:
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
        r = ssh_run(t, a.key, f"echo $(cat {d}/status 2>/dev/null); echo $(cat {d}/synced 2>/dev/null); tail -n 1 {d}/job.log 2>/dev/null; true",
                    capture=True, check=False) if t else None  # $(...) strips trailing newlines: one line each
        if not r or r.returncode:
            fails += 1
            print(f"[{time.strftime('%H:%M')}] ssh failed ({fails})", file=sys.stderr)
            time.sleep(a.poll)
            continue
        fails = 0
        status, synced, last = (r.stdout.split("\n", 2) + ["", ""])[:3]
        print(f"[{time.strftime('%H:%M')}] {status.strip()} | {last.strip()[:150]}", flush=True)
        if status.startswith(TERMINAL) and synced.strip():
            # synced: "ok ..." (bucket sync verified), "local ..." (no-bucket mode), else the bucket sync failed
            if status.startswith("FAILED") or not synced.startswith(("ok", "local")):
                ssh_run(t, a.key, f"tail -n 30 {d}/job.log", check=False)
            pulling = a.pull or a.pull_graphs
            if pulling and not pull_all(pod_id, t, a):
                sys.exit(1)
            if not synced.startswith(("ok", "local")):
                sys.exit(f"!!! final bucket sync NOT verified ({synced.strip()}); pod {pod_id} kept so nothing is "
                         f"lost. Fix, then: python {sys.argv[0]} down {pod_id}")
            if synced.startswith("local") and not pulling:
                print(f"job ended ({status.strip()}); no bucket and no --pull: outputs are only on the pod.\n"
                      f"  pull:  python {sys.argv[0]} pull {pod_id} --dest DIR --down\n"
                      f"  POD STILL BILLING: python {sys.argv[0]} down {pod_id}")
                return
            if not a.auto_down:
                print(f"job ended ({status.strip()}), outputs safe ({synced.strip()}). "
                      f"POD STILL BILLING: python {sys.argv[0]} down {pod_id}")
                return
            m = bucket_marker(name, job) if synced.startswith("ok") and not pulling else ""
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
        p.add_argument("--min-ram", type=int, default=64, help="host RAM GB per GPU (bf16 load spike)")
        p.add_argument("--match", default="A100|H100", help="regex on the GPU type id")
        p.add_argument("--cloud", choices=["SECURE", "COMMUNITY"], default="SECURE")

    def pull_args(p, dest_flag="--pull"):
        p.add_argument(dest_flag, dest="pull", metavar="DEST",
                       help="laptop dir: text files under runs/ (not graphs/) + --paths, pulled when the job ends")
        p.add_argument("--paths", nargs="+", help=f"under runs/, pulled whole (default {' '.join(PULL_PATHS)})")
        p.add_argument("--pull-graphs", metavar="DEST2", help=f"also pull runs/{GRAPH_PATHS[0]}/ whole here")

    def job_args(p):
        p.add_argument("--auto-down", action="store_true", help="delete the pod once outputs are safe (verified pull, else verified bucket sync)")
        p.add_argument("--watch", action="store_true", help="watch without deleting the pod")
        p.add_argument("--max-hours", type=float, default=0, help="kill the job after this long (0 = no limit)")
        p.add_argument("--sync-minutes", type=int, default=10)
        p.add_argument("--poll", type=int, default=60, help="watch interval, seconds")
        p.add_argument("--push", action="append", default=[], metavar="LOCAL:POD_PATH",
                       help="copy a file to the pod before the job (POD_PATH relative to the repo); repeatable")
        pull_args(p)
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
    s = sub.add_parser("pull", help="pull (and verify) outputs of an ended job; --down deletes the pod after")
    s.add_argument("pod_id")
    pull_args(s, "--dest")
    s.add_argument("--down", action="store_true")
    s.set_defaults(fn=cmd_pull)
    s = sub.add_parser("launch")
    gpu_args(s)
    s.add_argument("--no-bucket", action="store_true", help="no-bucket mode even if a GCS key is configured")
    s.add_argument("--name", required=True, help="pod name (= bucket folder runs/NAME/ in bucket mode); fresh per run")
    s.add_argument("--gpu", help="exact GPU type id, skipping discovery")
    s.add_argument("--disk", type=int, default=150, help="container disk GB (models ~21, deps, graph staging)")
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
    pull_args(s)
    s.set_defaults(fn=cmd_watch)

    a = ap.parse_args(argv)
    if getattr(a, "command", None) and a.command[0] == "--":
        a.command = a.command[1:]
    return a


if __name__ == "__main__":
    args = main()
    used = load_env(args.env_file)
    print(f"env: {used or 'no .env found'}", file=sys.stderr)
    need("RUNPOD_API_KEY")
    try:
        args.fn(args)
    except ApiError as e:
        sys.exit(f"RunPod API error {e}")
