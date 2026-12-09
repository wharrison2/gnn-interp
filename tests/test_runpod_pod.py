"""scripts/runpod/pod.py: .env parsing, GPU picking, pod body, ssh target, secrets script, CLI (no network)."""
import base64
import os
import importlib.util
import json
import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("runpod_pod", ROOT / "scripts/runpod/pod.py")
pod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pod)

def gpu(id_, mem, avail, secure=2.0, community=1.0, in_secure=True, in_community=True):
    """A canned v2 /catalog/gpus entry (include=AVAILABILITY&product=POD, for one cloud)."""
    return {"id": id_, "name": id_, "manufacturer": "AMD" if id_.startswith("AMD") else "NVIDIA", "memory": mem,
            "secure": in_secure, "community": in_community, "price": {"secure": secure, "community": community},
            "maxCount": {"secure": 8, "community": 8}, "availability": avail}


TYPES = [
    gpu("NVIDIA H100 80GB HBM3", 80, "LOW", 4.39, 2.69),
    gpu("NVIDIA A100 80GB PCIe", 80, "HIGH", 2.09, 1.19, in_community=False),
    gpu("NVIDIA A100-SXM4-40GB", 40, "HIGH", 1.5, 0.9),
    gpu("NVIDIA H100 PCIe", 80, "NONE", 2.89, 1.99),  # no stock
    gpu("NVIDIA H200", 141, "MEDIUM", 5.29, 3.59),
    gpu("AMD Instinct MI300X OAM", 192, "LOW", 2.49, 1.0, in_community=False),
    gpu("NVIDIA RTX A6000", 48, "HIGH", 0.5, 0.3),
]

# canned v2 GET /v2/pods/{id} (trimmed; ids and IPs made up)
POD = {"id": "abc123", "name": "gnn-x", "status": "RUNNING", "cost": 2.09, "cloud": "SECURE",
       "gpu": {"id": "NVIDIA A100 80GB PCIe", "count": 1, "memory": 117, "vcpuCount": 16},
       "ports": ["22/tcp"], "env": {"HF_HOME": "/root/hf"}, "mounts": {},
       "ssh": {"direct": {"host": "1.2.3.4", "port": 40022, "username": "root", "command": "ssh root@1.2.3.4 -p 40022"},
               "proxy": {"host": "ssh.runpod.io", "port": 22, "username": "abc123-64411eb2",
                         "command": "ssh abc123-64411eb2@ssh.runpod.io"}},
       "runtime": {"uptime": 60, "ports": [{"ip": "1.2.3.4", "private": 22, "public": 40022, "type": "tcp"}]}}


def ids(gs):
    return [g["id"] for g in gs]


def test_pick_gpus_default_cheapest_first():
    assert ids(pod.pick_gpus(TYPES)) == ["NVIDIA A100 80GB PCIe", "NVIDIA H100 80GB HBM3"]
    assert pod.price(TYPES[0], "COMMUNITY") == 2.69


def test_pick_gpus_community_and_match():
    assert ids(pod.pick_gpus(TYPES, cloud="COMMUNITY")) == ["NVIDIA H100 80GB HBM3"]
    assert ids(pod.pick_gpus(TYPES, match="H100|H200")) == ["NVIDIA H100 80GB HBM3", "NVIDIA H200"]
    assert ids(pod.pick_gpus(TYPES, min_vram=40, match="A100")) == ["NVIDIA A100-SXM4-40GB", "NVIDIA A100 80GB PCIe"]
    assert pod.pick_gpus(TYPES, min_vram=200, match=".") == []


def test_parse_env():
    text = """# comment
RUNPOD_API_KEY=rpa_abc
export HF_TOKEN="hf_x y"
GCS_SA_KEY_FILE='~/k.json'
BUCKET=gs://b  # trailing comment
not a line
EMPTY=
"""
    assert pod.parse_env(text) == {"RUNPOD_API_KEY": "rpa_abc", "HF_TOKEN": "hf_x y", "GCS_SA_KEY_FILE": "~/k.json",
                                   "BUCKET": "gs://b", "EMPTY": ""}


def test_load_env_walks_up_and_keeps_existing(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("RUNPOD_API_KEY=from_file\nHF_TOKEN=hf_file\n")
    sub = tmp_path / "a" / "b"
    sub.mkdir(parents=True)
    monkeypatch.chdir(sub)
    monkeypatch.setenv("HF_TOKEN", "hf_env")
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    assert pod.load_env() == tmp_path / ".env"
    assert pod.os.environ["RUNPOD_API_KEY"] == "from_file" and pod.os.environ["HF_TOKEN"] == "hf_env"


def test_gcs_key_b64_checks_type(tmp_path, monkeypatch):
    key = tmp_path / "k.json"
    key.write_text(json.dumps({"type": "service_account", "private_key": "secret"}))
    monkeypatch.setenv("GCS_SA_KEY_FILE", str(key))
    assert json.loads(base64.b64decode(pod.gcs_key_b64()))["type"] == "service_account"
    key.write_text(json.dumps({"type": "authorized_user"}))
    with pytest.raises(SystemExit):
        pod.gcs_key_b64()


def _run_secrets(tmp_path, script):
    script = script.replace("/root/", f"{tmp_path}/")
    subprocess.run(["bash", "-s"], input=script, text=True, check=True, capture_output=True)
    return subprocess.run(["bash", "-c", f"set -a; . {tmp_path}/.pod.env; printf '%s|%s|%s|%s' \"$HF_TOKEN\" "
                           "\"${BUCKET:-}\" \"$RUN_NAME\" \"${NO_BUCKET:-}\""],
                          capture_output=True, text=True, check=True,
                          env={"PATH": os.environ["PATH"]}).stdout  # the pod's own NO_BUCKET etc. must not leak in


def test_secrets_script_roundtrip(tmp_path):
    """The script recreates the values exactly (quoting), via heredocs only (nothing on a command line)."""
    key_b64 = base64.b64encode(json.dumps({"type": "service_account", "k": "v" * 300}).encode()).decode()
    script = pod.secrets_script("hf_a'b $c", "run-1", "gs://bkt", key_b64)
    assert _run_secrets(tmp_path, script) == "hf_a'b $c|gs://bkt|run-1|"
    assert json.loads((tmp_path / ".gcs_key.json").read_text())["k"] == "v" * 300
    assert oct((tmp_path / ".pod.env").stat().st_mode & 0o777) == "0o600"


def test_secrets_script_no_bucket(tmp_path):
    script = pod.secrets_script("hf_x", "run-2")
    assert "gcs_key" not in script.replace("GOOGLE", "")
    assert _run_secrets(tmp_path, script) == "hf_x||run-2|1"
    assert not (tmp_path / ".gcs_key.json").exists()


def test_parse_push(tmp_path):
    f = tmp_path / "steps.jsonl"
    f.write_text("{}\n")
    assert pod.parse_push(f"{f}:runs/hint_steps.jsonl") == (f, f"{pod.POD_REPO}/runs/hint_steps.jsonl")
    assert pod.parse_push(f"{f}:/tmp/x")[1] == "/tmp/x"
    for bad in [str(f), f"{tmp_path}/missing:runs/x", f"{tmp_path}:runs/x"]:
        with pytest.raises(SystemExit):
            pod.parse_push(bad)


def test_manifest_and_check_pulled(tmp_path):
    man = pod.parse_manifest("12\t./hint_bundle/a.pt\n3\t./_jobs/j/status\nnoise\n5\t./x y.txt\n")
    assert man == {"hint_bundle/a.pt": 12, "_jobs/j/status": 3, "x y.txt": 5}
    (tmp_path / "hint_bundle").mkdir()
    (tmp_path / "hint_bundle/a.pt").write_bytes(b"0" * 12)
    (tmp_path / "x y.txt").write_bytes(b"0" * 4)
    assert pod.check_pulled(tmp_path, man) == ["missing _jobs/j/status", "size x y.txt: local 4 != pod 5"]
    cmd = pod.manifest_cmd(["hint_bundle"], text=True)
    assert "-not -path '*/graphs/*'" in cmd and "find ./hint_bundle -type f" in cmd and "find ./_jobs" in cmd
    assert "-name" not in pod.manifest_cmd(["hint_graphs"], text=False)
    assert pod.norm_paths(["runs/hint_bundle", "x"]) == ["hint_bundle", "x"]


def test_pod_body_v2_shape_no_secrets():
    b = pod.pod_body("gnn-x", "NVIDIA A100 80GB PCIe", pubkey="ssh-ed25519 AAA me", cuda="12.9,13.0")
    assert b == {"name": "gnn-x", "image": pod.IMAGE, "cloud": "SECURE", "disk": 150, "ports": ["22/tcp"],
                 "gpu": {"id": "NVIDIA A100 80GB PCIe", "count": 1, "minRamPerGpu": 64,
                         "allowedCudaVersions": ["12.9", "13.0"]},
                 "env": {"HF_HOME": "/root/hf", "PUBLIC_KEY": "ssh-ed25519 AAA me"}, "startSsh": True}
    assert "allowedCudaVersions" not in pod.pod_body("gnn-x", "g")["gpu"]


def test_ssh_target():
    assert pod.ssh_target(POD) == ("1.2.3.4", 40022)
    no_direct = {**POD, "ssh": {"direct": None, "proxy": POD["ssh"]["proxy"]}}
    assert pod.ssh_target(no_direct) == ("1.2.3.4", 40022)  # from runtime.ports
    assert pod.ssh_target({**no_direct, "runtime": None}) is None  # provisioning / list response
    assert pod.ssh_target({**POD, "status": "EXITED"}) is None
    assert pod.ssh_target(None) is None


def test_summary():
    assert pod.summary(POD).split() == ["abc123", "gnn-x", "RUNNING", "NVIDIA", "A100", "80GB", "PCIe", "$2.09/h"]


def fake_api(responses, calls):
    """api() stand-in: pops canned (status or None, json) per call; records (method, path, body)."""
    def api(method, path, body=None):
        calls.append((method, path, body))
        code, out = responses.pop(0)
        if code:
            raise pod.ApiError(code, json.dumps(out))
        return out
    return api


def test_get_pod_gone(monkeypatch):
    nf = {"title": "Not Found", "status": 404, "detail": "pod not found"}
    monkeypatch.setattr(pod, "api", fake_api([(None, POD), (None, {**POD, "status": "TERMINATED"}), (404, nf)], []))
    assert pod.get_pod("abc123") == POD
    assert pod.get_pod("abc123") is None and pod.get_pod("abc123") is None


def test_list_pods_paginates(monkeypatch):
    calls = []
    monkeypatch.setattr(pod, "api", fake_api([
        (None, {"pods": [POD], "pagination": {"hasNextPage": True, "nextCursor": "c/1="}}),
        (None, {"pods": [{**POD, "id": "p2"}], "pagination": {"hasNextPage": False, "nextCursor": None}})], calls))
    assert [p["id"] for p in pod.list_pods()] == ["abc123", "p2"]
    assert [c[1] for c in calls] == ["/pods", "/pods?cursor=c/1%3D"]


def test_create_pod_tries_next_gpu_type(monkeypatch):
    calls = []
    no_cap = {"title": "Bad Request", "status": 400, "detail": "no capacity"}
    monkeypatch.setattr(pod, "api", fake_api([(400, no_cap), (403, {}), (None, POD)], calls))
    body = lambda gid: pod.pod_body("gnn-x", gid)
    assert pod.create_pod(body, ["g1", "g2", "g3"]) == POD
    assert [(m, p, b["gpu"]["id"]) for m, p, b in calls] == [("POST", "/pods", g) for g in ("g1", "g2", "g3")]
    for code in (402, 409, 422):  # not a capacity problem: stop at the first type
        calls.clear()
        monkeypatch.setattr(pod, "api", fake_api([(code, {}), (None, POD)], calls))
        with pytest.raises(pod.ApiError):
            pod.create_pod(body, ["g1", "g2"])
        assert len(calls) == 1
    monkeypatch.setattr(pod, "api", fake_api([(400, no_cap)], []))
    with pytest.raises(pod.ApiError):
        pod.create_pod(body, ["g1"])


def test_down_confirms(monkeypatch):
    calls = []
    empty = {"pods": [], "pagination": {"hasNextPage": False, "nextCursor": None}}
    monkeypatch.setattr(pod, "api", fake_api([(None, {}), (404, {}), (None, empty)], calls))
    assert pod.down("abc123")
    assert calls == [("DELETE", "/pods/abc123", None), ("GET", "/pods/abc123", None), ("GET", "/pods", None)]


def test_cli_parsing():
    a = pod.main(["launch", "--name", "gnn-t", "--auto-down", "--max-hours", "0.6", "--",
                  "python", "-m", "gnn_interp.hint_graphs", "build", "--out", "runs/x"])
    assert a.cmd == "launch" and a.auto_down and a.max_hours == 0.6 and a.cloud == "SECURE"
    assert a.command == ["python", "-m", "gnn_interp.hint_graphs", "build", "--out", "runs/x"]
    a = pod.main(["run", "pod1", "--", "bash", "-c", "a && b"])
    assert a.pod_id == "pod1" and a.command == ["bash", "-c", "a && b"] and not a.auto_down
    assert pod.main(["down", "p1", "p2"]).pod_ids == ["p1", "p2"]
    assert pod.main(["watch", "p1", "--job", "j", "--auto-down"]).auto_down
    a = pod.main(["launch", "--name", "n", "--no-bucket", "--auto-down", "--pull", "/d", "--pull-graphs", "/g",
                  "--push", "a:runs/a", "--push", "b:runs/b", "--", "true"])
    assert a.no_bucket and a.pull == "/d" and a.pull_graphs == "/g" and a.push == ["a:runs/a", "b:runs/b"]
    a = pod.main(["pull", "p1", "--dest", "/d", "--paths", "runs/hint_bundle", "--down"])
    assert a.pull == "/d" and a.paths == ["runs/hint_bundle"] and a.down and a.pull_graphs is None
    assert pod.main(["watch", "p1", "--job", "j", "--pull", "/d"]).pull == "/d"


def test_no_bucket_auto_down_needs_pull():
    with pytest.raises(SystemExit):
        pod.check_job_args(pod.main(["launch", "--name", "n", "--auto-down", "--", "true"]), bucket=False)
    pod.check_job_args(pod.main(["launch", "--name", "n", "--auto-down", "--pull", "/d", "--", "true"]), bucket=False)
    pod.check_job_args(pod.main(["launch", "--name", "n", "--auto-down", "--", "true"]), bucket=True)


@pytest.mark.parametrize("script", ["setup_pod.sh", "run_job.sh"])
def test_shell_syntax(script):
    subprocess.run(["bash", "-n", str(ROOT / "scripts/runpod" / script)], check=True)
