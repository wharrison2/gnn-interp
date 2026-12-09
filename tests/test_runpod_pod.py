"""scripts/runpod/pod.py: .env parsing, GPU picking, pod body, ssh target, secrets script, CLI (no network)."""
import base64
import importlib.util
import json
import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("runpod_pod", ROOT / "scripts/runpod/pod.py")
pod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pod)

TYPES = [  # canned GraphQL gpuTypes
    {"id": "NVIDIA H100 80GB HBM3", "memoryInGb": 80, "secureCloud": True, "communityCloud": True,
     "lowestPrice": {"uninterruptablePrice": 2.69, "stockStatus": "Low"}},
    {"id": "NVIDIA A100 80GB PCIe", "memoryInGb": 80, "secureCloud": True, "communityCloud": False,
     "lowestPrice": {"uninterruptablePrice": 1.19, "stockStatus": "High"}},
    {"id": "NVIDIA A100-SXM4-40GB", "memoryInGb": 40, "secureCloud": True, "communityCloud": True,
     "lowestPrice": {"uninterruptablePrice": 0.9, "stockStatus": "High"}},
    {"id": "NVIDIA H100 PCIe", "memoryInGb": 80, "secureCloud": True, "communityCloud": True,
     "lowestPrice": {"uninterruptablePrice": None, "stockStatus": None}},  # no stock
    {"id": "NVIDIA H200", "memoryInGb": 141, "secureCloud": True, "communityCloud": True,
     "lowestPrice": {"uninterruptablePrice": 3.59, "stockStatus": "Medium"}},
    {"id": "AMD Instinct MI300X OAM", "memoryInGb": 192, "secureCloud": True, "communityCloud": False,
     "lowestPrice": {"uninterruptablePrice": 2.49, "stockStatus": "Low"}},
    {"id": "NVIDIA RTX A6000", "memoryInGb": 48, "secureCloud": True, "communityCloud": True,
     "lowestPrice": None},
]


def ids(gs):
    return [g["id"] for g in gs]


def test_pick_gpus_default_cheapest_first():
    assert ids(pod.pick_gpus(TYPES)) == ["NVIDIA A100 80GB PCIe", "NVIDIA H100 80GB HBM3"]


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
                          capture_output=True, text=True, check=True).stdout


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


def test_pod_body_has_no_secrets():
    b = pod.pod_body("gnn-x", ["NVIDIA A100 80GB PCIe"], pubkey="ssh-ed25519 AAA me", cuda="12.9,13.0")
    assert b["env"] == {"HF_HOME": "/root/hf", "PUBLIC_KEY": "ssh-ed25519 AAA me"}
    assert b["allowedCudaVersions"] == ["12.9", "13.0"] and b["cloudType"] == "SECURE"
    assert b["ports"] == ["22/tcp"] and b["containerDiskInGb"] == 150
    assert "allowedCudaVersions" not in pod.pod_body("gnn-x", ["g"])


def test_ssh_target():
    assert pod.ssh_target({"publicIp": "1.2.3.4", "portMappings": {"22": 40022}}) == ("1.2.3.4", 40022)
    assert pod.ssh_target({"publicIp": "1.2.3.4", "portMappings": [{"privatePort": 22, "publicPort": 5}]}) \
        == ("1.2.3.4", 5)
    assert pod.ssh_target({"publicIp": "", "portMappings": {}}) is None
    assert pod.ssh_target(None) is None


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
