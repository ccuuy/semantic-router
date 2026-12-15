"""Prepare the isolated PR #8021 smoke environment on a Colab GPU VM."""

import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

ROOT = Path("/content/sr8021")
RESULTS = ROOT / "results"
REVISION = "808a8c8e7b132ddf467e313ad67c1d8e8d06424e"
ROOT.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)


def command(args, *, cwd=None, env=None):
    print("+", " ".join(map(str, args)), flush=True)
    subprocess.run(args, cwd=cwd, env=env, check=True, timeout=1200)


def prepare_python():
    venv = ROOT / "venv"
    python = venv / "bin/python"
    uv = shutil.which("uv")
    if uv:
        command(
            [
                uv,
                "venv",
                "--seed",
                "--allow-existing",
                "--python",
                sys.executable,
                str(venv),
            ]
        )
    elif not python.exists():
        command([sys.executable, "-m", "venv", str(venv)])
    packages = ["vllm==0.35.0", "vllm-router==0.1.17", "requests", "pyyaml"]
    if uv:
        command([uv, "pip", "install", "--python", str(python), *packages])
    else:
        command([str(python), "-m", "pip", "install", *packages])
    with (RESULTS / "pip-freeze.txt").open("w") as f:
        subprocess.run([str(python), "-m", "pip", "freeze"], stdout=f, check=True)
    command(
        [
            str(python),
            "-c",
            "import torch; print(torch.__version__, torch.version.cuda); "
            "print(torch.cuda.get_device_name()); "
            'print((torch.ones(16, device="cuda") * 2).sum().item())',
        ]
    )
    return "python_ready"


def prepare_sr():
    source = ROOT / "source"
    if not (source / ".git").exists():
        source.mkdir(exist_ok=True)
        command(["git", "init", str(source)])
        command(
            [
                "git",
                "remote",
                "add",
                "origin",
                "https://github.com/vllm-project/semantic-router.git",
            ],
            cwd=source,
        )
    command(["git", "fetch", "--depth", "1", "origin", REVISION], cwd=source)
    command(["git", "checkout", "--detach", REVISION], cwd=source)
    with urllib.request.urlopen("https://go.dev/dl/?mode=json", timeout=30) as r:
        versions = json.load(r)
    release = next(v for v in versions if v["stable"])
    archive_info = next(
        x
        for x in release["files"]
        if x["os"] == "linux" and x["arch"] == "amd64" and x["kind"] == "archive"
    )
    archive = ROOT / archive_info["filename"]
    urllib.request.urlretrieve("https://go.dev/dl/" + archive.name, archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != archive_info["sha256"]:
        raise RuntimeError("Go archive checksum mismatch")
    with tarfile.open(archive) as f:
        f.extractall(ROOT, filter="data")
    env = {
        **os.environ,
        "PATH": str(ROOT / "go/bin") + ":" + os.environ["PATH"],
        "GOMAXPROCS": "4",
        "GOFLAGS": "-p=4",
    }
    command(["go", "version"], env=env)
    command(["make", "build-router"], cwd=source, env=env)
    (RESULTS / "sr-revision.txt").write_text(REVISION + "\n")
    return "sr_ready"


if __name__ == "__main__":
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(prepare_python), pool.submit(prepare_sr)]
        for job in concurrent.futures.as_completed(jobs):
            print(job.result(), flush=True)
    print("setup_seconds:", time.monotonic() - start, flush=True)
