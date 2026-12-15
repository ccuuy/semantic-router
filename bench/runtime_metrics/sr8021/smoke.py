"""Real two-model SR -> vLLM Router -> vLLM smoke run; no fabricated metrics."""

import json
import os
import re
import signal
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import requests
import yaml

ROOT = Path("/content/sr8021")
OUT = ROOT / "results"
PYTHON = ROOT / "venv/bin/python"
PROCESSES = []

MODELS = {
    "big": ("Qwen/Qwen2.5-1.5B-Instruct", 8101, 8201, 128 * 1024**2),
    "small": ("Qwen/Qwen2.5-0.5B-Instruct", 8102, 8202, 256 * 1024**2),
}


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2))


def start(name, args, cwd=ROOT):
    log = (OUT / f"{name}.log").open("w")
    env = {
        **os.environ,
        "VLLM_LOGGING_LEVEL": "INFO",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    proc = subprocess.Popen(
        list(map(str, args)),
        stdout=log,
        stderr=subprocess.STDOUT,
        cwd=cwd,
        env=env,
        start_new_session=True,
    )
    PROCESSES.append((name, proc, log))
    save("processes.json", [{"name": n, "pid": p.pid} for n, p, _ in PROCESSES])
    print("started", name, "pid", proc.pid, flush=True)
    return proc


def wait_ready(url, proc, timeout=600):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Process {proc.pid} exited {proc.returncode}: {url}")
        try:
            response = requests.get(url, timeout=3)
            if response.ok:
                print("ready", url, flush=True)
                return response
        except requests.RequestException:
            pass
        time.sleep(2)
    raise TimeoutError(url)


class Workers(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/workers":
            self.send_error(404)
            return
        try:
            workers = []
            for alias, (_, _, port, _) in MODELS.items():
                response = requests.get(f"http://127.0.0.1:{port}/workers", timeout=0.2)
                response.raise_for_status()
                for worker in response.json()["workers"]:
                    # Single-router mode in 0.1.17 leaves model_id="unknown".
                    # Assign the explicit single-model deployment identity;
                    # keep every observed load/health/capacity value unchanged.
                    source_id = worker["model_id"]
                    if source_id not in (alias, "unknown"):
                        raise ValueError("Unexpected model identity on declared owner")
                    workers.append(
                        {**worker, "source_model_id": source_id, "model_id": alias}
                    )
            payload = json.dumps({"workers": workers}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except Exception:
            self.send_error(502, "A serving router observation is unavailable")

    def log_message(self, *args):
        pass


def sr_config(enabled, port):
    factor = {
        "quality": {
            "index": "experiment/preference@1.0.0",
            "on_missing": "exclude",
            "min_coverage": 1.0,
        },
        "weights": {"quality": 1.0, "latency": 0.0, "cost": 0.0, "load": 0.0},
    }
    if enabled:
        factor["runtime_metrics"] = {
            "type": "vllm_router",
            "endpoint": "http://127.0.0.1:8300",
            "timeout_millis": 500,
            "refresh_millis": 1000,
            "on_error": "fail",
            "scheduling_endpoints": {
                alias: f"http://127.0.0.1:{values[2]}"
                for alias, values in MODELS.items()
            },
        }
    return {
        "version": "v0.5",
        "listeners": [
            {"name": "smoke", "address": "127.0.0.1", "port": port, "timeout": "120s"}
        ],
        "providers": {
            "defaults": {"model": "big"},
            "models": [
                {
                    "name": alias,
                    "provider_model_id": alias,
                    "context_window_size": 2048,
                    "backend_refs": [
                        {
                            "name": alias,
                            "provider": "vllm",
                            "weight": 100,
                            "endpoint": f"127.0.0.1:{values[2]}/v1",
                            "protocol": "http",
                        }
                    ],
                }
                for alias, values in MODELS.items()
            ],
        },
        "evaluation": {
            "indices": [
                {
                    "id": "experiment/preference@1.0.0",
                    "display_name": "Synthetic policy preference, not accuracy",
                    "aggregation": "weighted_mean",
                    "scale": [0, 1],
                    "missing": {"policy": "require_all"},
                    "domains": {"operator": 1.0},
                    "components": [
                        {
                            "benchmark": "vllm-sr/operator-rating@1.0.0",
                            "benchmark_profile": "operator",
                            "metric": "score",
                            "weight": 1.0,
                            "normalization": {"type": "identity"},
                        }
                    ],
                }
            ],
            "records": [
                {
                    "model": alias,
                    "benchmark": "vllm-sr/operator-rating@1.0.0",
                    "metrics": {"score": score},
                }
                for alias, score in [("big", 0.9), ("small", 0.5)]
            ],
        },
        "recipes": [
            {
                "name": "default",
                "decisions": [
                    {
                        "name": "capacity-smoke",
                        "priority": 100,
                        "rules": {"operator": "AND", "conditions": []},
                        "modelRefs": [
                            {"model": alias, "use_reasoning": False} for alias in MODELS
                        ],
                        "algorithm": {"type": "multi_factor", "multi_factor": factor},
                    }
                ],
            }
        ],
        "entrypoints": [{"model_names": ["vllm-sr/auto"], "recipe": "default"}],
        "global": {"router": {"headers": {"debug": "any"}}},
    }


def infer(port, model, *, long=False, output=32, prompt_override=None):
    prompt = "Briefly summarize these observations. "
    if long:
        prompt += " ".join(
            f"Observation {i}: the service completed a routing request."
            for i in range(90)
        )
    else:
        prompt = "Reply in one short sentence: what does a router do?"
    if prompt_override is not None:
        prompt = prompt_override
    sid = str(uuid.uuid4())
    started = time.monotonic()
    row = {
        "started_unix": time.time(),
        "port": port,
        "requested_model": model,
        "max_tokens": output,
        "sid": sid,
    }
    try:
        with requests.post(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": output,
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            headers={"x-session-id": sid, "x-vsr-debug": "true"},
            stream=True,
            timeout=(5, 120),
        ) as response:
            row["status"] = response.status_code
            row["headers"] = {
                k: v
                for k, v in response.headers.items()
                if k.lower().startswith("x-vsr")
            }
            if not response.ok:
                row["error"] = response.text[:1500]
                return row
            content = []
            for line in response.iter_lines(chunk_size=1):
                if not line.startswith(b"data: "):
                    continue
                payload = line[6:]
                if payload == b"[DONE]":
                    row["done"] = True
                    break
                data = json.loads(payload)
                if data.get("usage"):
                    row["usage"] = data["usage"]
                row["response_model"] = data.get("model", row.get("response_model"))
                for choice in data.get("choices", []):
                    text = choice.get("delta", {}).get("content")
                    if text:
                        row.setdefault("ttft_seconds", time.monotonic() - started)
                        content.append(text)
            row["content"] = "".join(content)[:400]
            row["ok"] = bool(row.get("done") and row.get("ttft_seconds") is not None)
    except Exception as error:
        row["error"] = repr(error)
    finally:
        row["e2e_seconds"] = time.monotonic() - started
    return row


def observations(label):
    result = {"time_unix": time.time(), "label": label}
    for alias, (_, engine, router, _) in MODELS.items():
        for path in ["workers", "scheduling/diagnostics"]:
            response = requests.get(f"http://127.0.0.1:{router}/{path}", timeout=5)
            response.raise_for_status()
            result[f"{alias}/{path}"] = response.json()
        (OUT / f"{label}-{alias}-engine-metrics.txt").write_text(
            requests.get(f"http://127.0.0.1:{engine}/metrics", timeout=5).text
        )
    save(label + "-observations.json", result)
    return result


def engines():
    for alias, (model, engine, _, kv_bytes) in MODELS.items():
        proc = start(
            "vllm-" + alias,
            [
                PYTHON,
                "-m",
                "vllm.entrypoints.openai.api_server",
                "--model",
                model,
                "--served-model-name",
                alias,
                "--host",
                "127.0.0.1",
                "--port",
                engine,
                "--dtype",
                "half",
                "--max-model-len",
                "2048",
                "--max-num-seqs",
                "8",
                "--gpu-memory-utilization",
                "0.4",
                "--kv-cache-memory-bytes",
                kv_bytes,
                "--enforce-eager",
                "--no-enable-prefix-caching",
            ],
        )
        wait_ready(f"http://127.0.0.1:{engine}/health", proc)


def gateways():
    capacities = {}
    for alias, (_, engine, router, _) in MODELS.items():
        log = (OUT / f"vllm-{alias}.log").read_text(errors="replace")
        match = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", log)
        if not match:
            raise RuntimeError(f"Cannot establish actual KV token capacity for {alias}")
        capacities[alias] = int(match.group(1).replace(",", ""))
        scheduling = {
            "program_scheduling_enable_key": "auto",
            "binding_only": True,
            "token_capacity_per_dp_rank": capacities[alias],
            "metrics_interval_seconds": 0.25,
        }
        save(f"{alias}-scheduling.json", scheduling)
        proc = start(
            "router-" + alias,
            [
                ROOT / "venv/bin/vllm-router",
                "--host",
                "127.0.0.1",
                "--port",
                router,
                "--prometheus-port",
                router + 20000,
                "--worker-urls",
                f"http://127.0.0.1:{engine}",
                "--policy",
                "round_robin",
                "--enable-program-scheduling",
                "--program-scheduling-config-json",
                json.dumps(scheduling),
            ],
        )
        wait_ready(f"http://127.0.0.1:{router}/health", proc, 120)
        row = infer(router, alias)
        save(f"{alias}-router-request.json", row)
        if not row.get("ok"):
            raise RuntimeError(f"{alias} router inference failed: {row}")
    save("kv-capacities.json", capacities)
    time.sleep(2)
    observations("warmup")


def routers():
    aggregator = ThreadingHTTPServer(("127.0.0.1", 8300), Workers)
    threading.Thread(target=aggregator.serve_forever, daemon=True).start()
    for name, enabled, port, metrics in [
        ("off", False, 8888, 9190),
        ("on", True, 8889, 9191),
    ]:
        config_dir = OUT / name
        config_dir.mkdir(exist_ok=True)
        config = config_dir / "config.yaml"
        config.write_text(yaml.safe_dump(sr_config(enabled, port), sort_keys=False))
        args = [
            ROOT / "source/bin/router",
            "-gateway=standalone",
            f"-config={config}",
            "-enable-api=false",
            f"-metrics-port={metrics}",
        ]
        proc = start("sr-" + name, args, cwd=ROOT / "source")
        wait_ready(f"http://127.0.0.1:{port}/v1/models", proc, 120)


def shutdown():

    for _name, proc, _log in reversed(PROCESSES):
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
    for _name, proc, log in reversed(PROCESSES):
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
        log.close()
