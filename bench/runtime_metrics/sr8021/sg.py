"""Single-rank SGLang 1.0 + sglang-router 0.3.2 compatibility bridge for SR #8021."""

import json
import time
from http.server import BaseHTTPRequestHandler

import requests
import smoke as lab

USAGE_TOLERANCE = 0.001
PY = "/content/sg12/bin/python"


def read(port, path):
    r = requests.get(f"http://127.0.0.1:{port}/" + path, timeout=0.35)
    r.raise_for_status()
    return r.json()


def workers(name):
    _, port, gateway, _ = lab.MODELS[name]
    data = read(gateway, "workers")
    rows = data if isinstance(data, list) else data["workers"]
    if len(rows) != 1 or rows[0]["url"].rstrip("/") != f"http://127.0.0.1:{port}":
        raise ValueError("unexpected SGLang worker")
    w = rows[0]
    if w.get("model_id") != name or w.get("worker_type") != "regular":
        raise ValueError("unexpected SGLang model or worker type")
    if type(w["is_healthy"]) is not bool or type(w["load"]) is not int or w["load"] < 0:
        raise ValueError("invalid worker state")
    return [
        {
            "model_id": name,
            "worker_type": "regular",
            "url": w["url"],
            "is_healthy": w["is_healthy"],
            "load": w["load"],
        }
    ]


def translate(raw, port, now):
    (r,) = raw["loads"]
    if r["dp_rank"] != 0:
        raise ValueError("unsupported rank")
    age = now - r["timestamp"]
    fresh = 0 <= age <= 1
    rank = {"target_id": f"http://127.0.0.1:{port}", "observation_fresh": fresh}
    if not fresh:
        return rank
    rank["observation_age_seconds"] = age
    for from_key, to in [
        ("num_running_reqs", "vllm_running_requests"),
        ("num_waiting_reqs", "vllm_waiting_requests"),
    ]:
        value = r.get(from_key)
        if type(value) is int and value >= 0:
            rank[to] = value
    kv = r.get("token_usage")
    if type(kv) in (float, int) and 0 <= kv <= 1:
        rank["vllm_kv_cache_usage"] = kv
    # Only for this dedicated single-rank full-attention pool, radix cache disabled.
    cap, used = r.get("max_total_num_tokens"), r.get("num_used_tokens")
    if (
        type(cap) is int
        and type(used) is int
        and cap > 0
        and 0 <= used <= cap
        and "vllm_kv_cache_usage" in rank
        and abs(kv - used / cap) < USAGE_TOLERANCE
    ):
        rank.update(
            configured_token_capacity=cap, router_estimated_headroom_tokens=cap - used
        )
    return rank


def snapshot(name):
    _, p, gw, _ = lab.MODELS[name]
    raw = read(p, "v1/loads?include=core")
    return {
        "raw": raw,
        "rank": translate(raw, p, time.time()),
        "workers": read(gw, "workers"),
    }


class Bridge(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            if self.path == "/workers":
                msg = {"workers": [w for k in lab.MODELS for w in workers(k)]}
            elif self.path in ["/" + m + "/scheduling/diagnostics" for m in lab.MODELS]:
                name = self.path.split("/")[1]
                port = lab.MODELS[name][1]
                rank = translate(read(port, "v1/loads?include=core"), port, time.time())
                msg = {"enabled": True, "ranks": [rank]}
            else:
                return self.send_error(404)
            body = json.dumps(msg).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except Exception as err:
            print("bridge error", repr(err))
            self.send_error(502)

    def log_message(self, *args):
        pass


def boot():
    for name, (model, p, gw, _) in lab.MODELS.items():
        proc = lab.start(
            "engine-" + name,
            [
                PY,
                "-m",
                "sglang.launch_server",
                "--model-path",
                model,
                "--served-model-name",
                name,
                "--host",
                "127.0.0.1",
                "--port",
                p,
                "--dtype",
                "half",
                "--context-length",
                2048,
                "--mem-fraction-static",
                0.36,
                "--max-running-requests",
                8,
                "--max-total-tokens",
                4672 if name == "big" else 21824,
                "--chunked-prefill-size",
                2048,
                "--disable-prefill-cuda-graph",
                "--disable-decode-cuda-graph",
                "--attention-backend",
                "triton",
                "--sampling-backend",
                "pytorch",
                "--disable-radix-cache",
                "--enable-metrics",
            ],
        )
        lab.wait_ready(f"http://127.0.0.1:{p}/health", proc)
        proc = lab.start(
            "gateway-" + name,
            [
                PY,
                "-m",
                "sglang_router.launch_router",
                "--host",
                "127.0.0.1",
                "--port",
                gw,
                "--prometheus-port",
                gw + 20000,
                "--worker-urls",
                f"http://127.0.0.1:{p}",
                "--policy",
                "round_robin",
            ],
        )
        lab.wait_ready(f"http://127.0.0.1:{gw}/workers", proc, 120)
        time.sleep(4)
        print("gateway", name, read(gw, "workers"))
        print("loads", name, read(p, "v1/loads?include=core"))
        print(lab.infer(gw, name))


def start():
    for name in lab.MODELS:
        lab.save(name + "-raw.json", snapshot(name))
        print(workers(name))
    base = lab.sr_config

    def cfg(enabled, port):
        c = base(enabled, port)
        if enabled:
            factor = c["recipes"][0]["decisions"][0]["algorithm"]["multi_factor"]
            factor["runtime_metrics"]["scheduling_endpoints"] = {
                k: "http://127.0.0.1:8300/" + k for k in lab.MODELS
            }
        return c

    lab.sr_config = cfg
    lab.Workers = Bridge
    lab.routers()


if __name__ == "__main__":
    lab.OUT = lab.ROOT / "sg-engines"
    lab.OUT.mkdir()
    try:
        boot()
        (lab.OUT / "ready").touch()
        for _ in range(1200):
            if (lab.OUT / "end").exists():
                break
            time.sleep(1)
    finally:
        lab.shutdown()
