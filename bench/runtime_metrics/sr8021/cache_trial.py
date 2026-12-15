"""Single-user controlled tie break. Fresh prompt per arm. All prefill and lookup costs recorded."""

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import requests
import smoke as s
import yaml
from cache_benefit import Predictor, Scope

s.OUT = s.ROOT / sys.argv[1]
s.OUT.mkdir()
models = ["big", "small"]
P = Predictor(ttl_seconds=300, min_support=5, max_prefixes=32768)
scopes = {m: Scope("lab", m, "single", "qwen25", "round_robin") for m in models}
events = []
MIN_PREFIX = 512
trial = {}
initial = {}


def log(**row):
    with (s.OUT / "events.jsonl").open("a") as f:
        print(json.dumps(row), file=f)


def tokens(m, prompt):
    port = s.MODELS[m][1]
    res = requests.post(
        f"http://127.0.0.1:{port}/tokenize",
        json={
            "model": m,
            "messages": [{"role": "user", "content": prompt}],
            "add_generation_prompt": True,
        },
        timeout=2,
    )
    res.raise_for_status()
    return res.json()["tokens"]


class Tie(BaseHTTPRequestHandler):
    def do_POST(self):
        current, mode = trial["prompt"], trial["arm"]
        t = time.monotonic()
        q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["query"]
        predictions = {
            m: P.predict(scopes[m], tokens(m, q), remember=False) for m in models
        }
        winner = max(models, key=lambda m: predictions[m].matched_prefix_tokens)
        f = predictions[winner]
        hint = ""
        if mode == "history" and f.matched_prefix_tokens > MIN_PREFIX:
            hint = winner
        if (
            mode == "receipt"
            and f.status == "available"
            and f.expected_cached_tokens_lower > MIN_PREFIX
        ):
            hint = winner
        # Counterfactual: same token history, only the turnover arm consults counters.
        counters = {}
        if mode in ("recent", "turnover") and q == current:
            eligible = [
                m
                for m in ("big", "small")
                if predictions[m].matched_prefix_tokens > MIN_PREFIX
            ]
            if mode == "turnover":
                counters = {m: counter(m) - initial[m] for m in eligible}
                eligible = [m for m in eligible if 0 <= counters[m] < capacity[m]]
            hint = eligible[0] if eligible else ""
        events.append(
            {
                "counters": counters,
                "mode": mode,
                "match": q == current,
                "hint": hint,
                "states": {
                    m: [
                        v.status,
                        v.matched_prefix_tokens,
                        v.support,
                        v.expected_cached_tokens_lower,
                    ]
                    for m, v in predictions.items()
                },
                "lookup_ms": (time.monotonic() - t) * 1000,
            }
        )
        payload = json.dumps({"model": hint}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def query(tag):
    return (
        tag
        + " | "
        + " ".join(
            f"Observation {i}: the service completed a routing request."
            for i in range(120)
        )
        + "\nOutput exactly the single digit 3 and nothing else."
    )


def receipt(row):
    if not row.get("ok"):
        raise ValueError(row)
    return row["usage"]["prompt_tokens_details"]["cached_tokens"]


def seed(m, q, tag):
    pred = P.predict(scopes[m], tokens(m, q))
    r = s.infer(s.MODELS[m][2], m, output=1, prompt_override=q)
    n = receipt(r)
    a = P.observe(
        pred.prediction_id,
        prompt_tokens=r["usage"]["prompt_tokens"],
        cached_tokens=n,
        preparation_verified=True,
    )
    assert a["accepted"]
    log(kind=tag, m=m, cached=n, record=r)
    return n


def server():
    for port, handler in [(8300, s.Workers), (8350, Tie)]:
        service = ThreadingHTTPServer(("127.0.0.1", port), handler)
        threading.Thread(target=service.serve_forever, daemon=True).start()
    for port, binfile in [
        (8888, s.ROOT / "source/bin/router"),
        (8889, s.ROOT / "cache-router"),
    ]:
        cfg = s.sr_config(True, port)
        for r in cfg["evaluation"]["records"]:
            r["metrics"]["score"] = 0.9
        cfg["recipes"][0]["decisions"][0]["name"] = "cache-tie"
        path = s.OUT / str(port)
        path.mkdir()
        path = path / "config.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        p = s.start(
            str(port),
            [
                binfile,
                "-gateway=standalone",
                f"-config={path}",
                "-enable-api=false",
                f"-metrics-port={port+302}",
            ],
            cwd=s.ROOT / "source",
        )
        s.wait_ready(f"http://127.0.0.1:{port}/v1/models", p, 80)


def measure(arm, q, stage, i, warm):
    trial.update(prompt=q, arm=arm)
    events.clear()
    r = s.infer(
        8888 if arm == "stock" else 8889, "vllm-sr/auto", output=1, prompt_override=q
    )
    cached = receipt(r)
    log(kind=stage, i=i, warm=warm, mode=arm, hints=events, cached=cached, record=r)
    print(
        stage,
        i,
        arm,
        warm,
        r["response_model"],
        cached,
        r["content"],
        round(r["ttft_seconds"] * 1000, 1),
        str(events)[:240],
    )
    if events:
        assert events[0]["match"]
    return r


def run_history():
    for m in models:
        q = query(sys.argv[1] + "train" + m)
        for _ in range(9):
            seed(m, q, "train")
    P.set_learning(False)
    measure("stock", query("warm-stock"), "probe", 0, None)
    measure("receipt", q, "probe", 1, "small")
    for i in range(24):
        warm = models[i % 2]
        for j in range(3):
            arm = ["stock", "history", "receipt"][(i + j) % 3]
            q = query(f"{sys.argv[1]}:{i:03}:{j}")
            seed(warm, q, "prime")
            measure(arm, q, "paired", i, warm)
    # One synthetic non-SR client turns over more than one full pool between seed and reuse.
    for i in range(3):
        q = query(f"{sys.argv[1]}:target{i}")
        seed("big", q, "before_churn")
        for j in range(16):
            r = s.infer(
                8201,
                "big",
                output=1,
                prompt_override=query(f"{sys.argv[1]}:noise{i}-{j:03}"),
            )
            log(kind="interference", i=i, cached=receipt(r), record=r)
        measure("history", q, "churn", i, "big")


capacity = json.loads((s.ROOT / "cache-stack/kv-capacities.json").read_text())


def counter(m):
    url = f"http://127.0.0.1:{s.MODELS[m][1]}/metrics"
    response = requests.get(url, timeout=0.2)
    response.raise_for_status()
    (line,) = [
        ln
        for ln in response.text.splitlines()
        if ln.startswith("vllm:prompt_tokens_by_source_total{")
        and 'source="local_compute"' in ln
    ]
    return int(float(line.split()[-1]))


def run_turnover():
    for i in range(16):
        # Cases rotate within each block. Both candidates have seen the target.
        level = [0, 16, 16, 0][i % 4]
        for j in range(2):
            arm = ["recent", "turnover"][(i + j) % 2]
            q = query(f"{sys.argv[1]}:target-{i:02}-{j}")
            initial.clear()
            for m in ["small", "big"]:
                seed(m, q, "prime")
                initial[m] = counter(m)
            for k in range(level):
                noise = query(f"{sys.argv[1]}:unseen-{i:02}-{j}-{k:02}")
                r = s.infer(8201, "big", output=1, prompt_override=noise)
                log(kind="interference", i=i, cached=receipt(r), record=r)
            measure(arm, q, "turnover-test", i, "both")
            if not events:
                raise RuntimeError("tie-breaker not called")


try:
    server()
    {"c1": run_history, "t1": run_turnover}[sys.argv[1]]()
    time.sleep(2)
    (s.OUT / "completed").touch()
finally:
    s.shutdown()
