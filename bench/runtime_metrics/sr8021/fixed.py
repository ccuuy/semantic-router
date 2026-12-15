"""Fixed-rate load, paired arms in alternating order. Run from /content."""

import concurrent.futures as fut
import json
import subprocess
import sys
import threading
import time

import requests
import sg
import smoke as lab

RPS, LIMIT = 2, 1.0
OUT = lab.ROOT / sys.argv[1]
OUT.mkdir()
lab.OUT = OUT
PROMPT = (
    "Read the log. "
    + " ".join(
        f"Observation {i}: the service completed a routing request." for i in range(90)
    )
    + "\nNow count from 1 to 100, separated by commas. Only output the numbers."
)
locked = threading.Lock()


def record(file, data):
    with locked, (OUT / (file + ".jsonl")).open("a") as f:
        print(json.dumps(data), file=f)


def task(ix):
    digit = (ix * 7 + 3) % 10
    return PROMPT.split("Now count")[
        0
    ] + f"Output exactly the single digit {digit} and nothing else.", str(digit)


def background(stop, ix):
    for step in range(150):
        if stop.is_set():
            return
        row = lab.infer(8201, "big", output=64, prompt_override=PROMPT)
        record("pressure", dict(row, client=ix, step=step))
        if not row.get("ok"):
            raise ValueError(row)


def sample(stop, origin, phase, duration):
    for i in range(duration):
        if stop.wait(max(0, origin + i - time.monotonic())):
            break
        row = {"at": time.time(), "phase": phase, "tick": i}
        try:
            for name, (_, _, port, _) in lab.MODELS.items():
                base = f"http://127.0.0.1:{port}"
                if sys.argv[1].startswith("sg"):

                    row[name] = sg.snapshot(name)
                else:
                    workers = requests.get(base + "/workers", timeout=1).json()
                    ranks = requests.get(
                        base + "/scheduling/diagnostics", timeout=1
                    ).json()["ranks"]
                    assert len(ranks) == 1
                    rank = {
                        k: v
                        for k, v in ranks[0].items()
                        if k not in ("programs", "rolling")
                    }
                    row[name] = {"workers": workers["workers"], "rank": rank}
        except Exception as e:
            row["error"] = repr(e)
        record("capacity", row)


def counters(arm, name):
    data = requests.get(f"http://127.0.0.1:{9190+arm}/metrics", timeout=4)
    data.raise_for_status()
    (OUT / name).write_text(
        "\n".join(
            line
            for line in data.text.splitlines()
            if line.startswith(
                (
                    "llm_model_selection_duration_seconds_",
                    "llm_model_routing_latency_seconds_",
                )
            )
        )
    )


def request(phase, arm, target, ix):
    lag = time.monotonic() - target
    prompt, expected = task(ix)
    row = lab.infer(8888 + arm, "vllm-sr/auto", output=1, prompt_override=prompt)
    row["expected"] = expected
    row["correct"] = row.get("content", "").strip() == expected
    record("requests", dict(row, phase=phase, arm=arm, lag=lag, idx=ix))
    return row


def window(pool, stage, arm, duration):
    phase = stage + ("-on" if arm else "-off")
    counters(arm, phase + "-before")
    t = time.monotonic() + 0.1
    record(
        "windows",
        {"phase": phase, "seconds": duration, "epoch": time.time() + 0.1, "arm": arm},
    )
    jobs = []
    sampling = pool.submit(sample, threading.Event(), t, phase, duration)
    for i in range(duration * RPS):
        target = t + i / RPS
        time.sleep(max(0, target - time.monotonic()))
        jobs.append(pool.submit(request, phase, arm, target, i))
    time.sleep(max(0, t + duration - time.monotonic()))
    sampling.result()
    rows = [j.result() for j in jobs]
    counters(arm, phase + "-after")
    print(
        phase,
        len(rows),
        sum(bool(r.get("ok")) for r in rows),
        sum(r.get("response_model") == "small" for r in rows),
        sum(r.get("ttft_seconds", 999) <= LIMIT for r in rows),
        flush=True,
    )


def run():
    sgmode = sys.argv[1].startswith("sg")
    pairs = 2 if sgmode else 4
    plan = {
        "rps": RPS,
        "pressure_pairs": pairs,
        "deadline_s": LIMIT,
        "sensitivity_s": [0.5, 2],
        "pressure_clients": 8,
        "pressure_max_tokens": 64,
        "foreground_max_tokens": 1,
        "task": [task(i) for i in range(32)],
        "prompt": PROMPT,
        "intervals_s": {"quiet": 16, "pressure": 16, "recovery": 8},
        "order": "quiet 01, pressure 01 10 alternating, recovery 10",
    }
    lab.save("plan.json", plan)
    (OUT / "hardware.txt").write_bytes(subprocess.check_output(["nvidia-smi"]))
    if sgmode:
        sg.start()
    else:
        lab.engines()
        lab.gateways()
        lab.routers()
    for arm in (0, 1):
        warm = lab.infer(
            8888 + arm, "vllm-sr/auto", output=1, prompt_override=task(0)[0]
        )
        record("warmup", warm)
        if not warm.get("ok"):
            raise ValueError(warm)
    with fut.ThreadPoolExecutor(60) as pool:
        for arm in (0, 1):
            window(pool, "quiet", arm, 16)
        stop = threading.Event()
        threads = [pool.submit(background, stop, i) for i in range(8)]
        try:
            time.sleep(5)
            for pair in range(pairs):
                for arm in (pair % 2, 1 - pair % 2):
                    window(pool, "pressure" + str(pair), arm, 16)
        finally:
            stop.set()
        for j in threads:
            j.result()
        time.sleep(4)
        for arm in (1, 0):
            window(pool, "recovery", arm, 8)
    time.sleep(3)
    (OUT / "completed").touch()


try:
    run()
finally:
    lab.shutdown()
