"""Read only downloaded measurements. Uses nearest-rank quantiles."""

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median


def selection_counters(path):
    values = defaultdict(float)
    for line in path.read_text().splitlines():
        match = re.match(
            r"llm_model_selection_duration_seconds_(sum|count)\{([^}]*)\}\s+(\S+)", line
        )
        if match and 'method="multi_factor"' in match[2]:
            values[match[1]] += float(match[3])
    return values


def read(p):
    return [json.loads(line) for line in p.read_text().splitlines() if line]


def percentile(x, q=0.95):
    return sorted(x)[math.ceil(q * len(x)) - 1]


def analyze(d):
    plan = json.loads((d / "plan.json").read_text())
    windows = read(d / "windows.jsonl")
    assert len(windows) == 4 + 2 * plan["pressure_pairs"] and (d / "completed").exists()
    requests = read(d / "requests.jsonl")
    samples = read(d / "capacity.jsonl")
    replay = replays(d)
    background = read(d / "pressure.jsonl")
    assert all(r.get("ok") for r in background) and background
    assert (
        len({r["sid"] for r in requests})
        == len(requests)
        == sum(w["seconds"] * plan["rps"] for w in windows)
    )
    assert len(samples) == sum(w["seconds"] for w in windows)
    for w in windows:
        phase = w["phase"]
        rows = [r for r in requests if r["phase"] == phase]
        assert sorted(r["idx"] for r in rows) == list(range(w["seconds"] * plan["rps"]))
        a, b = [
            selection_counters(d / (phase + "-" + suffix))
            for suffix in ("before", "after")
        ]
        w["count"] = b["count"] - a["count"]
        w["sum"] = b["sum"] - a["sum"]
        assert w["count"] == len(rows)
    for r in requests:
        if not r.get("ok"):
            raise ValueError("Incomplete run: inspect requests.jsonl for errors")
        assert r["usage"]["completion_tokens"] == 1
        assert r["expected"] == plan["task"][r["idx"]][1] == r["content"].strip()
        x = replay[r["sid"]]
        assert (
            x["selected_model"]
            == r["response_model"]
            == r["headers"]["X-Vsr-Selected-Model"]
        )
        assert x["id"] == r["headers"]["X-Vsr-Replay-Id"]
        reason = x["route_diagnostics"]["selection_reasoning"]
        m = re.search(r"excluded=\[big=(\w+)", reason)
        r["exclude"] = m[1] if m else "none"
        r["route_ms"] = float(
            re.search(r"routing_latency_ms=([.\d]+)", r["headers"]["X-Vsr-Trace"])[1]
        )
        if r["arm"]:
            r["age"] = int(re.search("snapshot_age_ms=([0-9]+)", reason)[1])

    def stats(group):
        rows = [r for r in requests if r["phase"] in group]
        ws = [w for w in windows if w["phase"] in group]
        valid = [r for r in rows if r.get("ok")]
        cap = [s["big"]["rank"] for s in samples if s["phase"] in group and "big" in s]
        fresh = [s for s in cap if s.get("observation_fresh")]
        dur = sum(w["seconds"] for w in ws)

        def mid(key):
            vals = [s[key] for s in fresh if key in s]
            return median(vals) if vals else None

        def values(k):
            return [r[k] for r in valid]

        return {
            "n": len(rows),
            "ok": len(valid),
            "dur": dur,
            "models": Counter(values("response_model")),
            "ttft": percentile(values("ttft_seconds")),
            "e2e": percentile(values("e2e_seconds")),
            "goodput": {
                str(t): sum(r["ttft_seconds"] <= t for r in valid) / dur
                for t in (0.5, 1, 2)
            },
            "ms": 1000 * sum(w["sum"] for w in ws) / sum(w["count"] for w in ws),
            "route95": percentile(values("route_ms")),
            "lag_max": max(values("lag")),
            "exclude": Counter(values("exclude")),
            "fresh": len(fresh),
            "kv": mid("vllm_kv_cache_usage"),
            "headroom": mid("router_estimated_headroom_tokens"),
            "queue": mid("vllm_waiting_requests"),
            "running": mid("vllm_running_requests"),
            "outputs": Counter(r["usage"]["completion_tokens"] for r in valid),
            "arrivals_with_drain_rps": len(valid)
            / sum(
                max(
                    w["seconds"],
                    *(
                        r["started_unix"] + r["e2e_seconds"] - w["epoch"]
                        for r in rows
                        if r["phase"] == w["phase"]
                    ),
                )
                for w in ws
            ),
        }

    groups = {w["phase"]: stats([w["phase"]]) for w in windows}
    for arm in ("off", "on"):
        groups["pressure-" + arm] = stats(
            [
                w["phase"]
                for w in windows
                if w["phase"].startswith("pressure") and w["phase"].endswith(arm)
            ]
        )
    return groups


def replays(d):
    return {
        r["session_id"]: r
        for path in d.glob("*/.vllm-sr/router-replay.jsonl")
        for r in read(path)
    }


def check_cache(d):
    run = d.name
    assert (d / "completed").exists()
    events = read(d / "events.jsonl")
    replay = replays(d)
    rows = defaultdict(list)
    for e in events:
        r = e["record"]
        assert (
            r["ok"]
            and r["usage"]["prompt_tokens_details"]["cached_tokens"] == e["cached"]
        )
        if "mode" not in e:
            continue
        x = replay[r["sid"]]
        assert r["headers"]["X-Vsr-Replay-Id"] == x["id"]
        assert (
            r["headers"]["X-Vsr-Selected-Model"]
            == x["selected_model"]
            == r["response_model"]
        )
        if e["kind"] == "probe":
            continue
        why = x["route_diagnostics"]["selection_reasoning"]
        assert "admit=feasible:2" in why
        assert r["content"] == "3" and r["usage"]["completion_tokens"] == 1
        if e["mode"] != "stock":
            (hint,) = e["hints"]
            assert (
                hint["match"]
                and hint["hint"] == x["selected_model"]
                and "lab_tie=" + hint["hint"] in why
            )
        scenario = e["kind"]
        if run == "t1":
            scenario = "interference" if e["i"] % 4 in [1, 2] else "quiet"
        rows[scenario + "-" + e["mode"]].append(e)
    assert sum(map(len, rows.values())) == {"c1": 75, "t1": 32}[run]
    result = {}
    for name, g in rows.items():
        times = [r["record"]["ttft_seconds"] * 1000 for r in g]
        extra = [r["hints"][0]["lookup_ms"] for r in g if r["hints"]]
        result[name] = {
            "count": len(g),
            "mean_ms": mean(times),
            "median_ms": median(times),
            "p95_ms": percentile(times),
            "lookup_mean_ms": mean(extra) if extra else None,
            "cached_tokens": Counter(r["cached"] for r in g),
            "models": Counter(r["record"]["response_model"] for r in g),
        }
    return result


if __name__ == "__main__":
    if not sys.argv[1:]:
        raise SystemExit("Pass result directories, e.g. /content/sr8021/v2")
    summaries = {}
    for arg in sys.argv[1:]:
        d = Path(arg)
        data = check_cache(d) if d.name in ("c1", "t1") else analyze(d)
        summaries[d.name] = data
    print(json.dumps(summaries, indent=2))
