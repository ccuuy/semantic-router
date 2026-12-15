# Capacity feedback across vLLM Router and SGLang Router

This experiment reproduces [#8021](https://github.com/vllm-project/semantic-router/pull/8021)
and tests whether the same Semantic Router (SR) selection policy can consume SGLang observations.
Both gateways and both inference engines run from unmodified wheels.
The capacity trials use an unmodified SR binary. A separate cache experiment
uses a Go build overlay to break ties after admission.

## Measurements on one Colab L4

Each model had one instance. Eight external clients put pressure on the
Qwen2.5-1.5B-Instruct gateway. The foreground sent two requests per second
to SR, which preferred 1.5B over 0.5B with fixed synthetic scores of 0.9 and 0.5.

| Stack | Feedback | Mean selection (ms) | First token p95 (ms) | End-to-end p95 (ms) | Goodput (req/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| vLLM | off | 0.053 | 5278.9 | 5279.4 | 0 |
| vLLM | on | 4.205 | 79.7 | 80.5 | 2 |
| SGLang | off | 0.054 | 3048.0 | 3049.8 | 0 |
| SGLang | on | 3.635 | 84.5 | 85.6 | 2 |

[Window summaries and cache results](measurements.json) contain aggregate data.
The vLLM run included four pairs of 16-second pressure windows, alternating
order. SGLang used two pairs. Every window drained before the next one.
Goodput counts successful foreground completions with first content within
one second, divided by the scheduled arrival interval. All 352 vLLM and
224 SGLang answers, including quiet and recovery windows, returned the
requested digit. The task isolates response latency. The arrival rate caps
goodput at 2 req/s. Background output lengths differed between engines,
so compare feedback arms within each stack.

The [SGLang bridge](sg.py) checks the configured worker identity against
the gateway's workers endpoint. Engine load snapshots older than one
second at collection are marked stale. With one rank and prefix caching
disabled, the bridge estimates free tokens from capacity minus used tokens.
This omits queued demand. In the SGLang feedback arm SR excluded the
larger model 59 times for headroom and five times for queue pressure.
SR estimated 1302 tokens per request. Actual usage was 1114 input tokens
and one output token. Of 32 independent samples, 26 had free space between
those values. To establish whether a decision would change, replay the
exact selection snapshot including the queue check.

## Run the capacity trials

Use a fresh Linux Colab L4 VM with uv, Git, Make and Python 3.13.
Copy this directory to the VM and run the commands from that directory.
The scripts use a dedicated scratch directory under `/content/sr8021`.
Use a new VM for a repeat run to keep prior results separate.
[Preparation](prepare.py) fetches SR at `808a8c8e7`, builds it with Go
and installs vLLM 0.35.0 and vLLM Router 0.1.17. Both model repositories
are public. The first run downloads the weights.

```bash
set -e
python prepare.py
py=/content/sr8021/venv/bin/python
"$py" fixed.py v2
python analyze.py /content/sr8021/v2
```

The SGLang stack uses Python 3.12 and the system CUDA 13.0 toolkit.
Keep the CUDA tools ahead of the virtual environment for kernel compilation.

```bash
uv venv --seed --python 3.12 /content/sg12
uv pip install --python /content/sg12/bin/python sglang==1.0.0 sglang-router==0.3.2 ninja
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:/content/sg12/bin:$PATH
export LIBRARY_PATH=/usr/local/cuda/lib64 MAX_JOBS=3
"$py" -u sg.py > /content/sg-boot.log 2>&1 &
pid=$!
until test -f /content/sr8021/sg-engines/ready; do
    kill -0 "$pid"
    sleep 2
done
"$py" fixed.py sg2
touch /content/sr8021/sg-engines/end
wait "$pid"
python analyze.py /content/sr8021/sg2
```

## Cache experiment

[The overlay](overlay.py) builds an additional binary from the pinned SR
checkout. Only the synthetic cache-tie decision uses the loopback hint
service, with a 100 ms timeout. Use a single isolated client. The service
receives synthetic request text and queries each engine tokenizer.
The complete experiment includes a warmup, a one-sided prefill comparison
and a two-sided turnover test. The two-sided test inserts either zero or
16 unrelated requests into the larger model's pool. A local input-token
counter tracks how much new work the engine processed since prefill.
The turnover policy stops favoring a previously warm model after one pool
capacity of new work. This is a heuristic for eviction risk.

| Condition | History hits | Turnover hits | Mean first token, history → turnover |
| --- | ---: | ---: | ---: |
| No interference | 8/8 | 8/8 | 71.2 → 90.7 ms |
| External interference | 0/8 | 8/8 | 135.9 → 93.2 ms |

These measurements include lookup and model-switch effects. The estimate
is sensitive to placement and counter resets. Multiple instances per model
and intermediate turnover levels remain untested.

```bash
"$py" overlay.py
"$py" -u cache_stack.py > /content/cache-stack.log 2>&1 &
pid=$!
until test -f /content/sr8021/cache-stack/ready; do
    kill -0 "$pid"
    sleep 2
done
"$py" cache_trial.py c1
"$py" cache_trial.py t1
touch /content/sr8021/cache-stack/end
wait "$pid"
python analyze.py /content/sr8021/{v2,sg2,c1,t1} > /content/summary.json
```

Keep raw logs, hidden replay directories and request traces private.
The [analyzer](analyze.py) checks replay IDs, model choices, token counts
and exact answers before summarizing these controlled runs. Run Python
with assertions enabled. Use `python -m unittest -v test_lab` for CPU-only
checks with Python 3.10+, requests and PyYAML.
