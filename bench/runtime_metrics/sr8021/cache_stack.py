"""Dedicated APC-on stack. Never co-run it with the two capacity trials."""

import time

import smoke as s

s.OUT = s.ROOT / "cache-stack"
s.OUT.mkdir()
for name, (model, e, g, _) in s.MODELS.items():
    s.MODELS[name] = (model, e, g, 512 * 1024**2)
spawn = s.start


def launch(name, args, cwd=s.ROOT):
    if name.startswith("vllm-"):
        args[args.index("--no-enable-prefix-caching")] = "--enable-prefix-caching"
        args += ["--enable-prompt-tokens-details"]
    return spawn(name, args, cwd)


s.start = launch
try:
    s.engines()
    s.gateways()
    (s.OUT / "ready").touch()
    for _i in range(1200):
        if (s.OUT / "end").exists():
            break
        time.sleep(1)
finally:
    s.shutdown()
