"""Build an experimental binary via go -overlay. No writes to the source checkout."""

import json
import os
import subprocess
from pathlib import Path

root = Path("/content/sr8021")
source = root / "source/src/semantic-router"
go = source / "pkg/selection/multi_factor.go"
target = root / "lab_selector.go"
original = go.read_text()
anchor = "\tchosen := kept[bestIdx]"
assert original.count(anchor) == 1
fragment = Path("tie.go.txt").read_text()
target.write_text(
    original.replace(
        "import (",
        'import (\n\t"net/http"\n\t"bytes"\n\t"time"\n\t"encoding/json"\n\t"io"',
        1,
    )
    .replace(anchor, fragment + "\n" + anchor)
    .replace(
        "return &SelectionResult{\n\t\tEligibleModels:    s.eligibleModels",
        "reasoning += cacheNote\n\treturn &SelectionResult{\n\t\tEligibleModels:    s.eligibleModels",
        1,
    )
)
assert "reasoning += cacheNote" in target.read_text()
overlay = root / "overlay.json"
overlay.write_text(json.dumps({"Replace": {str(go): str(target)}}))
env = {
    **os.environ,
    "GOMAXPROCS": "4",
    "PATH": str(root / "go/bin") + ":" + os.environ["PATH"],
}
subprocess.run(["gofmt", "-w", str(target)], check=True, env=env)
subprocess.run(
    [
        "go",
        "build",
        "-overlay",
        str(overlay),
        "-o",
        str(root / "cache-router"),
        "./cmd",
    ],
    env=env,
    cwd=source,
    check=True,
)
print("cache router built")
