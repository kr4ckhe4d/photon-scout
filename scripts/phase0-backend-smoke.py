"""Phase 0.3: check that each photon-core build (CPU, Vulkan, HIP) runs a converted bundle end to end.

Uses the rebuild's own synthetic Llama model (tests/smoke.py: width 32, byte vocabulary), so no real model is loaded.
Converts it once with automatic native calibration, then runs `shino-engine chat --prompt` through each worker with
a prompt long enough for several HierGen chunks. GPU workers see only the R9700.

    ~/photon-work/photon-venv/bin/python scripts/phase0-backend-smoke.py [--rebuild ~/photon-work/rebuild]
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument("--rebuild", type=Path, default=Path.home() / "photon-work/rebuild")
args = parser.parse_args()
root = args.rebuild.resolve()
sys.path.insert(0, str(root / "tests"))
sys.path.insert(0, str(root))
from smoke import model  # noqa: E402
from bundle import inspect  # noqa: E402

ARMS = [
    ("cpu", root / ".build/photon-core", "cpu", {}),
    ("vulkan", root / ".build/photon-core-vulkan", "gpu", {"GGML_VK_VISIBLE_DEVICES": "1"}),
    ("hip", root / ".build/photon-core-hip", "gpu", {"HIP_VISIBLE_DEVICES": "1"}),
]
engine = [sys.executable, str(root / "shino-engine")]
results = {}
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    source = tmp / "src" / "base.gguf"
    source.parent.mkdir()
    model(source, "llama", context=2048)
    out = tmp / "out"
    conv = subprocess.run([*engine, str(source), "--worker", str(ARMS[0][1]), "--output-dir", str(out)],
                          text=True, capture_output=True, timeout=300)
    if conv.returncode:
        sys.exit("convert failed:\n" + conv.stderr[-2000:])
    bundle = Path(conv.stdout.strip())
    with bundle.open("rb") as stream:
        manifest = inspect(stream)[0]["runtime"]
    print("converted:", bundle.name, json.dumps(manifest["compatibility"]), flush=True)
    prompt = "Read this inventory note and state which package arrived. " * 24
    for name, worker, device, env in ARMS:
        call = subprocess.run([*engine, "chat", str(bundle), "--worker", str(worker), "--device", device,
                               "--bundle-cache", str(tmp / "cache"), "--prompt", prompt, "--max-tokens", "8"],
                              text=True, capture_output=True, timeout=300, env={**os.environ, **env})
        offload = [line.strip() for line in call.stderr.splitlines()
                   if "offloaded" in line or "using device" in line or "ROCm0" in line or "Vulkan0" in line]
        ok = call.returncode == 0 and "Shino Engine>" in call.stdout
        results[name] = {"ok": ok, "returncode": call.returncode, "device_lines": offload[:4],
                         "stderr_tail": call.stderr.strip().splitlines()[-3:] if not ok else []}
        print(name, json.dumps(results[name]), flush=True)
sys.exit(0 if all(r["ok"] for r in results.values()) else 1)
