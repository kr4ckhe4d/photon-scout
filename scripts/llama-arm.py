#!/usr/bin/env python3
"""Third arm for Phase 2: the same Inkling weights (the .photon bundle's base.gguf) served by our own llama.cpp.

Reuses photon-bench.py's prompts, chat-template rendering, needles, document questions and grading, and sends the
identical rendered prompt to llama-server's /completion (greedy, cache_prompt off). Speed comes from the server's own
timings: prefill = prompt_n / prompt_ms, decode = predicted_per_second (note: n tokens over the generation time,
where the worker arms use (n-1) / (t_last - t_first)).

  llama-arm.py --host http://127.0.0.1:8099 --gguf <cache>/base.gguf --out r.jsonl speed --depths 8000 32000
"""
import argparse
import importlib.util
import json
from pathlib import Path
import random
import sys
import time
import urllib.request

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("photon_bench", HERE / "photon-bench.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class HttpWorker:
    def __init__(self, host, gguf):
        self.host = host.rstrip("/")
        self.render = bench.chat_template(str(gguf))
        self.load_seconds = 0.0
        self.ready = json.loads(urllib.request.urlopen(self.host + "/props", timeout=30).read()).get(
            "default_generation_settings", {}).get("n_ctx")

    def ask(self, user_text, budget, reference):
        prompt = self.render([{"role": "user", "content": user_text}])
        body = {"prompt": prompt, "n_predict": budget, "temperature": 0, "top_k": 1, "cache_prompt": False,
                "seed": 42}
        t0 = time.time()
        req = urllib.request.Request(self.host + "/completion", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=7200) as r:
            reply = json.loads(r.read())
        wall = time.time() - t0
        t = reply["timings"]
        row = {"mode": "llama-server", "text": reply.get("content", ""), "prompt_tokens": t["prompt_n"],
               "output_tokens": t["predicted_n"], "first_seconds": t["prompt_ms"] / 1000,
               "decode_seconds": t["predicted_ms"] / 1000, "prefill_tps": t["prompt_per_second"],
               "decode_tps": t["predicted_per_second"], "client_wall_seconds": wall, "reference": True,
               "stop_type": reply.get("stop_type")}
        return row

    def close(self):
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="http://127.0.0.1:8099")
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--quality-runs", type=int, default=1)
    ap.add_argument("--budget", type=int, default=256)
    ap.add_argument("--answer-budget", type=int, default=64)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("smoke")
    for name in ("speed", "needle"):
        p = sub.add_parser(name)
        p.add_argument("--depths", type=int, nargs="+", default=[8000, 32000, 64000, 128000])
    p = sub.add_parser("docqa")
    p.add_argument("--doc", type=Path, default=Path.home() / "code/local-llm-benchmarks/qwen4-llama-decode.md")
    args = ap.parse_args()
    random.seed()
    bench.MODES = ((True, "llamacpp"),)
    w = HttpWorker(args.host, args.gguf)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a") as out:
        bench.emit(out, {"kind": "start", "cmd": args.cmd, "host": args.host, "n_ctx": w.ready,
                         "time": time.strftime("%FT%TZ", time.gmtime())})
        {"smoke": bench.run_smoke, "speed": bench.run_speed, "needle": bench.run_needle,
         "docqa": bench.run_docqa}[args.cmd](w, args, out)


if __name__ == "__main__":
    sys.exit(main())
