#!/usr/bin/env python3
"""Client-timed multi-stream decode throughput against a llama-server started with -np >= max streams (Phase 5.1).

For each stream count N, N streaming chat requests start together (one thread each), using the 4 YASAKANI bench
prompts in turn: greedy, thinking off, ignore_eos, --n tokens each. Aggregate tok/s = all generated tokens /
(last token time - first token time over all streams), so the window is when decoding runs; per-stream tok/s =
(tokens - 1) / (last - first token) for that stream. Token counts and draft stats come from each stream's final
`timings` chunk.

  streams-bench.py --host URL --streams 1 2 4 --runs 2 --out out.jsonl --label ARM
"""
import argparse, json, pathlib, threading, time, urllib.request

PROMPTS = pathlib.Path.home() / "code/local-llm-benchmarks/benchmarks/yasakani/bench-prompts.json"


def one(host, prompt, n, res, i):
    body = {"model": "qwen4", "messages": [{"role": "user", "content": prompt}], "max_tokens": n,
            "temperature": 0.0, "ignore_eos": True, "cache_prompt": False, "stream": True,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(host + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t_first = t_last = None
    timings = {}
    chunks = 0
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            if ev.get("timings"):
                timings = ev["timings"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                if d.get("content") or d.get("reasoning_content"):
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
                    chunks += 1
    res[i] = {"t_first": t_first, "t_last": t_last, "chunks": chunks, "predicted_n": timings.get("predicted_n"),
              "draft_n": timings.get("draft_n"), "draft_n_accepted": timings.get("draft_n_accepted"),
              "server_tps": timings.get("predicted_per_second")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://127.0.0.1:8099")
    ap.add_argument("--streams", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--label", required=True)
    a = ap.parse_args()
    prompts = [p["prompt"] for p in json.load(open(PROMPTS))]
    res = {}
    one(a.host, "Say hi.", 16, res, 0)  # warm-up
    with open(a.out, "a") as fh:
        for n_streams in a.streams:
            for run in range(1, a.runs + 1):
                res = {}
                th = [threading.Thread(target=one, args=(a.host, prompts[i % len(prompts)], a.n, res, i))
                      for i in range(n_streams)]
                for t in th:
                    t.start()
                for t in th:
                    t.join()
                rs = [res[i] for i in range(n_streams)]
                tokens = sum(r["predicted_n"] or 0 for r in rs)
                window = max(r["t_last"] for r in rs) - min(r["t_first"] for r in rs)
                per = [((r["predicted_n"] or 0) - 1) / (r["t_last"] - r["t_first"]) for r in rs]
                dn = sum(r["draft_n"] or 0 for r in rs)
                da = sum(r["draft_n_accepted"] or 0 for r in rs)
                row = {"label": a.label, "streams": n_streams, "run": run, "tokens": tokens,
                       "window_s": round(window, 3), "aggregate_tps": round(tokens / window, 1),
                       "per_stream_tps": [round(x, 1) for x in per], "draft_n": dn, "draft_n_accepted": da,
                       "streams_detail": rs}
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print("%-10s streams %d run %d  aggregate %6.1f tok/s  per-stream %s  drafts %d/%d" % (
                    a.label, n_streams, run, row["aggregate_tps"], row["per_stream_tps"], da, dn), flush=True)


if __name__ == "__main__":
    main()
