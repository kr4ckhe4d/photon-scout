#!/usr/bin/env python3
"""Send a replay set (replay-build.py) to a llama-server and record decode speed and draft acceptance (Phase 4.3).

Greedy (temperature 0), requests in file order with cache_prompt on, so consecutive steps of one session reuse the
cached prefix the way an agent loop does. max_tokens = the original answer length, capped at --cap. Speed and draft
counts come from the server's `timings` (predicted_n / predicted_ms, draft_n, draft_n_accepted). Each output is hashed
(reasoning + content + tool calls): greedy speculative decoding must not change the text, so the hashes should match
across arms, apart from rare float differences between batch shapes.

  replay-run.py --host URL --replay replay.jsonl --out out.jsonl --label ARM --run N
"""
import argparse, hashlib, json, time, urllib.request
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://127.0.0.1:8099")
    ap.add_argument("--replay", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--cap", type=int, default=2048)
    # pi logs thinking "medium", but its cachypc provider sets no template effort, so those sessions ran with the
    # router preset's chat-template-kwargs default (reasoning_effort "low"); Qwen4's template has no "medium"
    ap.add_argument("--effort", default="low")
    a = ap.parse_args()
    reqs = [json.loads(l) for l in open(a.replay)]
    tot_n = tot_ms = tot_draft = tot_acc = 0
    with open(a.out, "a") as fh:
        for r in reqs:
            budget = max(16, min(a.cap, r["orig_output_tokens"]))
            body = {"model": "qwen4", "messages": r["messages"], "tools": r["tools"], "max_tokens": budget,
                    "temperature": 0.0, "cache_prompt": True,
                    "chat_template_kwargs": {"reasoning_effort": a.effort}}
            req = urllib.request.Request(a.host + "/v1/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            t0 = time.time()
            try:
                resp = json.load(urllib.request.urlopen(req, timeout=3600))
                err = None
            except Exception as e:  # keep going; the row records the failure
                resp, err = {}, repr(e)
            wall = time.time() - t0
            t = resp.get("timings", {})
            msg = (resp.get("choices") or [{}])[0].get("message", {})
            text = json.dumps([msg.get("reasoning_content"), msg.get("content"), msg.get("tool_calls")],
                              ensure_ascii=False, sort_keys=True)
            row = {"label": a.label, "run": a.run, "id": r["id"], "budget": budget,
                   "prompt_n": t.get("prompt_n"), "prompt_ms": t.get("prompt_ms"),
                   "cache_n": t.get("cache_n"), "predicted_n": t.get("predicted_n"),
                   "predicted_ms": t.get("predicted_ms"), "tps": t.get("predicted_per_second"),
                   "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted"),
                   "finish": (resp.get("choices") or [{}])[0].get("finish_reason"),
                   "hash": hashlib.sha256(text.encode()).hexdigest()[:16], "wall": round(wall, 2), "error": err}
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            tot_n += row["predicted_n"] or 0
            tot_ms += row["predicted_ms"] or 0
            tot_draft += row["draft_n"] or 0
            tot_acc += row["draft_n_accepted"] or 0
            print("%-24s ctx %6s gen %5s %6.1f tok/s draft %s/%s %s" % (
                r["id"], row["prompt_n"] if row["cache_n"] is None else (row["prompt_n"] or 0) + row["cache_n"],
                row["predicted_n"], row["tps"] or 0, row["draft_n_accepted"], row["draft_n"], err or ""), flush=True)
    print("TOTAL %s run %d: %d tokens in %.1f s = %.1f tok/s, drafts %d/%d" % (
        a.label, a.run, tot_n, tot_ms / 1000, tot_n / (tot_ms / 1000) if tot_ms else 0, tot_acc, tot_draft), flush=True)


if __name__ == "__main__":
    main()
