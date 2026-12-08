#!/usr/bin/env python3
"""Drive the PHOTON Rebuilt worker over JSON Lines: PHOTON (HierGen) mode against full-context mode, same weights.

Starts one worker (scripts/photon-probe-worker.cpp, the public worker with full-context requests enabled), feeds it the
bundle config the way `shino-engine chat` does, renders prompts with the rebuild's own chat-template code
(photon.chat_template), and sends one request per line: {"prompt", "budget", "reference", greedy}. Each request
alternates mode so drift in the card's state hits both arms alike.

Timing. The worker has no HTTP server and no streaming of single tokens, so speed comes from the worker's own
steady-clock fields, with client wall time kept as a check:
  prefill tok/s = prompt_tokens / first_seconds   (request start to first sampled token: context allocation + prefill)
  decode tok/s  = (output_tokens - 1) / decode_seconds   (first to last sampled token)
Every prompt starts with a random nonce. Neither mode caches prompts across requests anyway (each request builds new
llama contexts), so the nonce is only a guard.

Subcommands (all write JSON Lines to --out):
  smoke                       short question in both modes
  speed  --depths 8000 ...    long prompt, a fixed 256-token answer budget (<= 512: full-context mode re-allocates
                              and re-prefills every time its output passes 512, 1024, ...)
  needle --depths 8000 ...    needle-test.py's 5 needles at 5/25/50/75/95% depth, one question each
  docqa  --doc FILE           10 questions with exact answers over one ~30K-token document (DOCQA below)

  photon-bench.py --bundle X.photon --worker .build/photon-probe-hip --device gpu --out r.jsonl speed --depths 8000
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time

REBUILD = Path(os.environ.get("PHOTON_REBUILD", Path.home() / "photon-work/rebuild"))
sys.path.insert(0, str(REBUILD))
from bundle import resolve  # noqa: E402
from photon import chat_template  # noqa: E402

BENCH = Path.home() / "code/local-llm-benchmarks/benchmarks/needle-test.py"
_spec = importlib.util.spec_from_file_location("needle_test", BENCH)
needle_test = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(needle_test)
NEEDLES, FILLER = needle_test.NEEDLES, needle_test.FILLER

# Questions over ~/code/local-llm-benchmarks/qwen4-llama-decode.md (the fork's decode log, written 2026-12-06/07, so
# no model has seen it). Every answer is a literal string in the document; all listed keys must appear in the answer
# after normalising (lower case, commas/backticks/asterisks removed, whitespace collapsed). Approximate depth noted.
DOCQA = [
    ("Before step 1, at what bandwidth range in GB/s did the small-K matmuls (K = 256/512) run?", ["131", "196"]),  # 3%
    ("In step 16, how many blocks of how many threads does the mix's down kernel run at 1 token?", ["65", "512"]),  # 8%
    ("For UD-IQ4_XS, what plain decode speed did steps 21 and 22 take it from and to, in tok/s?", ["91.5", "116.5"]),  # 12%
    ("In the baseline profile, how many dispatches were recorded over 256 tokens?", ["615224"]),  # 28%
    ("Which commit runs the 3-token down kernel as 33 blocks of 1024 threads?", ["c7d15a3e0"]),  # 38%
    ("After the rebase onto upstream 527b67126, what build number were the router and qwen4-decode branches?", ["13085"]),  # 67%
    ("In the MTP draft count re-screen, what greedy acceptance percentage was measured with 4 drafts?", ["36.8"]),  # 68%
    ("In the step 17 trace at 64K, how many microseconds did flash_attn_tile take for the 10 attention layers?", ["2231"]),  # 70%
    ("How large is unsloth's Q8_0 of Qwen4 in GiB?", ["55.9"]),  # 84%
    ("With everything off (GGML_CUDA_RDNA4_OFF=all), what exact PPL does the rebased branch give, matching upstream?", ["6.959756"]),  # 99%
]


def normalise(text):
    return re.sub(r"\s+", " ", re.sub(r"[,*`]", "", text.lower()))


class Worker:
    def __init__(self, bundle, worker, device, context, threads, cache, env, log):
        self.config = resolve(bundle, cache)  # verifies both payload SHA-256s against the container
        self.render = chat_template(self.config["source"]["path"])
        self.log = open(log, "ab")
        self.proc = subprocess.Popen([str(worker), str(context), str(threads), device], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=self.log, text=True, env={**os.environ, **env})
        self.proc.stdin.write(json.dumps(self.config, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        t0 = time.time()
        ready = json.loads(self.proc.stdout.readline() or "{}")
        if not ready.get("ready"):
            raise RuntimeError(f"worker did not start: {ready}; see {log}")
        self.load_seconds = time.time() - t0
        self.ready = ready

    def ask(self, user_text, budget, reference):
        prompt = self.render([{"role": "user", "content": user_text}])
        request = {"prompt": prompt, "budget": budget, "reference": reference,
                   "temperature": 0, "top_p": 1, "seed": 42}
        t0 = time.time()
        self.proc.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        wall = time.time() - t0
        if not line:
            raise RuntimeError("worker exited")
        result = json.loads(line)
        result["client_wall_seconds"] = wall
        result["reference"] = reference
        if "tokens" in result:
            n = len(result.pop("tokens"))
            result["output_tokens"] = n
            if result.get("first_seconds"):
                result["prefill_tps"] = result["prompt_tokens"] / result["first_seconds"]
            if n > 1 and result.get("decode_seconds"):
                result["decode_tps"] = (n - 1) / result["decode_seconds"]
        return result

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(30)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def nonce():
    return f"[session {random.randrange(16**8):08x}]\n"


def filler_text(units, start=0):
    return "".join(FILLER.format(i=i) for i in range(start, start + units))


def tokens_per_unit(w):
    """Prompt tokens of FILLER, measured with the model's tokenizer through a 1-token PHOTON request."""
    small = w.ask(filler_text(10), 1, False)["prompt_tokens"]
    big = w.ask(filler_text(110), 1, False)["prompt_tokens"]
    return (big - small) / 100


MODES = ((False, "photon"), (True, "full"))


def label(row, **labels):
    """Merge this script's labels over a worker reply; the worker's own mode name is kept as engine_mode."""
    return {**row, "engine_mode": row.get("mode"), **labels}


def emit(out, row):
    print(json.dumps({k: v for k, v in row.items() if k != "text"} | {"text": row.get("text", "")[:300]}),
          file=out, flush=True)
    keys = ("kind", "mode", "depth", "run", "prompt_tokens", "output_tokens", "prefill_tps", "decode_tps", "ok",
            "client_wall_seconds", "error")
    print(" ".join(f"{k}={round(row[k], 1) if isinstance(row[k], float) else row[k]}" for k in keys if k in row),
          file=sys.stderr, flush=True)


def run_speed(w, args, out):
    per = tokens_per_unit(w)
    task = ("\n\nThat was a code listing. Ignore it. Now write a long, detailed essay (at least 600 words) on the "
            "history of the printing press, in plain prose.")
    for depth in args.depths:
        units = max(1, int((depth - 60) / per))
        for run in range(1, args.runs + 1):
            for reference, mode in MODES:
                row = w.ask(nonce() + filler_text(units) + task, args.budget, reference)
                emit(out, label(row, kind="speed", mode=mode, depth=depth, run=run))


def run_needle(w, args, out):
    per = tokens_per_unit(w)
    for depth in args.depths:
        total = max(len(NEEDLES) + 1, int((depth - 80) / per))
        planted = {int(d * total): n for d, n in zip((0.05, 0.25, 0.50, 0.75, 0.95), NEEDLES)}
        parts = []
        for i in range(total):
            if i in planted:
                subject, fact, _ = planted[i]
                parts.append(f"\n# NOTE: {subject} is {fact}.\n")
            parts.append(FILLER.format(i=i))
        hay = "".join(parts)
        for run in range(1, args.quality_runs + 1):
            for (subject, fact, key), frac in zip(NEEDLES, (0.05, 0.25, 0.50, 0.75, 0.95)):
                q = hay + f"\n\n---\n\nUsing only the notes above, answer in one short sentence: what is {subject}?"
                for reference, mode in MODES:
                    row = w.ask(nonce() + q, args.answer_budget, reference)
                    ok = key.lower() in normalise(row.get("text", ""))
                    emit(out, label(row, kind="needle", mode=mode, depth=depth, run=run, needle_depth=frac,
                                   subject=subject, expected=fact, ok=ok))


def run_docqa(w, args, out):
    doc = args.doc.read_text(encoding="utf-8")
    for run in range(1, args.quality_runs + 1):
        for n, (question, keys) in enumerate(DOCQA, 1):
            text = (doc + "\n\n---\n\nAnswer from the document above, in one short sentence with the exact figure: "
                    + question)
            for reference, mode in MODES:
                row = w.ask(nonce() + text, args.answer_budget, reference)
                answer = normalise(row.get("text", ""))
                ok = all(k in answer for k in keys)
                emit(out, label(row, kind="docqa", mode=mode, run=run, question=n, expected=keys, ok=ok))


def run_smoke(w, args, out):
    for reference, mode in MODES:
        row = w.ask(nonce() + "In two sentences, what is a hash table?", 96, reference)
        emit(out, label(row, kind="smoke", mode=mode))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--worker", type=Path, required=True)
    ap.add_argument("--device", default="gpu", choices=("cpu", "gpu"))
    ap.add_argument("--context", type=int, default=140000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--cache", type=Path, default=Path.home() / "photon-work/inkling/cache")
    ap.add_argument("--modes", nargs="+", default=["photon", "full"], choices=("photon", "full"),
                    help="which modes to run (default both)")
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE for the worker, e.g. HIP_VISIBLE_DEVICES=1")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", type=int, default=2, help="speed runs per depth")
    ap.add_argument("--quality-runs", type=int, default=1,
                    help="needle/docqa runs: greedy decoding repeats the same answer, so 1 by default")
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
    env = dict(item.split("=", 1) for item in args.env)
    global MODES
    MODES = tuple(m for m in MODES if m[1] in args.modes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    w = Worker(args.bundle, args.worker.resolve(), args.device, args.context, args.threads, args.cache, env,
               args.out.with_suffix(".worker.log"))
    with args.out.open("a") as out:
        emit(out, {"kind": "start", "cmd": args.cmd, "worker": str(args.worker), "env": env,
                   "load_seconds": w.load_seconds, "ready": w.ready, "time": time.strftime("%FT%TZ", time.gmtime())})
        try:
            {"smoke": run_smoke, "speed": run_speed, "needle": run_needle, "docqa": run_docqa}[args.cmd](w, args, out)
        finally:
            w.close()


if __name__ == "__main__":
    main()
