#!/usr/bin/env python3
"""Summarise a phase4-run.sh results directory: per arm and run, replay decode tok/s (total tokens / total decode
time), draft acceptance, per-drafter split (from the server's trace statistics), bench-prompt tok/s, and whether the
generated token count (identical across runs of one arm means the arm is deterministic; the output hash in
replay-results.jsonl includes llama-server's random tool-call IDs, so it cannot be compared).

  phase4-summary.py results/2026-12-08-phase4
"""
import collections, json, re, sys
from pathlib import Path

D = Path(sys.argv[1])
rows = [json.loads(l) for l in open(D / "replay-results.jsonl")]
n_req = len([1 for _ in open(D / "replay.jsonl")])
by = collections.defaultdict(list)
for r in rows:
    by[(r["label"], r["run"])].append(r)

STAT = re.compile(r"statistics\s+(\S+): .*#gen drafts =\s*(\d+), #acc drafts =\s*(\d+), "
                  r"#gen tokens =\s*(\d+), #acc tokens =\s*(\d+)")


def drafter_split(log):
    """Per-drafter counts after the last replay request (the n_req-th statistics print of each drafter)."""
    seen = collections.Counter()
    out = {}
    if not log.exists():
        return out
    for line in open(log, errors="replace"):
        m = STAT.search(line)
        if not m:
            continue
        name = m.group(1)
        seen[name] += 1
        if seen[name] == n_req:
            out[name] = tuple(int(x) for x in m.groups()[1:])
    return out


arms = []
for (label, run) in by:
    if label not in arms:
        arms.append(label)
print("| arm | run | replay tok/s | tokens | drafts acc/gen | acc % | tokens/pass | bench tok/s |")
print("|---|---|---:|---:|---:|---:|---:|---:|")
summary = {}
for label in arms:
    for run in sorted({k[1] for k in by if k[0] == label}):
        rs = by[(label, run)]
        n = sum(r["predicted_n"] or 0 for r in rs)
        ms = sum(r["predicted_ms"] or 0 for r in rs)
        dn = sum(r["draft_n"] or 0 for r in rs)
        da = sum(r["draft_n_accepted"] or 0 for r in rs)
        errs = sum(1 for r in rs if r["error"])
        b = D / f"bench-{label}-run{run}.json"
        bench = json.load(open(b))["mean_tokens_per_s"] if b.exists() else None
        tps = n / (ms / 1000) if ms else 0
        # passes = target forward passes during decode: tokens - accepted drafts (each pass yields 1 + accepted)
        passes = n - da
        summary.setdefault(label, []).append((tps, bench))
        print(f"| {label} | {run} | {tps:.1f} | {n} | {da}/{dn} | {100*da/dn if dn else 0:.1f} | "
              f"{n/passes if passes else 0:.2f} | {bench}{' (errors %d)' % errs if errs else ''} |")
        split = drafter_split(D / f"server-{label}-run{run}.log")
        for name, (gd, ad, gt, at) in split.items():
            print(f"|  ↳ {name} | | | | {at}/{gt} | {100*at/gt if gt else 0:.1f} | drafts {ad}/{gd} | |")

print()
base = summary.get("mtp")
for label, v in summary.items():
    rt = sum(x[0] for x in v) / len(v)
    bt = [x[1] for x in v if x[1]]
    bt = sum(bt) / len(bt) if bt else 0
    line = f"{label:14s} replay {rt:6.1f} tok/s  bench {bt:6.1f} tok/s"
    if base:
        brt = sum(x[0] for x in base) / len(base)
        bbt = sum(x[1] for x in base if x[1]) / len(base)
        line += f"   vs mtp: replay {rt/brt:.3f}x  bench {bt/bbt:.3f}x"
    print(line)

# per-session view: which replays gain from n-gram (mean over runs)
print()
ids = [r["id"] for r in by[(arms[0], 1)]]
cols = [a for a in ("mtp", "simple+mtp", "mod+mtp", "ngram-simple", "ngram-mod", "none") if a in summary]
print("| request | ctx | gen | " + " | ".join(cols) + " |")
print("|---|---:|---:|" + "---:|" * len(cols))
for i in ids:
    vals = []
    ctx = gen = None
    for a in cols:
        rs = [r for (l, _), lst in by.items() if l == a for r in lst if r["id"] == i]
        tps = [r["tps"] for r in rs if r["tps"]]
        vals.append(f"{sum(tps)/len(tps):.0f}" if tps else "-")
        if rs and ctx is None:
            ctx = (rs[0]["prompt_n"] or 0) + (rs[0]["cache_n"] or 0)
            gen = rs[0]["predicted_n"]
    print(f"| {i} | {ctx} | {gen} | " + " | ".join(vals) + " |")
