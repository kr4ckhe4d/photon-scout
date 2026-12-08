#!/usr/bin/env python3
"""Phase 5.2: per-step kernel time by category from ktrace logs of llama-batched-bench (ntg 32 vs ntg 288: the
difference is 256 decode steps, so prefill and load cancel out). Prints a per-category table for npl 1 and 4.

  phase5-kernels.py results/2026-12-08-phase5
"""
import re, sys
from pathlib import Path

D = Path(sys.argv[1])
LINE = re.compile(r'\s*([\d.]+) us/step\s+[\d.]+%\s+([\d.]+) calls/step\s+([\d.]+) us/call\s+(.*)$')
TOT = re.compile(r'== ktrace: (\d+) dispatches traced, ([\d.]+) ms total GPU')
CATS = [  # first match wins
    # the Q6_K kernels are the 80 hc-mix projections plus the lm head (1 call); at 4 sequences both run as the same
    # mul_mat_vec_q<Q6_K, 4>, so they are counted together
    ("hyper-connection mix + lm head", r"hc_mix|dsv4_hc|mul_mat_f<__hip_bfloat162|mul_mat_vec_f<__hip_bfloat16|"
                                       r"mul_mat_vec_q<\(ggml_type\)14|unary_op_kernel_strided<&\(op_silu|scale_f32"),
    ("MoE experts", r"_moe<|moe9|moe_weighted|topk_moe|mul_mat_vec_q<\(ggml_type\)(23|12), 1|mul_mat_vec_f<float, float"),
    ("dense matmuls (attn/GDN proj, shared expert)", r"mul_mat_vec_q<|mul_mat_q|shexp"),
    ("activation quantize", r"quantize_"),
    ("linear attention (GDN)", r"gated_delta|ssm_conv|gdn|qk_l2norm|softplus|op_sigmoid|concat|cpy_scalar"),
    ("full attention", r"flash_attn|kpool|top_k_mask|lightning|rope|set_rows|get_rows|attn_gate|argsort"),
    ("other", r"."),
]


def parse(f):
    d, tot = {}, None
    for l in open(f, errors="replace"):
        m = LINE.match(l)
        if m:
            d[m.group(4).strip()] = (float(m.group(1)), float(m.group(2)))
        t = TOT.search(l)
        if t and int(t.group(1)) > 0:
            tot = (int(t.group(1)), float(t.group(2)))
    return d, tot


def per_step(npl):
    (a, ta), (b, tb) = parse(D / f"ktrace-batched-npl{npl}-ntg32.log"), parse(D / f"ktrace-batched-npl{npl}-ntg288.log")
    ks = {k: ((b[k][0] - a.get(k, (0, 0))[0]) / 256, (b[k][1] - a.get(k, (0, 0))[1]) / 256) for k in b}
    return ks, ((tb[0] - ta[0]) / 256, (tb[1] - ta[1]) / 256)


def cat(k):
    for name, rx in CATS:
        if re.search(rx, k):
            return name


res = {n: per_step(n) for n in (1, 4)}
rows = {}
for n in (1, 4):
    for k, (us, calls) in res[n][0].items():
        c = cat(k)
        u0, c0 = rows.setdefault(c, {}).get(n, (0, 0))
        rows[c][n] = (u0 + us, c0 + calls)
print("| category | 1 seq: µs/step | 1 seq: calls | 4 seq: µs/step | 4 seq: calls | time growth |")
print("|---|---:|---:|---:|---:|---:|")
for c, _ in CATS:
    if c not in rows:
        continue
    u1, c1 = rows[c].get(1, (0, 0))
    u4, c4 = rows[c].get(4, (0, 0))
    print(f"| {c} | {max(u1, 0):.0f} | {max(c1, 0):.0f} | {u4:.0f} | {c4:.0f} | {f"{u4/u1:.2f}×" if u1 > 1 else "new"} |")
for n in (1, 4):
    disp, ms = res[n][1]
    listed = sum(v[0] for v in res[n][0].values()) / 1000
    print(f"npl {n}: {disp:.0f} dispatches/step, {ms:.2f} ms GPU/step (top-45 kernels listed cover {listed:.2f} ms)")
