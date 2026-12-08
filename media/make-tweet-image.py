#!/usr/bin/env python3
"""Tweet image for the PHOTON scout results (1600x900 SVG in HTML; render with headless Chrome).
Numbers from FINDINGS.md (Phase 2 entry and the copy-back ablation)."""
from pathlib import Path

BLUE, ORANGE = "#257de0", "#f47230"          # dataviz reference palette slots 1-2 (validated, light)
INK, INK2, GRID, SURF = "#1a1a1a", "#5f5f5f", "#e7e7e7", "#ffffff"
W, H = 1600, 900
o = []
T = lambda x, y, s, size=22, fill=INK, anchor="start", weight=400: o.append(
    f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>')

# title
T(60, 78, "PHOTON Rebuilt on one Radeon AI PRO R9700", 44, weight=700)
T(60, 122, "Its own Inkling2-mini sample. First token 150× faster at 128K (1.2 s vs 187 s), but the right answers are copied prompt text.", 23, INK2)

# ---- left: doc Q&A bars
lx, ly, lw = 60, 200, 700
T(lx, ly, "Document Q&amp;A, 51K-token doc", 28, weight=700)
T(lx, ly + 34, "questions answered correctly, of 10", 21, INK2)
rows = [("Full context, llama.cpp", 10, ORANGE), ("PHOTON, as shipped", 5, BLUE),
        ("PHOTON, summaries zeroed", 6, BLUE), ("PHOTON, copy-back off", 0, BLUE), ("PHOTON, both off", 0, BLUE)]
bx, bw, rh, y0 = lx + 300, 360, 78, ly + 92
for i in range(0, 11, 5):
    gx = bx + bw * i / 10
    o.append(f'<line x1="{gx}" y1="{y0 - 18}" x2="{gx}" y2="{y0 + rh * len(rows) - 30}" stroke="{GRID}" stroke-width="1"/>')
    T(gx, y0 + rh * len(rows) - 4, str(i), 19, INK2, "middle")
for i, (name, v, c) in enumerate(rows):
    cy = y0 + i * rh
    T(bx - 16, cy + 16, name, 22, INK, "end")
    if v:
        w = bw * v / 10
        # 4px rounded data end, square at the baseline
        o.append(f'<path d="M{bx},{cy - 6} h{w - 4} a4,4 0 0 1 4,4 v28 a4,4 0 0 1 -4,4 h{-(w - 4)} z" fill="{c}"/>')
    T(bx + bw * v / 10 + 12, cy + 18, f"{v}/10", 23, INK, weight=700)
o.append(f'<line x1="{bx}" y1="{y0 - 18}" x2="{bx}" y2="{y0 + rh * len(rows) - 30}" stroke="{INK2}" stroke-width="1"/>')

# ---- right: decode tok/s vs context
rx, ry = 900, 200
T(rx, ry, "Decode speed vs context", 28, weight=700)
T(rx, ry + 34, "tok/s, same weights, R9700", 21, INK2)
px, pw, py, ph = rx + 50, 430, ry + 80, 400       # plot box
ymax = 80
X = ["8K", "32K", "64K", "128K"]
series = [("PHOTON", BLUE, [66.0, 66.1, 66.0, 65.9]), ("llama.cpp", ORANGE, [66.9, 61.3, 55.4, 46.6])]
sx = lambda i: px + pw * i / (len(X) - 1)
sy = lambda v: py + ph - ph * v / ymax
for v in range(0, ymax + 1, 20):
    o.append(f'<line x1="{px}" y1="{sy(v)}" x2="{px + pw}" y2="{sy(v)}" stroke="{GRID}" stroke-width="1"/>')
    T(px - 12, sy(v) + 7, str(v), 19, INK2, "end")
for i, x in enumerate(X):
    T(sx(i), py + ph + 32, x, 20, INK2, "middle")
T(px + pw / 2, py + ph + 64, "context", 19, INK2, "middle")
for name, c, vals in series:
    pts = " ".join(f"{sx(i)},{sy(v)}" for i, v in enumerate(vals))
    o.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="3" stroke-linejoin="round"/>')
    for i, v in enumerate(vals):
        o.append(f'<circle cx="{sx(i)}" cy="{sy(v)}" r="6" fill="{c}" stroke="{SURF}" stroke-width="2"/>')
    T(sx(3) + 16, sy(vals[-1]) + 8, f"{name} {vals[-1]:.0f}", 22, INK, weight=700)
T(sx(0) - 4, sy(66.9) - 16, "both ~66 at 8K", 19, INK2)

# footer
o.append(f'<line x1="60" y1="808" x2="{W - 60}" y2="808" stroke="{GRID}" stroke-width="1"/>')
T(60, 850, "Copy-back off → 0/10: every right answer is exact prompt text copied back. The summary vectors carry nothing a frozen model reads.", 21, INK2)
T(W - 60, 882, "github.com/kr4ckhe4d/photon-scout", 20, INK2, "end")

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
       f'font-family="Inter, \'Noto Sans\', \'DejaVu Sans\', sans-serif"><rect width="{W}" height="{H}" fill="{SURF}"/>'
       + "".join(o) + "</svg>")
out = Path(__file__).with_name("tweet-photon.html")
out.write_text(f'<!doctype html><meta charset="utf-8"><style>html,body{{margin:0;background:{SURF}}}</style>{svg}')
print(out)
