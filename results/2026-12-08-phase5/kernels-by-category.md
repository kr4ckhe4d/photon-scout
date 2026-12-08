| category | 1 seq: µs/step | 1 seq: calls | 4 seq: µs/step | 4 seq: calls | time growth |
|---|---:|---:|---:|---:|---:|
| hyper-connection mix + lm head | 1874 | 185 | 3358 | 426 | 1.79× |
| MoE experts | 2367 | 199 | 3242 | 200 | 1.37× |
| dense matmuls (attn/GDN proj, shared expert) | 2140 | 132 | 3975 | 332 | 1.86× |
| activation quantize | 0 | 0 | 345 | 273 | new |
| linear attention (GDN) | 348 | 120 | 1119 | 245 | 3.22× |
| full attention | 371 | 125 | 512 | 139 | 1.38× |
| other | 59 | 46 | 256 | 153 | 4.36× |
npl 1: 828 dispatches/step, 7.20 ms GPU/step (top-45 kernels listed cover 7.16 ms)
npl 4: 1813 dispatches/step, 12.86 ms GPU/step (top-45 kernels listed cover 12.81 ms)
