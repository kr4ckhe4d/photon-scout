# Background from the scoping session (2026-12-07)

## The paper

"PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation", Ichikawa et
al. (Fujitsu), ACL 2026 long paper, pages 38365-38383. https://aclanthology.org/2026.acl-long.1778.pdf (text in
`photon-paper.txt`; arXiv 2512.20687).

- A new architecture trained from scratch, not a conversion method. A bottom-up encoder compresses tokens into
  coarser latent streams (chunk lengths C1 = 4, C2 = 4, so the top level has one state per 16 tokens); top-down local
  decoders rebuild tokens with attention bounded to their chunk, so chunks decode in parallel.
- RecGen (recursive generation) updates only the coarsest stream during generation, with no re-encoding of new tokens:
  ~2.2x throughput over its plain HierGen at 600M, and per-sample memory 0.023 -> 0.012 GiB.
- Models 600M / 900M / 1.2B, trained at 2048 context. KV memory 8.9-13.1x lower. "Up to 103x throughput per unit
  memory" (TPM: K tokens/s per GiB), a many-concurrent-requests metric.
- Quality cost: WikiText PPL 22.38 -> 29.91 at 600M, 19.68 -> 23.79 at 1.2B; SciQ 81.50 -> 69.30 at 1.2B.

## Fujitsu's December 4, 2026 announcement

Fujitsu's own pages returned HTTP 429 to every fetch; these numbers are from the AgentsPulse summary
(https://agentspulse.github.io/tutorials/fujitsu-kozuchi-photon/, 2026-12-05) and news coverage, not verified at source.

- "Model conversion technology" turns existing open-weight transformers into PHOTON "while preserving their knowledge".
  No paper, algorithm, data or compute figures for the conversion are public.
- Converted: Poolside Laguna S 2.1 (118B, ~8B active) and Inkling 2 Small (594B, ~17B active). One PRIMERGY GX2580 M8s,
  4 of 8 B300 GPUs, concurrent agent traffic, 15:1 input:output, 90% KV-cache hit rate. Speedup vs baseline:
  131K 2.8x / 2.7x, 262K 5.2x / 4.7x, 524K 9.2x / 8.5x, 1M 11.4x / 9.3x (Laguna / Inkling). Quality: "equivalent level",
  no before/after scores published.
- PHOTON 35B A3B, trained from scratch: geometric mean 56.5% vs 37.6% for Gemma 4 26B A4B over 26 benchmarks, wins 21;
  "up to 8.3x" throughput. Hardware and context not disclosed.
- No weights, converter or code public; access through paid proof-of-concept trials from 2026-12-04. Fujitsu has no
  PHOTON models on Hugging Face (checked).

## Community work (from the user's X screenshots, 2026-12-07)

- **kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver** (https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver),
  "PHOTON Rebuilt" / "Shino Engine": created 2026-12-07, α1.1.1, ~170 stars, C++ and Python, noncommercial no-fee
  licence (Fujitsu's Dr. Ichikawa permitted publication).
  - Converts a GGUF to `.photon` = original GGUF byte for byte + a "hierarchy" sidecar GGUF + runtime manifest.
    The sidecar is calibrated with the base model frozen (PyTorch or native backend, `--calibration-device cuda`).
  - Encoder and local decoder share the original weights; their KV states and attention spans are separate.
    Older context is compressed; the latest request and tool call/result pairs are kept as exact tokens.
  - Runs on a pinned llama.cpp (527b67126edabbaec810786ef4ffa98046f6e7b0) through its own worker (`src/convert_unlock.cpp`
    ~100 KB, `hiergen_model.h`, `photon_retrofit.h`). CPU, CUDA (Linux), Vulkan (Windows ARM64 tested), Metal opt-in.
    No ROCm/HIP mentioned.
  - `photon-core check-portable <unsplit.gguf>` checks a new architecture on the CPU without calibrating.
  - Known issues (its README): conversion can lower answer quality; worse long-document reading; an early-stop bug at a
    64-token boundary (diagnostic only so far).
  - Sample: https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON (no sign-in). The JSON Lines worker runs it in
    PHOTON mode (`reference: false`) or full-context mode (`reference: true`) on the same weights.
- Cato Nooka: 51.1K tok/s cold prefill at 128K on an RTX 5090 (2.57 s, "6/6 recall"), 15.4K on a 3090, with PHOTON.
  Decode 300-780 tok/s on short prompts with drafting.
- Brad (@bradlishman), "PHOTON-X": replicated the paper's 600M model and reports beating Fujitsu's recegen/hiergen on
  speed and KV; working toward 1M-context replication on Laguna S 2.1. Research-scale, not a usable chat model.

## Our baseline (2026-12-07, one R9700, Qwen4-35B-A3B UD-IQ4_XS, MTP 2 drafts, f16 KV, client-timed)

| test | upstream llama.cpp | fork branch (router) | Radiance 2.6.0 (IQ4R-V4, since removed) |
|---|---|---|---|
| decode, short prompt | 115.9 | 151.0 | 233.1 |
| decode at ~30K / ~61K | 103.4 / 92.7 | 116.1 / 123.9 | 198.3 / 215.7 |
| prefill 2K / 8K / 30K / 61K | 3489 / 3620 / 3184 / 2670 | 3216 / 3599 / 3168 / 3186 | 1953 / 3394 / 2876 / 3270 |
| 1 / 2 / 4 streams aggregate | 116 / 179 / 198 | 148 / 187 / 203 | 222 / 339 / 427 |

- In real agent sessions the router decodes 103-123 tok/s; MTP draft acceptance 58-80%.
- Qwen4 already attends to only ~2,051 positions per token at depth; step 17 of the fork's decode work (sparse flash
  attention on RDNA4) gathers only those, +13% at 64K. So PHOTON's "read less history per token" gain is partly
  already there for Qwen4. Qwen4 also has recurrent (linear-attention) layers with fixed-size state, which PHOTON's KV
  savings do not apply to.
- Single-stream decode on this card is limited by kernel launches, not KV reads (~900 launches a token; HIP graphs are
  already on). Radiance's lead came from recording each decode pass once and replaying it (658 dispatches for a
  3-token pass).
