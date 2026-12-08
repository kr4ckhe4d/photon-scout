# Findings

Summary (2026-12-08):

- **A4, is PHOTON useful here: no.** Track A was stopped at Gate A2 on 2026-12-08. On its own best-case Inkling sample,
  PHOTON got 5/10 on document Q&A with fabricated numbers, against 10/10 with full context. Its decode gain over
  llama.cpp is 0.99–1.08× below 64K and 1.42× at 128K. An ablation shows why the quality is poor: every correct
  answer comes from copying exact archive tokens back. With summaries zeroed it scores 6/10; with copy-back off,
  0/10. The hierarchy's summary vectors carry nothing a frozen model can read. A Qwen4 conversion would also lose
  MTP and get a weaker calibration.
- **B1, n-gram drafting with MTP: no gain, so keep plain MTP.** Measured on 40 real Qwen4 agent requests (pi
  sessions, 9-56K context), the best combination (ngram-mod + MTP) ran at 117.2 tok/s against 117.3 for MTP alone, and
  ngram-simple + MTP at 113.4 (0.97×). The bench prompts were unchanged (1.00×). Two requests out of 40 gained 25-35%.
- **B2, multi-stream scaling: the fork's fused decode kernels stop at 3 tokens per pass.** With 4 parallel streams
  (4 tokens a pass, or 12 with MTP) every layer falls back to generic kernels: 828 → 1,813 dispatches and
  7.2 → 12.9 ms of GPU time per step. Server aggregate tok/s at 1/2/4 streams: 154/191/220 with MTP and 114/177/230
  without, so at 4 streams MTP no longer helps. Extending the fused paths to 4-12 tokens is estimated at +30-40% at
  4 streams, for roughly 2-4 days of kernel work. Gate B2 decision (2026-12-08): not built. The project stops at the
  write-up, and the fix stays a todo (PLAN 5.3).

<!-- Dated entries below, newest first: what was measured, the numbers, the command, the log path. -->

## 2026-12-08: Phase 2 follow-up: PHOTON's document answers come from copy-back alone; the summaries add nothing

**Prompt for this check.** A public X thread by @eiho_tsukuyomi, about the rebuild on Qwen2.5-0.5B, made three
claims:
- every compressed question fails;
- calibrated, uncalibrated and nearly-zeroed summaries score the same;
- the summary vectors disrupt generation instead of carrying content.

This check tests the same claims on the Inkling sample with its 112-step tuning, on the Phase 2 document Q&A
(10 questions, ~50,870 prompt tokens).

**How:**
- **Patch:** `scripts/photon-ablate.patch` applies to a copy of the rebuild's `src/hiergen_model.h`; the clone itself
  is untouched. It adds two environment switches:
  - `PHOTON_ABLATE_RETRIEVAL=1` sets `retrieval_tokens` to 0, so nothing is copied back from the archive;
  - `PHOTON_ABLATE_SUMMARY=1` zeroes the coarse hidden state inside `condition()`. The 16 prefix vectors are then
    built from the converter bias alone, which keeps their shape but carries no content.
- **Worker:** built as `.build/photon-probe-ablate-hip`.
- **Command:** `scripts/phase2-run.sh results/2026-12-08-ablation ablate-hip -- ...`, PHOTON mode only, using the new
  `--modes` option in `photon-bench.py`.

| PHOTON variant | correct | archive tokens copied back per question |
|---|---:|---:|
| as shipped (Phase 2) | 5/10 | 84-127 |
| summaries zeroed, copy-back on | **6/10** | 84-127 |
| copy-back off, summaries on | 0/10 | 0 |
| both off | 0/10 | 0 |
| full context, same weights (Phase 2) | 10/10 | – |

Questions answered right: Q2, Q4, Q5, Q6 and Q9 as shipped. Zeroing the summaries kept those and added Q8.

**Reading:**
- **Copy-back carries everything.** The PHOTON-specific path (coarse session → summary → 16 prefix vectors) carries
  no usable document content into the answer, even on the sample tuned by the 112-step pipeline. Every correct answer
  comes from the copy-back of up to 128 exact archive tokens chosen by keyword match. That fits Phase 2: correct
  answers were the questions whose wording matched a distinctive phrase.
- **The summaries hurt slightly.** Zeroing them gained one answer: Q8, "2,231 µs", which the shipped mode answered
  with a section title. This agrees with the thread's finding that the summaries disrupt generation.
- **With copy-back off, both variants fail.** They gave plausible, confident, wrong numbers (for example "1,024
  dispatches", "5.5 GiB").
- **What this means for Track A:** a Qwen4 conversion has copy-back off by default and only 3 calibrated scalars, so
  it would have only the path shown here to carry nothing. The Gate A2 stop stands, with a stronger reason: this is
  not a tuning problem. A frozen model does not read summary vectors it was never trained on. Fixing that needs a
  trained summarizer (ICAE-style) or LoRA on the generator, which is training and out of scope (REQUIREMENTS).

## 2026-12-08: Phase 5, B2: multi-stream decode loses the fork's 1-3-token fused kernels

**Setup:**
- Qwen4-35B-A3B UD-IQ4_XS on the R9700 alone (`HIP_VISIBLE_DEVICES=1`), router build aeae5dd73. The `qwen4-decode`
  branch is on the same commit.
- f16 KV, flash attention, `-lm dio -lzm on -ot per_layer_token_embd=CPU`.
- Script: `scripts/phase5-run.sh results/2026-12-08-phase5`.
- Parts:
  - **streams:** llama-server `-np 4 -c 32768`, with and without MTP n-max 2. `scripts/streams-bench.py` sends 1/2/4
    concurrent streaming requests (the 4 bench prompts, 512 tokens, greedy, thinking off, ignore_eos). Aggregate is
    all tokens divided by the first-to-last-token window. 2 runs each.
  - **batched:** `llama-batched-bench -npp 64 -ntg 256 -npl 1,2,4,8`, with no server and no MTP.
  - **ktrace-batched:** the same under the roctracer LD_PRELOAD tool
    (`~/code/local-llm-benchmarks/benchmarks/qwen4-decode/libktrace.so`), at ntg 32 and 288. The difference is 256
    decode steps, so prefill and load cancel out. Grouped by `scripts/phase5-kernels.py`.

**5.1, scaling** (tok/s, mean of 2 runs; runs agree within 4%):

| streams | server + MTP 2: aggregate | per stream | server, no MTP: aggregate | batched-bench, no MTP, no server |
|---|---:|---:|---:|---:|
| 1 | 154.3 | 154 | 113.7 | 113.4 |
| 2 | 191.6 | 96-101 | 177.2 | 183.3 |
| 4 | 220.5 | 54-65 | 229.8 | 250.2 |
| 8 | – | – | – | 340.3 |

- **Old baseline:** 2026-12-07 measured 148/187/203 with a different, deleted client script. Radiance reached
  222/339/427 on the same card.
- **MTP stops paying at 4 streams.** It adds 36% for one stream, 8% for two, and at four it is 4% slower than no
  drafting.
- **Server overhead:** the server without MTP is 8% below batched-bench at 4 streams (229.8 against 250.2).

**5.2, where the time goes** (per decode step, batched-bench, `kernels-by-category.md`):

| category | 1 seq: µs/step | 1 seq: calls | 4 seq: µs/step | 4 seq: calls | time growth |
|---|---:|---:|---:|---:|---:|
| hyper-connection mix + lm head | 1,874 | 185 | 3,358 | 426 | 1.79× |
| MoE experts | 2,367 | 199 | 3,242 | 200 | 1.37× |
| dense matmuls (attention/GDN projections, shared expert) | 2,140 | 132 | 3,975 | 332 | 1.86× |
| activation quantize (`quantize_q8_1`, `quantize_mmq`) | 0 | 0 | 345 | 273 | new |
| linear attention (GDN recurrence, conv, state copies) | 348 | 120 | 1,119 | 245 | 3.22× |
| full attention (sparse FA, indexer, kpool, rope) | 371 | 125 | 512 | 139 | 1.38× |
| other (norms, adds) | 59 | 46 | 256 | 153 | 4.36× |
| **total** | **7,200** | **828** | **12,860** | **1,813** | 1.79× |

Wall time per step: 8.8 ms at 1 sequence and 16.0 ms at 4, against 7.2 and 12.9 ms of GPU time. The GPU sits idle for
1.6 ms per step at 1 sequence and 3.1 ms at 4, which grows with the dispatch count.

**Why 4 streams lose:**
- **The fused paths are capped at 3 tokens.** The fork's decode work (steps 1-22 in `qwen4-llama-decode.md`) fused
  each layer into a few custom kernels:
  - `qwen4_hc_mix_down/up_pre`, capped by `HC_MIX_MAX_T = 3` in `ggml/src/ggml-cuda/dsv4-hc.cuh`;
  - `qwen4_moe9_*` (T = 1-3, `mmvq.cu:2201`);
  - the Q8_0 input paths.
  3 tokens is exactly one stream with MTP 2 drafts.
- **At 4 tokens a pass, everything runs as stock kernels:**
  - the hyper-connection mix becomes `mul_mat_vec_q<Q6_K, 4>` + `mul_mat_f<bf16>` + separate `hc_pre`/`hc_post`/
    silu/scale;
  - each matmul quantizes its input on its own (`quantize_q8_1`, 243 calls a step);
  - the MoE runs as `mul_mat_vec_q_moe`.
  Dispatches go up 2.2×.
- **With MTP, a 4-stream pass is 12 tokens,** so the server never reaches the fused paths either. That is why MTP
  stops helping there.
- **Linear attention grows 3.2×, and that part is inherent.** Each sequence has its own recurrent state (GDN
  128×128 per head, plus conv state) to read and write. `concat`/`cpy_scalar` state copies add more.
- **The MoE scales well (1.37×),** since 4 tokens share most expert reads. Weight bandwidth is not the problem.

**Estimate (Gate B2, not built):**
- **Work:** template the fused hyper-connection mix, MoE and shared-expert/GDN kernels on T up to 12, and fuse
  activation quantization into the input loads for T > 3.
- **Optimistic gain:** the hyper-connection mix back near its fused cost (about −2 ms), no separate quantize
  (−0.35 ms), and fewer dispatches (about −1 ms of gaps). That puts a 4-sequence step near 11.5 ms instead of 16.0,
  or roughly 330-350 tok/s aggregate at 4 streams without MTP, against 230-250 now (+30-40%). Gains at 2 streams
  would be smaller.
- **Cost:** 2-4 days of kernel work with KLD checks for each fused path, judging by steps 15-22 of the decode log.
- **Cheaper, no code:** the router runs `parallel = 1`, so concurrent agents queue. `-np 2` (with `--kv-unified`
  so the slots share the 128K) would already take two agents from 154 to about 191 tok/s total, at about 96-101 each.

## 2026-12-08: Phase 4, B1: n-gram drafting does not add to MTP on real agent traffic

**4.1, how llama.cpp combines drafters** (router build aeae5dd73, `common/speculative.cpp`):
- `--spec-type a,b` makes a fallback chain, not a stack. `common_speculative_init` fixes the priority whatever order
  the list is in: ngram-simple, ngram-map-k, ngram-map-k4v, ngram-mod, ngram-cache, then the draft-model types (MTP
  among them).
- Each step, `common_speculative_draft` asks each drafter in turn and stops at the first non-empty draft. MTP only
  drafts when no n-gram drafter matched.
- An n-gram draft is capped only by the slot's room and its own size: up to 48 tokens for ngram-simple (`size_m`) and
  48-64 for ngram-mod (`n_min`/`n_max`). MTP drafts 2.
- Switching drafters is safe. MTP's `process()` catches its own KV up on every target batch, whoever drafted, and
  `accept(is_other=true)` keeps its pending hidden row.

**4.2, replay set.** `scripts/replay-build.py` (seed 7) produced `results/2026-12-08-phase4/replay.jsonl`: 40
requests, 5 consecutive steps from each of 8 Qwen4 sessions.
- **Source:** pi sessions from pi-hill-drive (2026-12-04) and pi-lanka-village (2026-12-05). The deepseek-harness logs
  predate Qwen4 (Qwen3.8, October and November), so they were not used.
- **Context:** 8.6K-56K tokens. Original answers were 28-8,286 tokens.
- **How each request was rebuilt:**
  - The system prompt is pi's logged sections joined together.
  - Messages are in OpenAI format: thinking becomes `reasoning_content`, tool calls become `tool_calls`.
  - Screenshots (376 in these projects) are replaced with a text placeholder.
  - Tool schemas are rebuilt from the argument names, since pi does not log them.
  - `reasoning_effort` is "low". That is the preset default those sessions actually ran with: pi logs "medium", but
    Qwen4's template rejects "medium".
- **Control:** the 4 YASAKANI bench prompts (`llama_bench_match.py`, 512 tokens, thinking off, ignore_eos).
- **The replay set holds session content, so it stays out of the website's raw data.**

**4.3, measurement.**
- **Script:** `scripts/phase4-run.sh results/2026-12-08-phase4 2`.
- **Server:** the router binary (aeae5dd73, unchanged) with the router's Qwen4 preset settings:
  - UD-Q6_K_XL on both cards, 128K context, f16 KV, `-ub 1024 -b 2048 -np 1 --ctx-checkpoints 4`;
  - `-lv 4` so the server prints each drafter's statistics;
  - a fresh server per arm and run.
- **Requests:** greedy, `cache_prompt` on, `max_tokens` = the original answer length capped at 2,048.
- **Speed:** total generated tokens divided by total decode time across all 40 requests (server `timings`).
- **Analysis:** `scripts/phase4-summary.py`, written to `results/2026-12-08-phase4/summary.md`.

| arm | replay tok/s (run 1 / 2) | replay vs MTP | accepted / drafted | tokens per pass | bench tok/s | bench vs MTP |
|---|---:|---:|---:|---:|---:|---:|
| none | 85.9 / 86.2 | 0.73× | – | 1.00 | 95.5 | 0.74× |
| **draft-mtp, n-max 2 (router today)** | **116.9 / 117.8** | 1.00× | 11,587 / 16,170 (71.7%) | 2.42 | **128.8** | 1.00× |
| ngram-simple | 87.3 / 87.6 | 0.75× | 2,209 / 11,085 (19.9%) | 1.11 | 95.9 | 0.74× |
| ngram-mod | 87.6 / 87.8 | 0.75× | 986 / 3,837 (25.7%) | 1.05 | 95.8 | 0.74× |
| ngram-simple + MTP | 112.9 / 113.9 | 0.97× | 12,448 / 24,758 (50.3%) | 2.56 | 129.1 | 1.00× |
| ngram-mod + MTP | 116.8 / 117.6 | 1.00× | 12,140 / 19,155 (63.4%) | 2.48 | 129.4 | 1.00× |

How the drafts split inside the combined arms (server trace statistics, end of the replay):
- **ngram-simple + MTP:** ngram-simple made 221 drafts. It drafted 9,733 tokens and 2,118 were accepted (21.8%), about
  44 tokens drafted to get 10 accepted. MTP made the other 7,516 drafts, at 70.1% acceptance.
- **ngram-mod + MTP:** ngram-mod made 53 drafts, with 896 of 3,097 tokens accepted (28.9%). MTP made the rest
  (70.3%).

**Reading:**
- **N-gram matches are rare in this traffic, and long drafts are costly.** Only about 3% of steps get an n-gram draft.
  When one does, it replaces MTP's 2-token draft (72% accepted) with a ~45-token run that is only ~22% accepted.
- **Accepted tokens per pass go up but speed goes down.** Each verify pass over ~45 tokens costs several decode steps
  on this MoE model. So ngram-simple + MTP raises tokens per pass (2.56 against 2.42) and still loses 3% of tok/s.
- **ngram-mod fires less and breaks even.**
- **Wins are rare.** Two of the 40 requests gained 25-35% with an n-gram arm: 10-38-29 step 36, 117 → 146 tok/s, and
  09-44-53 step 17, 115 → 155. In both the answer re-types a block of the context. Several short tool-call turns lost
  10-20% with ngram-simple.
- **Why so little copying:** these agents make small `edit` calls (only the changed lines), short `read`/`bash` calls
  and brief thinking. They do not re-emit whole files, which is the case n-gram drafting is built for.

**Caveats:**
- **Greedy outputs differ between arms.** A different verify batch shape changes the floating-point results slightly,
  so the greedy text diverges: total generated tokens are 19,726 for MTP and 21,965 for none. Within one arm, the two
  runs produced the same token count, which shows each arm is deterministic.
- **The text-identity check failed.** The planned check hashed each output, but the hash includes llama-server's
  random tool-call IDs, so the hashes cannot be compared. Token counts were used instead.
- **Many answers hit the cap.** 224 of 480 answers stopped at `max_tokens` (the original length), as expected for
  replays whose text diverges from the original.
- **Not tested:**
  - temperature 1 (the router's real sampling);
  - smaller n-gram draft caps, for example `--spec-ngram-simple-size-m 8`;
  - ngram-map-k / k4v / cache.
  Smaller caps would cut the cost of wrong drafts but also the rare large wins. With n-gram drafts on only ~3% of
  steps, the most any tuning could gain here is a few percent.

**Gate B1:** the combination does not help the agent replays (0.97-1.00×), so the gate's condition for changing the
router default is not met. The recommendation is to keep `--spec-type draft-mtp --spec-draft-n-max 2`.

## 2026-12-07: Phase 2, A2: PHOTON on its own Inkling sample is fast and recalls needles, but halves document Q&A

**Setup.**
- Sample: `Kiyo1130/Inkling2-mini-unlock-PHOTON`, commit c305031e. The .photon is 17,643,048,960 bytes, SHA-256
  `c22cad7d…eef2f3`, matching HF's `x-linked-etag` and the repo's SHA256SUMS. The payload digests verified on extract:
  - `base.gguf` (UD-Q4_K_XL of isichan-ai/Inkling-2-Mini-Unlock), `7899c36e…`;
  - `hierarchy.gguf`, `0cb860cc…`.
- Profile: chunk 512, prefix 16, retrieval 32.
- Engine: rebuild 8fa8263, pinned llama.cpp 527b671 built with HIP for gfx1201. All 49/49 layers run on the R9700
  (`HIP_VISIBLE_DEVICES=1`).
- PHOTON and full context come from the same worker process. The public `serve-internal` ignores `reference: true`, so
  `scripts/photon-probe-worker.cpp` runs the unchanged worker with `offline_probe=true`.
- Third arm: the same `base.gguf` (byte-identical) in our llama.cpp (`router` build aeae5dd73) via llama-server, with
  flags `-fa on -c 131072 -ub 512 -np 1`, temperature 0 and `cache_prompt false`.
- Every prompt starts with a random nonce, and decoding is greedy (seed 42).

How each test was run:
- Speed: an essay continuation with a budget of 256 tokens, two runs per depth.
- Needle and doc Q&A: one run each, since greedy decoding is deterministic.

Commands are in `scripts/phase2-run.sh` (PHOTON and full) and `scripts/phase2-llama-arm.sh` (llama.cpp). Results and
logs are in `results/2026-12-07-phase2/`.

**Speed** (tok/s, mean of 2 runs; runs agree within 0.5%; TTFT is the time to first token):

| depth | PHOTON prefill | PHOTON decode | PHOTON TTFT | worker full prefill | worker full decode | llama.cpp prefill | llama.cpp decode | llama.cpp TTFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K | 13,457 | 66.0 | 0.6 s | 900 | 56.1 | 1,282 | 66.9 | 6.2 s |
| 32K | 43,697 | 66.1 | 0.7 s | 536 | 39.0 | 1,096 | 61.3 | 29 s |
| 64K | 70,060 | 66.0 | 0.9 s | 347 | 27.9 | 910 | 55.4 | 70 s |
| 128K | 104,361 | 65.9 | 1.2 s | 198 | 20.2 | 684 | 46.6 | 187 s |

PHOTON's "prefill" is prompt tokens divided by time to first token. It never runs the model over the archived text, so
read it as a TTFT figure, not a throughput figure.

The rebuild's own full-context mode is not a fair baseline. Its sessions use n_batch 256, and at 128K it is 3.5× slower
at prefill and 2.3× slower at decode than llama.cpp on the same weights. Against llama.cpp, PHOTON's decode gain is:

| depth | decode gain |
|---|---:|
| 8K | 0.99× |
| 32K | 1.08× |
| 64K | 1.19× |
| 128K | 1.42× |

The real gain is TTFT on a cold prompt: 1.2 s against 187 s at 128K.

**Needle recall** (5 needles at 5/25/50/75/95% depth per context size; `needle-hip.jsonl`):

| mode | 8K | 32K | 64K | 128K |
|---|---|---|---|---|
| PHOTON | 5/5 | 5/5 | 5/5 | 5/5 |
| full | 5/5 | 5/5 | 5/5 | 5/5 |

The needles are distinctive phrases, which is what the archive copy-back is built to find: each PHOTON answer copied
32 archive tokens back into the local window. The llama.cpp arm was not run on needles.

**Document Q&A.** 10 questions over `qwen4-llama-decode.md`, whose answers are numbers or IDs. The document is
~50,870 prompt tokens, not the planned 30K. Results are in `docqa-hip.jsonl` and `docqa-llama.jsonl`.

| arm | correct | time per question |
|---|---:|---:|
| llama.cpp | 10/10 | 53 s |
| worker full | 10/10 | 127 s |
| PHOTON | 5/10 | 1.5 s |

PHOTON's misses were confident, plausible-looking wrong answers, not refusals:
- "131–134 GB/s" for 131–196;
- "22.9 → 23.4 tok/s" for 91.5 → 116.5;
- "0.000" for 36.8%;
- a section title instead of 2,231 µs;
- "PPL 0.0252" for 6.959756.

Its hits were questions whose wording matches a distinctive phrase near the answer, and they are spread across the
document's depth.

**Logit drift:** not measured. The worker does not return logits, and full and PHOTON answers differ in text anyway.

**Reading (Gate A2).** The gate's stop condition is met:
- **Quality:** PHOTON loses document Q&A badly, 5/10 against 10/10. Its errors are fabricated numbers, the worst kind
  for a coding agent.
- **Speed:** against a real server, the decode gain below 64K is at most 1.08× (and 0.99× at 8K). What PHOTON wins is
  cold-prompt TTFT, which the router's prompt cache already covers for agent loops that re-send the same prefix.
- **This is the best case.** The sample came from a 112-step unpublished pipeline. A Qwen4 conversion would get native
  calibration only (3 scalars, no low-rank sidecar, copy-back off by default), and would give up MTP, which the fork
  already uses for 116–124 tok/s at 30–60K.

## 2026-12-07: Phase 1, A1: the rebuild accepts Qwen4-35B-A3B (check-portable passes)

**Answer to A1: yes.** `photon-core check-portable` on an unsplit Qwen4-35B-A3B UD-IQ4_XS exits 0:

```json
{"context":1048576,"embedding_interface":"token-conditioned","hidden_interface":"backend-result",
 "logits_max_abs_error":7.848,"logits_relative_l2":0.3668,"sampled_tokens":8,
 "source":{"architecture":"qwen4exp","bytes":32036540576,"embedding_type":"q5_K","embedding_rows":248320,
           "tensor_count":912,"width":2048}}
```

- **Input.** The two `UD-IQ4_XS` shards merged with `~/llama.cpp/build/bin/llama-gguf-split --merge` (fork build;
  byte copy, no requantising) into `~/photon-work/qwen4/Qwen4-35B-A3B-UD-IQ4_XS.gguf`, 32,036,540,576 bytes (= sum of the
  shards), SHA-256 `e1cf779a66a3a945ca9874c072d0582db96a00b364b4f08e64e537970768f2c5`, identical after rsync to
  ubuntulocal (2 min at ~270 MB/s).
- **Run.** ubuntulocal (5950X, 60 GB), rebuild `8fa8263` built on CPU against pinned llama.cpp `527b671`; 2.5 s wall,
  peak RSS 7.3 GiB (the file is mmapped; MemAvailable stayed at 56 GiB). Script `results/2026-12-07-phase1/run-check.sh`,
  output and stderr in `results/2026-12-07-phase1/`.
- **How to read it.** Feeding Qwen4 its own token embedding as a vector does not reproduce token-ID logits (relative L2
  0.37), because the per-layer n-gram table sees a stand-in image token instead of the real token
  (`notes/rebuild-design.md`). So the check took its token-conditioned branch: a latent and its negation must give
  different logits after one text token, which passed. The hidden state is read from `result_norm` (the 2048-wide
  hyper-connection head mix) since `n_embd_out` = 4 × 2048. Both matched the Phase 0 prediction.
- **What it does not show.** It runs 8 tokens through the plain model; no HierGen, no calibration, no quality. It also
  fixes the conversion route: as token-conditioned, Qwen4 can only take native calibration (3 scalars, low-rank
  sidecar matrices left at zero), so a converted Qwen4 would be the base model plus 3 tuned numbers. Whether that
  generates anything useful is Phase 3; whether PHOTON mode is worth anything even in the best case is Phase 2.
- 1.3 (find the failure cause) is not needed.

## 2026-12-07: Phase 0, rebuild cloned, read, and built on CPU, Vulkan and HIP

**Versions.** Rebuild `kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver` at `8fa8263bdae02f34e769a116f3dbd8101c2b895d`
(α1.1.1, 2026-12-07 22:42 +0900), in `~/photon-work/rebuild`. Pinned llama.cpp `527b67126edabbaec810786ef4ffa98046f6e7b0`
(upstream, 2026-12-06), in `~/photon-work/llama.cpp`. Toolchain: GCC 16.2.1, CMake 4.5.0, ROCm 7.2.4, Mesa RADV
26.2.6 (Vulkan 1.4.363), Python venv `~/photon-work/photon-venv` (numpy, jinja2, pinned gguf-py).

**Builds** (all exit 0; logs `results/2026-12-07-phase0/build-{cpu,gpu}.log`):

| backend | llama.cpp build dir | worker | sees |
|---|---|---|---|
| CPU | `build` (README recipe) | `.build/photon-core` | CPU |
| Vulkan | `build-vulkan` (`-DGGML_VULKAN=ON`) | `.build/photon-core-vulkan` | `Vulkan0` = R9700 with `GGML_VK_VISIBLE_DEVICES=1` |
| HIP | `build-hip` (`-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201`) | `.build/photon-core-hip` | `ROCm0` = R9700 with `HIP_VISIBLE_DEVICES=1` |

`build.py --vulkan` is Windows-only (it refuses on Linux); the Linux route is to build llama.cpp with the backend on
and pass `--llama-lib`. The pinned revision builds with HIP for gfx1201 unchanged. A HIP device is named `ROCm0`, so
`--device cuda` cannot select it (the worker matches the `CUDA` name prefix); use `--device gpu`.

**Backend check.** The rebuild's `tests/smoke.py` passes on the CPU worker (synthetic Llama and Qwen2 models through
check-portable, native calibration, convert and chat; 4.4 s). `scripts/phase0-backend-smoke.py` converts the same
synthetic Llama model and runs `chat` with a 24× repeated prompt (several HierGen chunks) through each worker: CPU, Vulkan
and HIP all return a reply, and both GPU arms offload 2/2 layers to the R9700 (`results/2026-12-07-phase0/backend-smoke.txt`).
This shows the code paths run on each backend; it says nothing yet about speed or about Qwen4.

**What the rebuild is** (details and line references in `notes/rebuild-design.md`):

- Not the paper's trained hierarchy. HierGen runs the frozen base model twice: a coarse session over one input vector
  per chunk (a weighted mean of that chunk's token embeddings), and a local session over 4-16 "prefix" vectors made
  from the coarse session's last hidden state plus the current chunk's exact tokens. All older context reaches a new
  token only through those prefix vectors.
- Each generated token is still one full forward pass of the base model over a short KV; every chunk the local
  session is reset and re-prefilled. No speculative decoding in HierGen mode, so Qwen4's MTP head would go unused.
- Qwen4 has `per_layer_token_embd`, which makes it "token-conditioned": the converter then allows only native
  calibration, a coordinate search over 3 scalars on 12 synthetic "package code" prompts, with every low-rank sidecar
  matrix left at zero and archive copy-back (`retrieval_tokens`) off by default. The Inkling sample was made by a
  different, unpublished pipeline (chunk 512, prefix 16, 112 steps), so it is a best case for Phase 2.
- The public worker already has the JSON Lines interface Phase 2 needs (`photon-core serve-internal`, `reference`
  true/false), so no non-public backend is required.
- Expectation for Track A, before measuring: HierGen decode on Qwen4 cannot beat a short-context full forward pass
  without MTP (~116 tok/s on upstream), which is below the fork's current 116-124 tok/s at 30-60K with MTP. The
  big prefill figures come from never running the model over the archived text.

**Qwen4 and check-portable (prediction for Phase 1).** The pinned llama.cpp has `qwen4exp`. Its per-layer n-gram
table takes a stand-in image token ID for embedding inputs (`src/models/qwen4exp.cpp:1314-1330`), and its
`result_norm` is the 2048-wide output of the hyper-connection head mixer, so check-portable should pass as
`token-conditioned` / `backend-result`. Not run yet: it needs the merged GGUF on ubuntulocal (Phase 1).
