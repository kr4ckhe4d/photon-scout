# Plan

Each phase ends at a gate. Stop and report to the user at every gate marked **ASK**; otherwise continue if the gate passes.

## Phase 0: setup (~30 min)

- [x] 0.1 Clone https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver to `~/photon-work/rebuild` (outside
      this repo; it is third-party code). Record its commit. Read README.md, CUDA.md, runtime/README.md, CHANGELOG.md,
      PHOTON-FORMAT.md, and skim `src/hiergen_model.h` and `src/photon_retrofit.h` for how the hierarchy is wired into
      llama.cpp (which tensors and layer types it hooks; whether it assumes standard attention KV).
- [x] 0.2 Write `notes/rebuild-design.md`: what the converter adds, what calibration trains, how inference runs, what
      model architectures it claims to support, and anything that looks incompatible with Qwen4 (hybrid linear-attention
      layers, hyper-connections, MTP head, its own sparse attention that keeps ~2,051 positions per token).
- [x] 0.3 Build its pinned llama.cpp (527b67126…) and its worker. Try in this order: CPU only (to run check-portable),
      then Vulkan (`--vulkan` on build.py; check that it is not Windows-only), then HIP if the pinned revision builds
      with `-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201`. Record which backends work.

## Phase 1: does Qwen4 convert? (~1-2 h)

- [x] 1.1 Wake ubuntulocal (60 GB RAM) and build the rebuild there too (CPU), since check-portable loads the whole
      model on the CPU and needs an unsplit GGUF.
- [x] 1.2 Merge UD-IQ4_XS into one GGUF (`llama-gguf-split --merge`), copy it to ubuntulocal, run
      `.build/photon-core check-portable <file>`. Save the output to `results/`.
- [x] 1.3 (not needed: it passed) If it fails, find the cause in the source and say whether a small patch could fix it.
- **Gate A1 (ASK):** report pass/fail and the reason. If it fails and no small fix exists, Track A continues only with
  the Inkling sample (Phase 2), and Phase 3 is skipped.

## Phase 2: is PHOTON mode worth anything on its own sample? (~half day; needs the user's OK to load Inkling)

- [x] 2.1 **ASK before this step:** download `Kiyo1130/Inkling2-mini-unlock-PHOTON` from Hugging Face to `~/photon-work/`,
      verify the SHA-256 against HF's `x-linked-etag`, and check that the .photon payload digests match.
- [x] 2.2 Find how to run it with an API: the rebuild's CLI chat, or the JSON Lines worker (`reference: true` = full
      context, `false` = PHOTON). If there is no HTTP server, write `scripts/photon-bench.py` that drives the worker and
      times prefill and decode the same way `engine-bench.py` did (client-side; that script was deleted with Radiance,
      so rewrite: decode rate = (tokens - 1) / (t_last - t_first), prefill = prompt tokens / time to first token, random
      nonce at the start of each prompt to defeat prefix caching).
- [x] 2.3 Run PHOTON mode vs full-context mode on the R9700: prefill and decode at 8K/32K/64K/128K, needle recall at the
      same depths, the 30K-token document Q&A, and logit drift if exposed. Two runs each.
- [x] 2.4 If time allows, the same Inkling-2-Mini through our own llama.cpp (`~/llama.cpp/models/Inkling-2-Mini`) as a
      third arm, to see how the rebuild's full-context mode compares to llama.cpp itself.
- **Gate A2 (ASK):** report the table. If PHOTON mode loses recall or document Q&A badly, or gains nothing below 64K,
  recommend stopping Track A.
- Gate A2 result (2026-12-08): stop condition met, and the user agreed to stop Track A. Phase 2 gaps, left as todos:
  - [ ] 2.5 Logit drift between PHOTON and full context. The worker returns no logits, so this would need a patch to
        the probe worker to dump top-k logits per step.
  - [ ] 2.6 Needle recall on the llama.cpp arm (only the worker's full mode ran it, 20/20).
  - [ ] 2.7 Document Q&A on a document of ~30K tokens, as specified. The one used was ~51K tokens.
  - [x] 2.8 Ablation (2026-12-08): retrieval off / summaries zeroed. Copy-back carries every correct answer (summaries
        zeroed 6/10, copy-back off 0/10).

## Phase 3: convert Qwen4 (only if A1 passed and A2 looked worth it; ~1 day)

**Skipped on 2026-12-08, the user's call at Gate A2:** Track A is stopped (PHOTON scored 5/10 on document Q&A against
10/10 with full context, and decoded at most 1.08× faster than llama.cpp below 64K; see FINDINGS.md). The steps stay
open as todos in case a better calibration path for token-conditioned models appears.

- [ ] 3.1 Run the converter on ubuntulocal with native calibration (`--calibration-backend native`); record wall time,
      peak RAM, calibration data. Verify the output .photon.
- [ ] 3.2 Run it on the R9700 (backend from Phase 0) and repeat the Phase 2 checks, plus `code-quality-test.py` thinking
      off, against the router's normal Qwen4 (UD-IQ4_XS + MTP 2 drafts, -np 1).
- **Gate A4:** write the decision into FINDINGS.md with the numbers.

## Phase 4: Track B, n-gram drafting with MTP (~1-2 days)

- [x] 4.1 Read `--spec-type` options in `~/llama.cpp/common/arg.cpp` and `common/speculative.cpp`: which n-gram types
      exist and whether a list like `draft-mtp,ngram-…` runs both (and in what order they draft).
- [x] 4.2 Build a replay set: extract 20-50 real requests from deepseek-harness / router logs (prompt + the length of
      the answer), and the 4 bench prompts as a no-repetition control.
- [x] 4.3 Measure on a new branch build (not `router`): MTP only, n-gram only, both; tok/s and accepted tokens per pass,
      greedy, -np 1, R9700. Two runs each.
- **Gate B1 (ASK):** if the combination helps agent replays and does not slow the bench prompts, propose making it the
  router default.
- Gate B1 result (2026-12-08): no help (ngram-mod + MTP 1.00×, ngram-simple + MTP 0.97× on 40 pi replays; bench
  1.00×), so keep MTP alone. Deviations: the replays came from pi sessions, not deepseek-harness (those predate
  Qwen4), and the runs used the unchanged router binary, since no code changed. Left as todos:
  - [ ] 4.4 Smaller n-gram draft caps (`--spec-ngram-simple-size-m 8/16`) and ngram-map-k, at temperature 1.0 like
        the router. Low priority: n-gram drafts fire on only ~3% of agent steps.
  - [ ] 4.5 An output-identity check that ignores tool-call IDs.

## Phase 5: Track B, multi-stream scaling (~1-2 days; only if the user runs parallel agents)

- [x] 5.1 Re-measure 1/2/4 streams on the branch (-np 4, MTP 2) with a client-timed script.
- [x] 5.2 Profile one 4-stream decode step: kernel count and time per op vs 1 stream. Find what does not batch (MoE
      expert dispatch, MTP verify, recurrent-state updates).
- **Gate B2 (ASK):** report the cause and the estimated work before building anything.
- Gate B2 result (2026-12-08): the cause is that the fused decode kernels are capped at 3 tokens a pass
  (`HC_MIX_MAX_T = 3`, moe9 T ≤ 3), so 4+ tokens fall back to generic kernels (828 → 1,813 dispatches per step), plus
  per-sequence recurrent state. Estimate: +30-40% at 4 streams for 2-4 days of kernel work. The user chose the
  write-up; not built. Left as todos:
  - [ ] 5.3 Fused hyper-connection mix, moe9 and shared-expert/GDN kernels templated on T ≤ 12, with activation
        quantization fused into the input loads, on a new branch.
  - [ ] 5.4 Try `parallel = 2` + `--kv-unified` in the Qwen4 router preset (no code; about 191 tok/s total for two
        agents, against 154 for one).

## Phase 6: write-up

- [x] 6.1 FINDINGS.md summary at the top: answers to A4, B1, B2 with numbers.
- [x] 6.2 Add the project to the research site (see CLAUDE.md), deploy, screenshot.
- [x] 6.3 Ask the user whether to commit and push; create the GitHub repo only if they say so.
