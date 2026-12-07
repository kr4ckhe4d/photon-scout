# Requirements

## Questions to answer

### Track A: conversion

A1. **Does the community rebuild accept Qwen4-35B-A3B at all?** Its `check-portable` command answers this without
    calibration. Evidence: the command's full output on an unsplit Qwen4 GGUF, and if it fails, the reason (unsupported
    layer type, hybrid recurrent layers, MTP head, hyper-connections) found in the rebuild's source.

A2. **Is the rebuild's PHOTON mode worth anything on a model it already supports?** Use its published Inkling2-mini
    sample, which can run in PHOTON mode and in full-context mode on the same weights. Evidence, both modes, same card:
    - prefill tok/s at 8K / 32K / 64K / 128K, and decode tok/s at those depths (client-timed);
    - needle recall at the same depths (`needle-test.py`, or the same needles sent through the rebuild's own CLI or
      worker if it has no OpenAI server);
    - a long-document Q&A check: 10 questions over one ~30K-token document whose answers are in the text, graded exactly;
    - output drift: KLD or top-1 agreement of PHOTON mode against full-context mode if the worker exposes logits; if not,
      say so and rely on the task checks.

A3. **If A1 passes: convert Qwen4-35B-A3B and measure it the same way.** Record the calibration's wall time, RAM,
    and data. Compare the converted model against the router's normal Qwen4 (UD-IQ4_XS + MTP) on the A2 checks, plus
    `code-quality-test.py` (thinking off) as the quality floor.

A4. **Decision:** is PHOTON (via the rebuild) useful for one user running coding agents at 10-60K context on one R9700?
    Answer with the numbers. Fujitsu's own gains are 2.7x at 131K up to ~10x at 1M, from many concurrent agent streams
    on 4x B300; expect much less at short context and one stream, and say how much.

### Track B: ideas for llama.cpp that need no new weights

B1. **N-gram drafting with MTP.** Agent output repeats context (file contents, edits, tool results). Measure whether
    llama.cpp's n-gram speculative types (`--spec-type` takes a comma-separated list; see `--spec-ngram-*` options)
    stack with `draft-mtp` or replace it, and the effect on accepted tokens per pass and tok/s:
    - on a replay of real agent requests (the router logs from deepseek-harness sessions hold them), and
    - on the 4 standard bench prompts (no repetition, so it must not get slower there).
    Baseline today: MTP 2 drafts, 58-80% acceptance in agent traffic, 103-123 tok/s in agent sessions vs 129 empty.

B2. **Multi-stream decode scaling.** On one R9700 with UD-IQ4_XS + MTP, aggregate tok/s at 1/2/4 streams was
    148 / 187 / 203 (branch, -np 4). Radiance on the same card reached 222 / 339 / 427, so the hardware allows ~2x more.
    Find where llama.cpp's batched decode loses it (profile with rocprofv3 or the existing launch-count tooling) and
    whether it is fixable on the fork. Only matters for parallel agents: report the cost/benefit before building a fix.

## Constraints on the evidence

- Speed numbers are client-timed through an HTTP API where possible, so engines compare fairly; note when a number comes
  from a CLI instead.
- Each quality claim needs a check that would fail if quality dropped (recall, exact answers, executed code, KLD), not
  a read-through of outputs.
- Same card (R9700), same context sizes, same prompts for every arm. Run each speed test at least twice; report both.
- Record exact versions: rebuild commit, its pinned llama.cpp commit (527b67126edabbaec810786ef4ffa98046f6e7b0 in
  α1.1.1), our fork commit, model file SHA-256s.

## Deliverables

- `FINDINGS.md`: dated entries with the numbers, commands, and log paths; a short summary at the top answering A4 and,
  if done, B1/B2.
- Scripts used for each measurement, in `scripts/`, rerunnable.
- Raw logs and JSON results in `results/<date>-<what>/`.
- The site entry (see CLAUDE.md) once FINDINGS.md has results.

## Out of scope

- A native PHOTON implementation inside llama.cpp (no official weights to verify it against; weeks of work).
- Training PHOTON models from scratch.
- Radiance (tested and removed on 2026-12-07; see notes/background.md for its numbers).
