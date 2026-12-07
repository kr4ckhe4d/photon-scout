# How PHOTON Rebuilt works (from its source)

Read 2026-12-07 at rebuild commit `8fa8263bdae02f34e769a116f3dbd8101c2b895d` (α1.1.1, 2026-12-07 22:42 +0900), clone in
`~/photon-work/rebuild`. Pinned llama.cpp `527b67126edabbaec810786ef4ffa98046f6e7b0` (upstream ggml-org, 2026-12-06
14:21 +0100, "Docker: use absolute paths for tools.sh (#33563)"), clone in `~/photon-work/llama.cpp`. File references
below are to `src/` in the rebuild.

## Short version

It is not the paper's architecture and not a trained hierarchy. The "PHOTON" mode runs the unchanged base model twice:

1. a **coarse session** over one input vector per chunk (default 64 tokens; the Inkling sample uses 512), where each
   vector is a weighted mean of that chunk's token embeddings, and
2. a **local session** over a handful of "prefix" vectors made from the coarse session's last hidden state, followed
   by the current chunk's exact tokens.

Everything older than the current chunk reaches the token being generated only through those 4-16 prefix vectors (plus
optional lexical copy-back of up to 32-64 archived tokens). The base model was never trained to read chunk-mean
embeddings as input, so long-document reading is expected to suffer, as the README's known issues say. Each generated
token is still one full forward pass of the base model, only over a short KV.

## Paper component → rebuild equivalent

The paper (`notes/photon-paper.pdf`, §3, Fig. 2) trains every part jointly from scratch, with a reconstruction loss
that makes the top-down states recover the bottom-up ones. The rebuild keeps the base model frozen and stands in for
each part:

| paper (trained) | rebuild |
|---|---|
| context chunker C_θ (learned map of a chunk of states to one summary) | softmax-weighted mean of the chunk's input embeddings + a low-rank delta (zero under native calibration) |
| autoregressive context encoder F_θ (its own Transformer over chunk summaries) | the base model itself, fed the summaries as input embeddings |
| context converter U_θ (parent state → R_l conditioning vectors) | `prefix` copies of the parent, scaled by gate, plus low-rank delta and bias |
| chunk-local causal decoder (trained to read the converter's vectors) | the base model itself, with a fresh short KV |
| two levels (C1 = C2 = 4) | one level, chunk 64 by default (512 in the Inkling sample) |
| reconstruction loss, RecGen | none; HierGen only (`recgen()` exists only for older Inkling manifests) |

## What the converter adds (`converter.py`, `bundle.py`, `PHOTON-FORMAT.md`)

- `.photon` = header + JSON manifest + the original GGUF byte for byte + a small sidecar GGUF (`photon_hiergen`
  architecture, all F32). A split GGUF is merged first (no requantising).
- Sidecar tensors (`hiergen_model.h:63-73`): `chunk_weights` [chunk], `chunk_down` [4·width → rank],
  `chunk_up` [rank → width], `converter_down` [width → rank], `converter_up` [rank → prefix·width],
  `converter_gate`/`converter_bias` [prefix × width], optional `salience` [width], `embedding_rms` scalar.
  Defaults: chunk 64, prefix 4, rank 16, 8 steps (`converter.py:322-326`). For Qwen4 (width 2048) that is ~0.6 MB.
- Before converting it runs `photon-core check-portable` (CPU, timeout 240 s) and stores its JSON in the manifest.

## What calibration trains

Two backends (`converter.py:240-253`):

- **Torch** (`calibrate.py`): AdamW over all sidecar tensors, cross-entropy of the frozen HF model's answer tokens with
  the hierarchy in the loop. Needs the model loadable in Transformers.
- **Native** (`calibrate_native.py`): coordinate search over **three scalars** (pooling slope across the chunk, prefix
  gain, prefix taper), scored by answer NLL through `photon-core calibrate-portable`. `chunk_down`, `chunk_up`,
  `converter_down`, `converter_up`, `converter_bias` stay **zero**. Keeps the baseline if validation NLL gets worse.

**Token-conditioned models must use native calibration** (`converter.py:242-244`). Qwen4 has `per_layer_token_embd`
(a per-layer token-identity table, `qwen4exp.embedding_length_per_layer_input` = 128), so it is token-conditioned: a
converted Qwen4 would be the base model plus 3 tuned scalars.

Default calibration data (`auto_corpus`, `converter.py:256-295`): 12 synthetic prompts "Inventory record: the active
package code is NNN. Item i: review complete. ... What is the active package code?", 8 train / 4 validation, sized to
just over one chunk. With calibration, `retrieval_tokens` defaults to **0** (`converter.py:228`), so the lexical
copy-back is off unless `--retrieval-tokens` is given.

The Inkling sample was not made this way: its sidecar is `inkling2_photon` architecture, chunk 512, prefix 16,
prompt tail 128, 112 training steps, retrieval 32, tool-context 768, active-turn 384 (`runtime/inkling-profile.json`),
trained by a pipeline that is not in the repo. So the sample is the best case; a fresh conversion gets much less.

## How inference runs (`hiergen()`, `hiergen_model.h:257-397`)

- `summarize()`: per chunk, RMS-normalised token embeddings (read from the GGUF on the CPU, dequantised row by row),
  softmax-weighted by position (`chunk_weights` + optional salience) and averaged, plus a low-rank delta of 4 pooled
  quarter-chunk means. One `width`-sized vector per chunk. No transformer pass, so "prefill" of archived text costs
  only embedding reads plus a coarse pass over length/chunk positions. This is why community prefill figures are so
  high (51K tok/s at 128K): the model never runs over the 128K tokens.
- Coarse session: the base model, fed those vectors through `llama_batch_ext_add_embd` (one position per chunk); its
  last hidden state (`result_norm`, or captured through the eval callback when `n_embd_out` differs) is the parent.
- `condition()`: parent → `prefix` vectors (`scale · (parent·gate + up(down(parent)) + bias)`).
- Local session: reset, then prefix vectors, then optional exact tool declaration / latest user request / latest
  tool call+result (Inkling chat-template tokens only: `<|message_user|>`, `<|message_tool|>`; for other models these
  lookups find nothing), then recalled archive records, then the current chunk's tokens. Its KV is bounded
  (~chunk + prefix + extras; `require(local_peak <= bound)`).
- Decode: each token is a normal `local.step(token)` on the base model. Every `chunk` tokens the coarse session steps
  once with the new chunk's summary and the local session is **reset and re-prefilled** (prefix + leftover tokens).
- No speculative decoding in HierGen mode, so MTP is unused. Sessions are new `llama_context`s per request
  (`n_batch` = min(limit, 256)).
- `reference: true` runs `full_context()`: plain llama.cpp decode over the whole prompt (with optional draft
  verification), same weights, same worker.
- A second hierarchy type, `RetrofitHierarchy` (`photon_retrofit.h`), is closer to the paper (two levels, the fine
  encoder runs the base model over raw embedding chunks, attention pooling), but it only accepts an
  `inkling2_photon_retrofit` sidecar and the converter never writes one. Not relevant to converting Qwen4.

## Architectures it claims to support

"Compatible GGUF text models": any decoder-only model the pinned llama.cpp loads, whose input width equals the
embedding width (`n_embd_inp == token_embd` width), and where either feeding the normalised embedding vector reproduces
token-ID logits (max error ≤ 0.05, relative L2 ≤ 0.005 over 8 tokens), or the model is token-conditioned and a latent
input measurably changes the logits (`check_portable`, `convert_unlock.cpp:1618-1686`). Inkling-specific code paths
(`inkling2_loop` normalisation, tool/turn framing) apply only to Inkling.

## Qwen4 (`qwen4exp`) against those assumptions

| Qwen4 feature | effect |
|---|---|
| arch `qwen4exp` | the pinned llama.cpp has `LLM_ARCH_QWEN4EXP`, so it should load. |
| `per_layer_token_embd` (IQ4_NL, 128 per layer) | token-conditioned path: embedding input won't match token input, so check-portable falls back to "does a latent change the logits?". Depends on what the pinned `qwen4exp` graph supplies as per-layer input for embedding batches. Forces native (3-scalar) calibration. |
| hyper-connections (4 × 2048 streams, `output_hc_*`, `hc_*`) | `n_embd_inp` should still be 2048; if `n_embd_out` ≠ 2048 the worker reads `result_norm` via the eval callback (`hidden_interface: backend-result`). check-portable reports which. |
| recurrent linear-attention layers (`ssm_*`, 3 of 4 layers; `full_attention_interval` 4) | fine for the coarse/local sessions (state resets with `llama_memory_clear`), but PHOTON's KV saving only applies to the 1-in-4 attention layers; the recurrent layers are fixed-size already. |
| MTP head (`blk.40.nextn.*`) | ignored; HierGen does not draft. Loses the fork's MTP speed-up (151 vs 116 tok/s short). |
| sparse indexer attention (`indexer.*`, ~2,051 positions/token) | irrelevant inside a short local session; but it means full-context Qwen4 already reads little history per token. |
| pinned `qwen4exp` graph, embedding input | `src/models/qwen4exp.cpp:1314-1330`: the per-layer table is an n-gram hash over the token and its predecessors; for an embedding batch (`ubatch->token` null) it substitutes `ple_image_token_id` (else EOS), as for an image. So latent inputs are accepted and get a fixed "image" identity, and the archive chunks in the coarse session look to the model like a run of image tokens. `result_norm` (`:581`) is the 2048-wide output of the hyper-connection head mixer, which `read_projected_hidden` needs (`ne[0] == width`). Prediction: check-portable passes as `token-conditioned` / `backend-result`; to be confirmed in Phase 1. |
| `general.architecture` check | `Weights(path, portable=true)` skips the Inkling-only shape checks; `token_embd.weight` width 2048 ≤ 16384 passes. |

## Expected speed for one stream (before measuring)

Per generated token: one base-model forward pass over a short KV, plus a re-prefill of ~prefix + chunk tokens every
chunk. On the R9700 Qwen4 decode is launch-bound (~900 launches/token), and our fork already reaches 151 tok/s at
short context vs 116-124 at 30-60K. So the ceiling for HierGen decode on Qwen4 is roughly the short-context rate
without MTP (upstream-style ~116, not 151), minus the chunk re-prefills: likely **no faster than the fork's current
full-context decode with MTP**. Prefill would be far faster, but only because the archive is never read.

## The JSON Lines interface (for Phase 2)

The public worker has it: `photon-core serve-internal <context> <threads> <cpu|cuda|gpu>`, bundle config on the first
stdin line (`photon.py chat` does this), then one JSON request per line with `prompt` (already rendered with the chat
template), `budget`, `reference` (true = full context, false = HierGen). Replies carry tokens, text and timings
(`prefill_seconds`, `first_seconds`, `decode_seconds`). The separate `runtime/` worker needs a non-public backend
build (`bin-unlock-parallel`) and is not needed.

## Devices

`load_model()` with `--device gpu` takes the first CUDA device, else the first GPU or iGPU llama.cpp lists. A HIP
build names devices `ROCm0`…, so use `--device gpu` with `HIP_VISIBLE_DEVICES=1`; for Vulkan set
`GGML_VK_VISIBLE_DEVICES` to the R9700 so it does not pick the 9070 XT or the iGPU. `build.py --vulkan` is Windows-only;
on Linux build llama.cpp with `-DGGML_VULKAN=ON` and pass its `--llama-lib` (the worker links `libllama`/`libggml`).
