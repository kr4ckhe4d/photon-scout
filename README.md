# photon-scout

Is Fujitsu's **PHOTON** hierarchical generation worth anything on one desktop GPU? This project tests it through the
community rebuild ([PHOTON Rebuilt](https://github.com/kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver)), which retrofits
PHOTON onto existing GGUF models in llama.cpp. The hardware is one AMD Radeon AI PRO R9700 (32 GB, RDNA4, ROCm 7.2).
Alongside it, two cheaper ideas for the local llama.cpp fork were tested, neither needing new weights: n-gram drafting
stacked on MTP, and multi-stream decode for Qwen4-35B-A3B.

**Short answer: PHOTON is fast but doesn't read.** On the rebuild's own sample model it gets the first token 150×
sooner at 128K, but answers 5 of 10 questions about a long document where full context answers 10. An ablation shows
every correct answer is prompt text copied back by keyword match; the PHOTON summaries contribute nothing. Neither
llama.cpp idea is a cheap win either. Every number is in [FINDINGS.md](FINDINGS.md), with the command and log behind
it.

![PHOTON Rebuilt on one R9700: document Q&A and decode speed](media/tweet-photon.png)

## Answers

| question | answer | headline numbers |
|---|---|---|
| **A1.** Does the rebuild accept Qwen4-35B-A3B? | yes | `check-portable` passes (token-conditioned / backend-result) |
| **A2.** Is PHOTON mode worth anything on a model it supports? | no | doc Q&A 5/10 vs 10/10; decode 0.99–1.08× llama.cpp below 64K, 1.42× at 128K |
| **A4.** Is PHOTON useful here (coding agents, 10–60K, one R9700)? | no | Track A stopped at Gate A2; Qwen4 conversion skipped |
| **B1.** Does n-gram drafting stack with MTP? | no gain | 117.2 vs 117.3 tok/s on 40 real agent requests |
| **B2.** Why don't 4 streams scale? | fused kernels stop at 3 tokens a pass | 828 → 1,813 kernel launches per step; fix estimated, not built |

## How PHOTON Rebuilt answers a long prompt

The rebuild does not have the paper's trained hierarchy. It runs the frozen base model in two sessions:

- **Coarse session:** sees one vector per 512-token chunk of older text.
- **Local session:** sees 16 "prefix" vectors made from the coarse session's output, then a keyword-matched copy of
  exact archive tokens, then the recent text.

The ablation switched each path off in turn:

```mermaid
flowchart LR
    P["long prompt<br/>~51K tokens"] --> A["older text<br/>(archived in 512-token chunks)"]
    P --> R["recent tail + question"]
    A --> C["coarse session<br/>one pooled vector per chunk"]
    C --> S["condition():<br/>16 prefix vectors"]
    A --> K["keyword copy-back<br/>exact archive tokens"]
    S -->|"summary path<br/>zeroed: 6/10"| L["local session<br/>(frozen base model)"]
    K -->|"copy-back path<br/>switched off: 0/10"| L
    R --> L
    L --> O["answer<br/>as shipped: 5/10<br/>full context: 10/10"]

    classDef dead fill:#fde2e2,stroke:#ec4647,color:#1a1a1a
    classDef live fill:#dcebfc,stroke:#257de0,color:#1a1a1a
    class S dead
    class K live
```

| PHOTON variant (doc Q&A, 10 questions) | correct |
|---|---:|
| as shipped | 5/10 |
| summaries zeroed, copy-back on | **6/10** |
| copy-back off, summaries on | 0/10 |
| both off | 0/10 |
| full context, same weights (llama.cpp) | 10/10 |

**What the ablation shows:**
- **The summaries carry nothing.** A frozen model cannot read summary vectors it was never trained on; zeroing them
  even gained one answer.
- **Needles are a false comfort.** They pass (20/20 at 8K–128K) because a needle is exactly the kind of distinctive
  phrase copy-back finds.
- **Misses are confident fabrications**, not "I don't know": "22.9 tok/s", "PPL 0.0252".
- **The same result was found independently** by [@eiho_tsukuyomi](https://x.com/eiho_tsukuyomi) on Qwen2.5-0.5B.

**Speed.** Mean of 2 runs on the R9700 at 128K, with the same `base.gguf` in each arm:

| | PHOTON | rebuild, full context | llama.cpp |
|---|---:|---:|---:|
| time to first token | 1.2 s | 647 s | 187 s |
| decode tok/s | 65.9 | 20.2 | 46.6 |

PHOTON's decode stays flat at ~66 tok/s at every depth. llama.cpp starts level with it (66.9 at 8K) and falls with
depth, so the decode gain is only real beyond 64K. The rebuild's own full-context mode is a weak baseline (n_batch
256): compare against llama.cpp.

## n-gram drafting on top of MTP (B1)

`--spec-type ngram-…,draft-mtp` is a **fallback chain**, not a stack. Every step, the n-gram drafter tries first,
whatever order the list is in. Only if it finds no match does MTP draft its usual 2 tokens.

```mermaid
flowchart LR
    T["next decode step"] --> N{"n-gram match<br/>in the context?"}
    N -->|"yes (~3% of agent steps)"| G["n-gram draft<br/>up to 48–64 tokens<br/>~22% accepted"]
    N -->|no| M["MTP draft<br/>2 tokens<br/>~72% accepted"]
    G --> V["one verify pass<br/>of the target model"]
    M --> V
    V --> T
```

Replayed on 40 real Qwen4 agent requests from pi sessions (9–56K context), greedy, router preset:

| arm | agent replay tok/s | bench prompts tok/s |
|---|---:|---:|
| no drafting | 86.0 | 95.5 |
| **MTP n-max 2 (router today)** | **117.3** | **128.8** |
| ngram-simple + MTP | 113.4 | 129.1 |
| ngram-mod + MTP | 117.2 | 129.4 |

**Why it doesn't help:**
- **Agents rarely re-type their context.** They make small edits, short reads and brief thinking, so n-gram matches
  are rare.
- **Long drafts are expensive when wrong.** A 45-token draft that is mostly rejected costs more to verify than it
  saves.

The router keeps `draft-mtp`, n-max 2.

## Multi-stream decode (B2)

The fork's decode work fused each Qwen4 layer into a few custom kernels: hyper-connection mix, MoE, shared-expert
gate. They are sized for **1–3 tokens per pass**, which is one stream plus 2 MTP drafts. With more streams, every
pass is larger and the layers fall back to stock kernels.

```mermaid
flowchart TB
    subgraph one ["1 stream + MTP"]
        A1["1 token + 2 drafts<br/>= 3 tokens a pass"] --> F["fused kernels<br/>(HC_MIX_MAX_T = 3)<br/>828 launches, 7.2 ms GPU per step"]
    end
    subgraph four ["4 streams"]
        A4["4 tokens a pass<br/>(12 with MTP)"] --> X["generic kernels<br/>+ separate activation quantize<br/>1,813 launches, 12.9 ms GPU per step"]
    end
    F --> R1["154 tok/s"]
    X --> R4["220 tok/s total<br/>(230 without MTP)"]
```

| streams | server + MTP | server, no MTP | batched-bench, no server |
|---|---:|---:|---:|
| 1 | 154 | 114 | 113 |
| 2 | 192 | 177 | 183 |
| 4 | 220 | 230 | 250 |

**What a fix would involve:**
- **The work:** template the fused kernels on up to 12 tokens. The estimate is +30–40% at 4 streams for 2–4 days of
  kernel work; it is not built (PLAN 5.3).
- **A no-code option:** run the router with `parallel = 2` and `--kv-unified` (PLAN 5.4, untested).
- **What can't be fixed:** each stream's linear-attention state costs 3.2× at 4 streams.

## How the project ran

```mermaid
flowchart TD
    P0["Phase 0<br/>build the rebuild<br/>CPU / Vulkan / HIP"] --> P1["Phase 1 · Gate A1<br/>check-portable on Qwen4"]
    P1 -->|pass| P2["Phase 2 · Gate A2<br/>Inkling2-mini sample:<br/>speed, needles, doc Q&A,<br/>llama.cpp arm, ablation"]
    P2 -->|"5/10 doc Q&A:<br/>stop Track A"| P3["Phase 3: convert Qwen4<br/>(skipped)"]
    P2 --> P4["Phase 4 · Gate B1<br/>n-gram + MTP on<br/>40 agent replays"]
    P4 -->|"no gain:<br/>router unchanged"| P5["Phase 5 · Gate B2<br/>1/2/4 streams,<br/>kernel trace"]
    P5 -->|"cause found,<br/>fix not built"| P6["Phase 6<br/>write-up, site"]

    classDef skip fill:#f2f2f2,stroke:#9c9c9c,color:#5f5f5f,stroke-dasharray: 4 3
    class P3 skip
```

## Repository

| path | what |
|---|---|
| [FINDINGS.md](FINDINGS.md) | dated entries, newest first: every number with its command and log |
| [REQUIREMENTS.md](REQUIREMENTS.md) | the questions and the evidence each answer needed |
| [PLAN.md](PLAN.md) | phases and gates as run; open todos are unchecked |
| [notes/rebuild-design.md](notes/rebuild-design.md) | how the rebuild works, with source line references, and Qwen4 compatibility |
| [notes/background.md](notes/background.md) | the scoping notes: the paper, prior baselines |
| `scripts/` | every measurement, rerunnable (see below) |
| `results/<date>-<phase>/` | raw JSONL results and logs; large worker logs are `.xz` |
| `media/` | the summary image and the script that draws it |

| script | used for |
|---|---|
| `photon-probe-worker.cpp`, `build-probe-worker.sh` | the rebuild's worker with full-context mode exposed (`offline_probe`) |
| `photon-bench.py`, `phase2-run.sh` | PHOTON vs full context: speed, needles, doc Q&A (`--modes` to pick) |
| `llama-arm.py`, `phase2-llama-arm.sh` | the same tests against llama-server on the same weights |
| `photon-ablate.patch` | `PHOTON_ABLATE_RETRIEVAL` / `PHOTON_ABLATE_SUMMARY` switches for the ablation |
| `replay-build.py`, `replay-run.py`, `phase4-run.sh`, `phase4-summary.py` | agent-request replay and the n-gram/MTP arms |
| `streams-bench.py`, `phase5-run.sh`, `phase5-kernels.py` | multi-stream scaling and the per-kernel trace |

**What's not in the repo:**
- **The replay set** (`results/**/replay.jsonl`): it holds private agent-session content, so it is git-ignored.
  `scripts/replay-build.py` rebuilds it from local pi sessions.
- **Model files:** none are included. The rebuild's licence is noncommercial and no-fee, and its converted models are
  not redistributed here.

**Versions:**
- PHOTON Rebuilt commit `8fa8263`, with its pinned llama.cpp `527b671`.
- The llama.cpp fork (`router` branch): `aeae5dd73`.
- Sample: [Kiyo1130/Inkling2-mini-unlock-PHOTON](https://huggingface.co/Kiyo1130/Inkling2-mini-unlock-PHOTON) at
  `c305031e`, SHA-256 verified.

Results are also on the research site: http://140.238.207.12:6699/photon
