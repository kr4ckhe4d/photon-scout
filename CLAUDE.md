# photon-scout

Research project: find out what Fujitsu's PHOTON hierarchical generation is worth on this hardware. Two tracks:

- **Track A, conversion:** can an existing model (Qwen4-35B-A3B first) be converted to PHOTON with the community rebuild,
  and is the converted model fast enough and good enough to matter here?
- **Track B, learnings:** carry the ideas that need no new weights into the llama.cpp fork: more tokens per GPU pass
  (n-gram drafting stacked on MTP) and multi-stream decode scaling.

Read `REQUIREMENTS.md` for the questions and the evidence each answer needs, `PLAN.md` for the phases and gates,
`notes/background.md` for everything learned in the scoping session (2026-12-07), and `notes/photon-paper.txt` for the
paper. Record results in `FINDINGS.md` (one dated entry per result, numbers with the command or log that produced them).

## Hard rules (from the user's standing instructions)

- **One model at a time on the GPUs.** Stop the router first (`~/code/local-llm-benchmarks/switch-model.sh stop`) and
  restart it after (`switch-model.sh router nothink`), with an EXIT trap so a crash restarts it too. Never load a model
  the task did not ask for.
- **Inkling models load only with the user's go-ahead** in the session (PLAN.md marks the steps that need it).
- **Detach long runs:** `setsid nohup ... &`, record the PID, wait on that PID with `kill -0`. Never `pgrep -f`/`pkill -f`
  a pattern that also matches your own shell (it killed a session's shell on 2026-12-07). Foreground `sleep` is blocked
  in Claude Code: use a background waiter.
- **RAM:** this PC has 30 GB. Big loads have frozen it: run a MemAvailable watchdog (kill the server under 3 GiB) during
  any load, and use `--load-mode dio --lazy-mode on -ot per_layer_token_embd=CPU` for Qwen4 as the existing scripts do.
- **Downloads:** verify every model file against the publisher's SHA-256 (`x-linked-etag` header on Hugging Face). A
  parallel ranged curl download produced a silently corrupt 42.7 GB file on 2026-12-07.
- Times in AWST (UTC+8); logs print UTC.
- Commit only when the user asks. No `Co-Authored-By` or any Claude attribution in commit messages.
- Never `git checkout` anything under `~/llama.cpp/models` (a symlink to /mnt/fast/models).
- The rebuild's licence is noncommercial, no-fee: personal research use only; do not redistribute converted models.

## Machines

- **This PC (CachyOS):** R9700 32 GB = `HIP_VISIBLE_DEVICES=1` (device 0 is the 9070 XT 16 GB). ROCm pinned at 7.2.4.
  `/` has ~489 GB free, `/mnt/fast` ~31 GB. Put big downloads and merged GGUFs on `/`, e.g. `~/photon-work/`.
- **ubuntulocal:** `ssh ubuntulocal` (10.10.10.2), 5950X, 60 GB RAM, Arc B580, passwordless sudo. Usually asleep:
  `wakeonlan -i 10.10.10.255 04:42:1a:08:36:4a`, then retry ssh for ~1 min (it refuses logins while booting). Use it for
  CPU-heavy steps that need more than ~25 GB of RAM (check-portable, calibration).

## Existing tools (in ~/code/local-llm-benchmarks)

| tool | use |
|---|---|
| `switch-model.sh stop` / `router nothink` | free the GPUs / restore the router on :8090 |
| `benchmarks/needle-test.py --host URL --depth N` | long-context recall |
| `benchmarks/chat-kld.py run/cmp` | drift vs a reference model on 32 chat prompts (llama-server only) |
| `benchmarks/code-quality-test.py --host URL --label L` | 7 coding tasks / 50 executed checks |
| `benchmarks/qwen4-decode/longkld.sh` | long-context KLD |
| `benchmarks/qwen4-decode/depth.sh` | decode speed by context depth |
| `qwen4-llama-decode.md` | the fork's decode work log (steps 1-22); read before touching llama.cpp |

llama.cpp: fork `kr4ckhe4d/llama.cpp`, checkout `~/llama.cpp` on branch `router` (the daily server), build in
`~/llama.cpp/build/bin`. Worktree `~/llama.cpp-q4dec` = branch `qwen4-decode`. Clean upstream build:
`/mnt/fast/q8-ab/upstream/build/bin`. Do new llama.cpp work on a new branch in a new worktree, never on `router`.

Models: `~/llama.cpp/models/Qwen4-35B-A3B/{Q8_0,UD-Q6_K_XL,UD-IQ4_XS}` (split GGUFs), `~/llama.cpp/models/Inkling-2-Mini/`.

## Website

This is a research repo: when it has results, add it to `PROJECTS` in `~/code/local-llm-benchmarks/site/build.py`
(root, GitHub repo, branch, write-ups vs raw files), build, deploy with `site/deploy.sh`, and screenshot the page
(raw address http://140.238.207.12:6699/). FINDINGS.md and write-ups go on the site; session notes do not.
