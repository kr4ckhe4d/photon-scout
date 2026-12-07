#!/bin/bash
# Phase 4.3: n-gram drafting vs MTP vs both on Qwen4-35B-A3B UD-Q6_K_XL, the router's preset (both cards, 128K, f16 KV,
# -ub 1024, -np 1, ctx-checkpoints 4), greedy. For each outer run, each arm gets a fresh server, then the agent replay
# (replay-run.py) and the 4 YASAKANI bench prompts (llama_bench_match.py, 512 tokens, thinking off).
# Router stopped first and restored on any exit; MemAvailable watchdog (3 GiB) on the server.
#   scripts/phase4-run.sh <results-dir> [runs] [arm ...]      arm = name, see ARGS below
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
DIR=$1; RUNS=${2:-2}; shift; shift || true
ARMS=("$@"); [ ${#ARMS[@]} -eq 0 ] && ARMS=(none mtp ngram-simple ngram-mod simple+mtp mod+mtp)
REPO=$HOME/code/local-llm-benchmarks
SWITCH=$REPO/switch-model.sh
BIN=${BIN:-$HOME/llama.cpp/build/bin}
M=$HOME/llama.cpp/models/Qwen4-35B-A3B/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf
PORT=8099
declare -A ARGS=(
  [none]=""
  [mtp]="--spec-type draft-mtp --spec-draft-n-max 2"
  [ngram-simple]="--spec-type ngram-simple"
  [ngram-mod]="--spec-type ngram-mod"
  [simple+mtp]="--spec-type ngram-simple,draft-mtp --spec-draft-n-max 2"
  [mod+mtp]="--spec-type ngram-mod,draft-mtp --spec-draft-n-max 2"
)
mkdir -p "$DIR"
exec >> "$DIR/run.log" 2>&1
echo "== $(date -u +%FT%TZ) wrapper pid $$ llama.cpp $(git -C "$HOME/llama.cpp" rev-parse --short HEAD) bin $BIN runs $RUNS arms ${ARMS[*]}"

SRV=""; WD=""
stop_server() {
    [ -n "$WD" ] && kill "$WD" 2>/dev/null; WD=""
    [ -n "$SRV" ] && kill "$SRV" 2>/dev/null && wait "$SRV" 2>/dev/null; SRV=""
}
restore() { echo "== $(date -u +%FT%TZ) restoring router"; stop_server; "$SWITCH" router nothink; }
trap restore EXIT
"$SWITCH" stop

for run in $(seq 1 "$RUNS"); do
  for arm in "${ARMS[@]}"; do
    for i in $(seq 60); do ss -ltn | grep -q ":$PORT " || break; timeout 1 tail -f /dev/null; done
    # shellcheck disable=SC2086
    LD_LIBRARY_PATH=$BIN "$BIN/llama-server" -m "$M" --load-mode dio --lazy-mode on -ot per_layer_token_embd=CPU \
        -ngl 99 --fit off -c 131072 -fa on -ctk f16 -ctv f16 -ub 1024 -b 2048 -np 1 --ctx-checkpoints 4 -lv 4 \
        ${ARGS[$arm]} --host 127.0.0.1 --port $PORT > "$DIR/server-$arm-run$run.log" 2>&1 &
    SRV=$!
    ( while kill -0 $SRV 2>/dev/null; do
          a=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
          if (( a < 3145728 )); then echo "WATCHDOG: MemAvailable ${a} kB, killing server"; kill -9 $SRV; fi
          timeout 0.5 tail -f /dev/null
      done ) & WD=$!
    up=0
    for i in $(seq 1 600); do
        curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null && { up=1; break; }
        kill -0 $SRV 2>/dev/null || break
        timeout 1 tail -f /dev/null
    done
    if [ $up = 0 ]; then echo "== $(date -u +%FT%TZ) arm $arm run $run: server failed"; stop_server; continue; fi
    echo "== $(date -u +%FT%TZ) arm $arm run $run: server ready (${ARGS[$arm]})"
    python3 -I "$HERE/replay-run.py" --host http://127.0.0.1:$PORT --replay "$DIR/replay.jsonl" \
        --out "$DIR/replay-results.jsonl" --label "$arm" --run "$run" > "$DIR/replay-$arm-run$run.log" 2>&1
    tail -1 "$DIR/replay-$arm-run$run.log"
    python3 -I "$REPO/benchmarks/yasakani/llama_bench_match.py" --host http://127.0.0.1:$PORT --model qwen4 --runs 1 \
        --json "$DIR/bench-$arm-run$run.json" > "$DIR/bench-$arm-run$run.log" 2>&1
    tail -1 "$DIR/bench-$arm-run$run.log"
    stop_server
  done
done
echo "== $(date -u +%FT%TZ) all done"
