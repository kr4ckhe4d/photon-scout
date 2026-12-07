#!/bin/bash
# Phase 2.4: serve the bundle's base.gguf with our llama.cpp (router build) on the R9700 and run llama-arm.py jobs.
# Router stopped first and restarted on any exit; MemAvailable watchdog on the server.
#   scripts/phase2-llama-arm.sh <results-dir> -- "<name>:<llama-arm args>" ...
# Server flags follow the router's inkling-2-mini-q8-128k preset (ctx 131072, -ub 512, flash attention, ROCm1),
# with one slot and the GGUF from the .photon cache, so the weights are byte-identical to the PHOTON arms.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
DIR=$1; shift; [ "${1:-}" = "--" ] && shift
SWITCH=$HOME/code/local-llm-benchmarks/switch-model.sh
W=$HOME/photon-work
GGUF=$(ls "$W"/inkling/cache/*/base.gguf | head -1)
BIN=$HOME/llama.cpp/build/bin
PORT=8099
mkdir -p "$DIR"
exec >> "$DIR/run-llama.log" 2>&1
echo "== $(date -u +%FT%TZ) wrapper pid $$ gguf=$GGUF llama.cpp $(git -C "$HOME/llama.cpp" rev-parse --short HEAD) jobs: $*"

restore() {
    echo "== $(date -u +%FT%TZ) stopping server, restoring router"
    kill "${WD:-}" 2>/dev/null; [ -n "${SRV:-}" ] && kill "$SRV" 2>/dev/null && wait "$SRV" 2>/dev/null
    "$SWITCH" router nothink
}
trap restore EXIT
"$SWITCH" stop

"$BIN/llama-server" -m "$GGUF" --device ROCm1 -ngl 99 -fa on -c 131072 -ub 512 -np 1 --no-warmup \
    --host 127.0.0.1 --port $PORT > "$DIR/llama-server.log" 2>&1 &
SRV=$!
echo "server pid $SRV"
( while kill -0 $SRV 2>/dev/null; do
      a=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
      if (( a < 3145728 )); then echo "WATCHDOG: MemAvailable ${a} kB, killing server"; kill -9 $SRV; fi
      sleep 0.5
  done ) & WD=$!
for i in $(seq 1 300); do
    curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null && break
    kill -0 $SRV 2>/dev/null || { echo "server died"; exit 1; }
    timeout 1 tail -f /dev/null
done
echo "== $(date -u +%FT%TZ) server ready"

for job in "$@"; do
    NAME=${job%%:*}; read -r -a ARGS <<< "${job#*:}"
    echo "== $(date -u +%FT%TZ) job $NAME: ${ARGS[*]}"
    "$W/photon-venv/bin/python" -I "$HERE/llama-arm.py" --host http://127.0.0.1:$PORT --gguf "$GGUF" \
        --out "$DIR/$NAME.jsonl" "${ARGS[@]}" 2>> "$DIR/$NAME.progress.log"
    echo "== $(date -u +%FT%TZ) job $NAME exit $?"
done
