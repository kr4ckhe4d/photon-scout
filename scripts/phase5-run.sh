#!/bin/bash
# Phase 5: multi-stream decode scaling of Qwen4-35B-A3B UD-IQ4_XS on the R9700 alone (HIP_VISIBLE_DEVICES=1), router
# build. Router stopped first and restored on any exit; MemAvailable watchdog (3 GiB) on every model process.
#   scripts/phase5-run.sh <results-dir> [parts]      parts: any of streams batched ktrace-batched ktrace-server
#   streams         5.1: llama-server -np 4, arms mtp (n-max 2) and none; streams-bench.py 1/2/4 streams, 2 runs
#   batched         llama-batched-bench tg scaling at 1/2/4/8 sequences (no MTP, no server)
#   ktrace-batched  5.2: kernel trace of batched-bench at 1 and 4 sequences, ntg 32 and 288 (difference = 256 steps)
#   ktrace-server   5.2: kernel trace of llama-server + MTP during one 1-stream and one 4-stream bench pass
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
DIR=$1; shift
PARTS=("$@"); [ ${#PARTS[@]} -eq 0 ] && PARTS=(streams batched ktrace-batched ktrace-server)
REPO=$HOME/code/local-llm-benchmarks
SWITCH=$REPO/switch-model.sh
BIN=${BIN:-$HOME/llama.cpp/build/bin}
KT=$REPO/benchmarks/qwen4-decode/libktrace.so
M=$HOME/llama.cpp/models/Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
PORT=8099
COMMON=(-m "$M" -lm dio -lzm on -ngl 99 -ot per_layer_token_embd=CPU -fa on -ctk f16 -ctv f16)
export HIP_VISIBLE_DEVICES=1
mkdir -p "$DIR"
exec >> "$DIR/run.log" 2>&1
echo "== $(date -u +%FT%TZ) wrapper pid $$ llama.cpp $(git -C "$HOME/llama.cpp" rev-parse --short HEAD) parts ${PARTS[*]}"

PID=""; WD=""
watch() {  # watchdog on $PID
    ( while kill -0 "$PID" 2>/dev/null; do
          a=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
          if (( a < 3145728 )); then echo "WATCHDOG: MemAvailable ${a} kB, killing $PID"; kill -9 "$PID"; fi
          timeout 0.5 tail -f /dev/null
      done ) & WD=$!
}
stop_proc() {
    [ -n "$PID" ] && kill "$PID" 2>/dev/null && wait "$PID" 2>/dev/null; PID=""
    [ -n "$WD" ] && kill "$WD" 2>/dev/null; WD=""
}
restore() { echo "== $(date -u +%FT%TZ) restoring router"; stop_proc; "$SWITCH" router nothink; }
trap restore EXIT
"$SWITCH" stop

server() {  # server <log> <extra args...>; sets PID, returns 1 if it never became healthy
    local log=$1; shift
    for i in $(seq 60); do ss -ltn | grep -q ":$PORT " || break; timeout 1 tail -f /dev/null; done
    "$BIN/llama-server" "${COMMON[@]}" -c 32768 -ub 512 -b 2048 -np 4 "$@" \
        --host 127.0.0.1 --port $PORT > "$log" 2>&1 &
    PID=$!; watch
    for i in $(seq 1 600); do
        curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null && return 0
        kill -0 $PID 2>/dev/null || return 1
        timeout 1 tail -f /dev/null
    done
    return 1
}
run_fg() {  # run_fg <log> <cmd...>: run under the watchdog in the background and wait for it
    local log=$1; shift
    "$@" > "$log" 2>&1 &
    PID=$!; watch; wait "$PID"; echo "   exit $?"; PID=""; kill "$WD" 2>/dev/null; WD=""
}
declare -A SPEC=([mtp]="--spec-type draft-mtp --spec-draft-n-max 2" [none]="")

for part in "${PARTS[@]}"; do
  echo "== $(date -u +%FT%TZ) part $part"
  case $part in
    streams)
      for arm in mtp none; do
        # shellcheck disable=SC2086
        if ! server "$DIR/server-streams-$arm.log" ${SPEC[$arm]}; then echo "server failed ($arm)"; stop_proc; continue; fi
        python3 -I "$HERE/streams-bench.py" --host http://127.0.0.1:$PORT --streams 1 2 4 --runs 2 \
            --out "$DIR/streams.jsonl" --label "$arm" 2>&1 | tee -a "$DIR/streams.log" | grep -v '^$'
        stop_proc
      done ;;
    batched)
      run_fg "$DIR/batched-bench.log" "$BIN/llama-batched-bench" "${COMMON[@]}" -c 16384 -b 2048 -ub 512 \
          -npp 64 -ntg 256 -npl 1,2,4,8
      grep -E '^\|' "$DIR/batched-bench.log" ;;
    ktrace-batched)
      for npl in 1 4; do
        for ntg in 32 288; do
          LD_PRELOAD="/opt/rocm/lib/libamdhip64.so $KT" run_fg "$DIR/ktrace-batched-npl$npl-ntg$ntg.log" \
              "$BIN/llama-batched-bench" "${COMMON[@]}" -c 16384 -b 2048 -ub 512 -npp 64 -ntg $ntg -npl $npl
          grep -E '^== ktrace|^\|' "$DIR/ktrace-batched-npl$npl-ntg$ntg.log" | tail -2
        done
      done ;;
    ktrace-server)
      for n in 1 4; do
        export LD_PRELOAD="/opt/rocm/lib/libamdhip64.so $KT"
        if ! server "$DIR/ktrace-server-s$n.log" ${SPEC[mtp]}; then unset LD_PRELOAD; echo "server failed"; stop_proc; continue; fi
        unset LD_PRELOAD
        python3 -I "$HERE/streams-bench.py" --host http://127.0.0.1:$PORT --streams $n --runs 1 \
            --out "$DIR/ktrace-server.jsonl" --label "ktrace-s$n" 2>&1 | grep -v '^$'
        stop_proc   # SIGTERM: llama-server exits normally, so ktrace prints its totals
        grep '^== ktrace' "$DIR/ktrace-server-s$n.log"
      done ;;
  esac
done
echo "== $(date -u +%FT%TZ) all done"
