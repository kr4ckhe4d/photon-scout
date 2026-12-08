#!/bin/bash
# Run photon-bench.py jobs on the R9700 with the house rules: router stopped first and restarted on any exit,
# a MemAvailable watchdog (kill the bench and its worker under 3 GiB), output under <results-dir>.
#   scripts/phase2-run.sh <results-dir> <hip|vulkan> -- "<name>:<photon-bench args>" ["<name>:..." ...]
# e.g. scripts/phase2-run.sh results/x hip -- "speed-hip:speed --depths 8000 32000" "docqa-hip:docqa"
# Detach it: setsid nohup scripts/phase2-run.sh ... > /dev/null 2>&1 &   (its own log: <results-dir>/run.log)
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
DIR=$1; BACKEND=$2; shift 2; [ "${1:-}" = "--" ] && shift
SWITCH=$HOME/code/local-llm-benchmarks/switch-model.sh
W=$HOME/photon-work
mkdir -p "$DIR"
exec >> "$DIR/run.log" 2>&1
echo "== $(date -u +%FT%TZ) wrapper pid $$ backend=$BACKEND jobs: $*"

restore() { echo "== $(date -u +%FT%TZ) restoring router"; kill "${WD:-}" 2>/dev/null; "$SWITCH" router nothink; }
trap restore EXIT
"$SWITCH" stop

case $BACKEND in
    hip|ablate-hip) ENV=(--env HIP_VISIBLE_DEVICES=1) ;;  # ablate-hip: scripts/photon-ablate.patch build
    vulkan) ENV=(--env GGML_VK_VISIBLE_DEVICES=1) ;;
    *) echo "unknown backend $BACKEND"; exit 2 ;;
esac

for job in "$@"; do
    NAME=${job%%:*}; read -r -a ARGS <<< "${job#*:}"
    echo "== $(date -u +%FT%TZ) job $NAME: ${ARGS[*]}"
    "$W/photon-venv/bin/python" -I "$HERE/photon-bench.py" --bundle "$W/inkling/Inkling2-mini-unlock-PHOTON.photon" \
        --worker "$W/rebuild/.build/photon-probe-$BACKEND" --device gpu "${ENV[@]}" --out "$DIR/$NAME.jsonl" \
        "${ARGS[@]}" 2>> "$DIR/$NAME.progress.log" &
    PY=$!
    ( while kill -0 $PY 2>/dev/null; do
          a=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
          if (( a < 3145728 )); then echo "WATCHDOG: MemAvailable ${a} kB, killing bench"; pkill -9 -P $PY; kill -9 $PY; fi
          sleep 0.5
      done ) & WD=$!
    wait $PY; rc=$?
    kill $WD 2>/dev/null
    echo "== $(date -u +%FT%TZ) job $NAME exit $rc"
done
