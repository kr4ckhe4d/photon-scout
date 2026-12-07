#!/bin/bash
cd ~/photon-work
date -u > results/check-portable.time
/usr/bin/time -v rebuild/.build/photon-core check-portable qwen4/Qwen4-35B-A3B-UD-IQ4_XS.gguf > results/check-portable.json 2> results/check-portable.stderr &
W=$!
echo $W > results/check-portable.pid
while kill -0 $W 2>/dev/null; do
  m=$(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo)
  echo "$(date -u +%T) avail_gib=$m" >> results/check-portable.mem
  if [ "$m" -lt 3 ]; then pkill -P $W; kill $W; echo "WATCHDOG KILL avail=$m" >> results/check-portable.mem; fi
  sleep 2
done
wait $W; echo "exit=$?" >> results/check-portable.time; date -u >> results/check-portable.time
