#!/bin/bash
# Build scripts/photon-probe-worker.cpp against each pinned llama.cpp build in ~/photon-work.
# Output: ~/photon-work/rebuild/.build/photon-probe-{cpu,vulkan,hip}
set -euo pipefail
W=${PHOTON_WORK:-$HOME/photon-work}
HERE=$(cd "$(dirname "$0")" && pwd)
L=$W/llama.cpp
for arm in cpu:build vulkan:build-vulkan hip:build-hip; do
    name=${arm%%:*}; dir=$L/${arm#*:}/bin
    [ -f "$dir/libllama.so" ] || { echo "skip $name: no $dir/libllama.so"; continue; }
    g++ -std=c++17 -O2 -I"$W/rebuild/src" -I"$L/include" -I"$L/ggml/include" -I"$L/vendor" \
        "$HERE/photon-probe-worker.cpp" -L"$dir" -Wl,--disable-new-dtags -Wl,-rpath,"$dir" \
        -lllama -lggml -lggml-base -o "$W/rebuild/.build/photon-probe-$name"
    echo "built $W/rebuild/.build/photon-probe-$name"
done
