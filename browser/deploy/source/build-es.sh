#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Run with Emscripten 6.0.3 and a local clone of https://github.com/GAIA-UNIL/G2S.
set -euo pipefail
upstream=${1:?Pass the path to the G2S clone}
revision=f679a8ec079f73fac267aae911f150b4b48f1b09
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git -C "$upstream" archive "$revision" include src/DataImage.cpp src/es.cpp src/wasmOpenMpMicrotask.cpp | tar -xf - -C "$tmp"
cd "$tmp"
# Call the CLI kernel with files in the Wasm virtual filesystem.
sed -e '/#include "jobManager.hpp"/d' -e 's/int main(/int g2sEsProgramMain(/' src/es.cpp > es_probe.hpp
for path in include/DataImage.hpp include/jobReporting.hpp src/DataImage.cpp; do
    sed 's@/tmp/G2S@./scratch@g' "$path" > "$path.tmp"
    mv "$path.tmp" "$path"
done
cp "$here/es_bind.cpp" .
mkdir -p "$here/../dist"
flags=(-Iinclude -O3 -std=c++17 -ffp-contract=off -DG2S_BROWSER_BUILD=1 -Wno-vla-extension
       -sUSE_ZLIB=1 -sALLOW_MEMORY_GROWTH=1 -sENVIRONMENT=worker -sMODULARIZE=1 -sEXPORT_ES6=1
       -sEXPORT_NAME=createESModule -sINVOKE_RUN=0 -sEXIT_RUNTIME=0 -lembind -fwasm-exceptions)
em++ "${flags[@]}" es_bind.cpp src/DataImage.cpp -o "$here/../dist/es.mjs"
em++ "${flags[@]}" es_bind.cpp src/DataImage.cpp src/wasmOpenMpMicrotask.cpp \
    -sMALLOC=mimalloc -pthread -fopenmp -sPTHREAD_POOL_SIZE=8 -sPTHREAD_POOL_SIZE_STRICT=2 \
    -o "$here/../dist/es-mt.mjs"
