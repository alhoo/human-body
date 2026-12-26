#!/bin/sh
# demo/hair_rods.c -> model/hair_rods.wasm. Any clang that knows wasm32 + wasm-ld.
cd "$(dirname "$0")/.." && LD=${WASM_LD:-$(ls "$HOME"/.rustup/toolchains/*/lib/rustlib/*/bin/gcc-ld/wasm-ld 2>/dev/null | head -1)} && ${CLANG:-/opt/homebrew/opt/llvm/bin/clang} --target=wasm32 -O3 -msimd128 -mbulk-memory -nostdlib -ffreestanding -c demo/hair_rods.c -o /tmp/hair_rods.$$.o && "$LD" /tmp/hair_rods.$$.o --no-entry --export-memory --initial-memory=4194304 --max-memory=134217728 -z stack-size=65536 -o model/hair_rods.wasm; code=$?; rm -f /tmp/hair_rods.$$.o; exit $code
