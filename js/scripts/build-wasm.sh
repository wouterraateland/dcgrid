#!/bin/sh
# Builds build/dcgrid.mjs and build/dcgrid.wasm. Uses emcc from PATH, or installs the Emscripten SDK
# (the version CI uses) into ../.emsdk (ignored by git) on first use. Needs CMake.
set -e
EMSCRIPTEN_VERSION=7.0.1
cd "$(dirname "$0")/.."
if ! command -v emcc >/dev/null 2>&1; then
  if [ ! -f ../.emsdk/emsdk_env.sh ]; then
    git clone --depth 1 https://github.com/emscripten-core/emsdk.git ../.emsdk
    ../.emsdk/emsdk install $EMSCRIPTEN_VERSION
    ../.emsdk/emsdk activate $EMSCRIPTEN_VERSION
  fi
  . ../.emsdk/emsdk_env.sh >/dev/null 2>&1
fi
if ! command -v cmake >/dev/null 2>&1; then
  # Build machines without CMake (such as Vercel's): install it for this user with pip
  python3 -m pip install --user --quiet cmake
  PATH="$(python3 -m site --user-base)/bin:$PATH"
fi
emcmake cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
