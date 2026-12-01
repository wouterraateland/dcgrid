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
  # Build machines without CMake (such as Vercel's): download a release into ../.cmake (ignored by
  # git). Not pip: managed Pythons refuse system-wide packages (PEP 668)
  CMAKE_VERSION=3.31.6
  if [ ! -x ../.cmake/bin/cmake ]; then
    case "$(uname -s)-$(uname -m)" in
      Linux-x86_64) CMAKE_PLATFORM=linux-x86_64 ;;
      Linux-aarch64) CMAKE_PLATFORM=linux-aarch64 ;;
      *) echo "Install CMake 3.21 or later" >&2; exit 1 ;;
    esac
    mkdir -p ../.cmake
    curl -fsSL "https://github.com/Kitware/CMake/releases/download/v$CMAKE_VERSION/cmake-$CMAKE_VERSION-$CMAKE_PLATFORM.tar.gz" |
      tar -xz -C ../.cmake --strip-components=1
  fi
  PATH="$PWD/../.cmake/bin:$PATH"
fi
emcmake cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
