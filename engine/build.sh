#!/usr/bin/env bash
# Build the patched engine in Docker with the host's CUDA 12.8 toolkit (read-only) and install it in bin/.
# Usage: [CUDA_HOME=/usr/local/cuda-12.8] [CUDA_ARCH=89] engine/build.sh [source-dir]
#   source-dir defaults to engine/src, cloned and patched if absent.
#   CUDA_ARCH is the GPU's compute capability without the dot, such as 89 for RTX 40; detected when not set.
set -euo pipefail
here="$(dirname "$(readlink -f "$0")")"
src="$(readlink -m "${1:-$here/src}")"
bin="$here/../bin"
cuda="${CUDA_HOME:-/usr/local/cuda-12.8}"
tag=v0.9.8-mr3-acemusic
commit=d6b1e19  # what the patch was made against
arch="${CUDA_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d .)}"
[ -x "$cuda/bin/nvcc" ] || { echo "no CUDA toolkit at $cuda; set CUDA_HOME" >&2; exit 1; }
if [ ! -d "$src" ]; then
  rm -rf "$src.tmp"
  git -c advice.detachedHead=false clone --depth 1 --branch "$tag" https://github.com/0xShug0/audio.cpp "$src.tmp"
  case "$(git -C "$src.tmp" rev-parse HEAD)" in
    "$commit"*) ;;
    *) echo "audio.cpp $tag is no longer commit $commit; not building it" >&2; exit 1 ;;
  esac
  git -C "$src.tmp" apply "$here/continuation.patch"
  mv "$src.tmp" "$src"
fi
docker build -t ace-flash-build - < "$here/Dockerfile"
docker run --rm --user "$(id -u):$(id -g)" -e CUDA_ARCH="$arch" \
  -v "$src:/src" -v "$cuda:/usr/local/cuda-12.8:ro" -w /src \
  ace-flash-build bash -euc '
  cmake -S . -B build/ace -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DCMAKE_EXE_LINKER_FLAGS="-static-libstdc++ -static-libgcc" -DENGINE_ENABLE_CUDA=ON -DENGINE_ENABLE_VULKAN=OFF \
    -DENGINE_ENABLE_NATIVE_CPU=OFF -DENGINE_BUILD_TESTS=OFF -DAUDIOCPP_VERSION=0.9.8-mr3-acemusic+continue \
    -DAUDIOCPP_DEPLOYMENT_BUILD=ON -DENGINE_ENABLE_LLAMAFILE=ON -DENGINE_ENABLE_CUDA_GRAPHS=ON \
    -DAUDIOCPP_MODEL_SET=custom -DAUDIOCPP_MODELS=ace_music
  cmake --build build/ace --parallel "$(nproc)" --target audiocpp_server'
mkdir -p "$bin"
install -m 755 "$src/build/ace/bin/audiocpp_server" "$bin/audiocpp_server"
cp -r "$src/model_specs" "$bin/"
cp -Ln "$cuda"/lib64/lib{cublas,cublasLt,cudart}.so.12 "$bin/"
echo "installed: $(readlink -f "$bin")/audiocpp_server"
