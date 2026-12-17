#!/usr/bin/env bash
# Set everything up: patched engine, model weights and the MCP server's Python packages. Safe to run again.
# Usage: ./build.sh            (CUDA_HOME and CUDA_ARCH are passed on; see engine/build.sh)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

weights=ace-music-v1-flash-q8_0.gguf
revision=61ee69f3f79198fad2618a53cb94059f6c5697f7  # pinned; the checksum is in models/
url="https://huggingface.co/audio-cpp/ACE-Music-V1-Flash-GGUF/resolve/$revision/$weights"

for tool in docker git curl ffmpeg python3; do
  command -v "$tool" >/dev/null || { echo "please install $tool first" >&2; exit 1; }
done

echo "== engine"
engine/build.sh

echo "== weights (6.8 GB; by downloading them you accept models/LICENSE)"
verify() { (cd models && sha256sum --status -c "$weights.sha256"); }
if [ -f "models/$weights" ] && verify; then
  echo "already downloaded"
else
  curl -fL -C - -o "models/$weights.part" "$url"
  mv "models/$weights.part" "models/$weights"
  verify || { echo "checksum mismatch: delete models/$weights and run this again" >&2; exit 1; }
  echo "downloaded and verified"
fi

echo "== MCP server packages"
python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt

echo "done. Try: ./ace.py gen example.txt"
