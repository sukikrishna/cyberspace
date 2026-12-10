#!/usr/bin/env bash
# Install Ollama (with CUDA libraries) in user space; no root needed.
# Usage: bash research/llm_agents/cluster/setup_ollama.sh [INSTALL_DIR]
set -euo pipefail
DIR=${1:-$HOME/.local/ollama}
VER=v0.40.21
mkdir -p "$DIR" && cd "$DIR"
curl -fL -o ollama.tar.zst "https://github.com/ollama/ollama/releases/download/$VER/ollama-linux-amd64.tar.zst"
if command -v unzstd >/dev/null 2>&1; then
  tar --use-compress-program=unzstd -xf ollama.tar.zst
else  # no zstd on the system: use Python
  python3 -m pip install --user -q zstandard
  python3 -c "
import zstandard, tarfile
with open('ollama.tar.zst','rb') as f:
    with tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(f), mode='r|') as t: t.extractall('.')
"
fi
rm -f ollama.tar.zst
ls lib/ollama | grep -q cuda && echo "Installed $VER with CUDA libraries in $DIR/bin/ollama"
