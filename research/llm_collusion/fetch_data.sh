#!/usr/bin/env bash
# Fetch Lech Mazur's emergent_collusion auction logs (not redistributed in this repository).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data
if [ ! -d data/emergent_collusion ]; then
  git clone --depth 1 https://github.com/lechmazur/emergent_collusion data/emergent_collusion
fi
echo "logs: $(ls data/emergent_collusion/logs | wc -l) files"
