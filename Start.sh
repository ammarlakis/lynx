#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export LYNX_FACE=0 LYNX_VOTING=0
for flag in "$@"; do
  case "$flag" in
    --with-face) export LYNX_FACE=1 ;;
    --with-voting) export LYNX_VOTING=1 ;;
    *) echo "Usage: ./Start.sh [--with-face] [--with-voting]" >&2; exit 2 ;;
  esac
done
for tool in ffmpeg ffprobe uv; do
  command -v "$tool" >/dev/null || { echo "Install $tool first. See README.md." >&2; exit 1; }
done
if [[ ! -x .venv/bin/python ]]; then
  uv venv --python 3.14 .venv
fi
if [[ ! -f .venv/lynx-requirements || requirements/base.txt -nt .venv/lynx-requirements ]]; then
  uv pip install --python .venv/bin/python -r requirements/base.txt
  touch .venv/lynx-requirements
fi
.venv/bin/python -B -m scripts.fetch_models "$@"
if [[ $LYNX_VOTING == 1 && ! -f models/voters-v1.npz ]]; then
  uv pip install --python .venv/bin/python -r requirements/voting.txt
  .venv/bin/python -B -m scripts.train_voters
fi
echo "LYNX  ·  http://127.0.0.1:${LYNX_PORT:-8765}"
exec .venv/bin/python -B -m lynx.server
