#!/usr/bin/env bash
# One-time setup: Python 3.10 environment + the upstream OWAD code at a fixed commit.
#
#   ./setup.sh
#
# Needs git and uv (https://docs.astral.sh/uv/). Upstream is never modified: the
# PyYAML incompatibility is handled in src/owadrepro/compat.py.
set -euo pipefail
cd "$(dirname "$0")"

UPSTREAM=https://github.com/dongtsi/OWAD.git
COMMIT=b05b4f52f9f13e03862f5fc7233c0bfd923dd175  # full SHA, not a short prefix

if [ ! -e third_party/OWAD ]; then
  mkdir -p third_party
  git clone "$UPSTREAM" third_party/OWAD
  git -C third_party/OWAD checkout --quiet "$COMMIT"
fi
HEAD_NOW=$(git -C third_party/OWAD rev-parse HEAD)
if [ "$HEAD_NOW" != "$COMMIT" ]; then
  echo "third_party/OWAD is at $HEAD_NOW, expected $COMMIT: run 'git -C third_party/OWAD checkout $COMMIT'" >&2
  exit 1
fi
echo "upstream OWAD at $HEAD_NOW (https://github.com/dongtsi/OWAD)"

[ -d .venv ] || uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements.txt
echo "ready: run ./run_all.sh"
