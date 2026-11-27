#!/usr/bin/env bash
# macOS: double-click this file in Finder, or run ./Annotate.command
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -x .venv/bin/python ]]; then
    PY=.venv/bin/python
else
    PY="$(command -v python3)"
fi

exec "$PY" annotate.py "$@"
