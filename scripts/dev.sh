#!/usr/bin/env bash
# Start the worker and the API (which also serves frontend/dist). Ctrl-C stops both.
# Build the UI first:  (cd frontend && npm install && npm run build)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
HOST="${HOST:-127.0.0.1}"; PORT="${PORT:-8000}"
scripts/py -m refusal_lab.cli worker &
WORKER=$!
trap 'kill $WORKER 2>/dev/null || true' EXIT INT TERM
echo "UI + API on http://$HOST:$PORT"
scripts/py -m refusal_lab.cli api --host "$HOST" --port "$PORT"
