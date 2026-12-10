#!/usr/bin/env bash
# Pydantic models -> OpenAPI -> TypeScript. The Pydantic schemas are the single source of truth.
# Re-run after changing anything in src/refusal_lab/schemas or src/refusal_lab/api. A test fails if
# frontend/openapi.json is stale.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
scripts/py -m refusal_lab.cli openapi --out frontend/openapi.json
(cd frontend && npm run --silent gen:types)
echo "updated frontend/openapi.json and frontend/src/api/schema.d.ts"
