#!/usr/bin/env bash
# Start the BreakHis Workbench frontend (research use only; never deploy).
#   app/run_web.sh                dev server against the live API on http://127.0.0.1:8000
#   app/run_web.sh --mock         dev server with CONTRACT-shaped mock responses generated in the browser
#   app/run_web.sh --prod         production build, then serve it (live API)
#   app/run_web.sh --check        lint, typecheck, unit tests and production build
#   app/run_web.sh --e2e          Playwright end-to-end tests (mock mode, port 3100)
#   app/run_web.sh --screenshots  refresh app/web/screenshots (mock mode, port 3100)
set -euo pipefail

WEB=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/web
cd "$WEB"

if ! command -v pnpm >/dev/null; then
  echo "pnpm is required (corepack enable, or brew install pnpm)" >&2
  exit 1
fi
[[ -d node_modules ]] || pnpm install --frozen-lockfile

PORT=${WEB_PORT:-3000}
export NEXT_PUBLIC_API_BASE=${NEXT_PUBLIC_API_BASE:-http://127.0.0.1:8000}
if [[ $PORT != 3000 && ${1:-dev} != --mock ]]; then
  echo "note: the API's CORS allows only port 3000 (localhost or 127.0.0.1); live mode on port $PORT will be blocked" >&2
fi

case ${1:-dev} in
  dev) NEXT_PUBLIC_API_MODE=live exec pnpm exec next dev --port "$PORT" ;;
  --mock) NEXT_PUBLIC_API_MODE=mock exec pnpm exec next dev --port "$PORT" ;;
  --prod)
    NEXT_PUBLIC_API_MODE=live pnpm build
    exec pnpm exec next start --port "$PORT" ;;
  --check) pnpm lint && pnpm typecheck && pnpm test && pnpm build ;;
  --e2e) exec pnpm e2e ;;
  --screenshots) exec pnpm screenshots ;;
  *) echo "usage: app/run_web.sh [--mock|--prod|--check|--e2e|--screenshots]" >&2; exit 2 ;;
esac
