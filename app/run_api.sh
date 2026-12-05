#!/usr/bin/env bash
# Start the private BreakHis research API on http://127.0.0.1:8000 (research use only; never deploy).
#   app/run_api.sh            run the server (creates app/api/.venv on first use)
#   app/run_api.sh --setup    only create/refresh the virtual environment
#   app/run_api.sh --test     run the unit tests
set -euo pipefail

API=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/api
VENV=$API/.venv
export PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1

setup() {
  if ! command -v uv >/dev/null; then echo "uv is required (brew install uv)" >&2; exit 1; fi
  [[ -x $VENV/bin/python ]] || uv venv "$VENV" --python 3.11
  UV_LINK_MODE=clone uv pip install --python "$VENV/bin/python" -r "$API/requirements.txt"
}

case ${1:-run} in
  --setup) setup ;;
  --test) [[ -x $VENV/bin/uvicorn ]] || setup; cd "$API" && "$VENV/bin/python" -m pytest -q ;;
  run)
    [[ -x $VENV/bin/uvicorn ]] || setup
    exec "$VENV/bin/uvicorn" breakhis_api.main:build_default_app --factory --app-dir "$API" \
      --host 127.0.0.1 --port "${APP_PORT:-8000}" --workers 1 ;;
  *) echo "usage: app/run_api.sh [--setup|--test]" >&2; exit 2 ;;
esac
