#!/usr/bin/env bash
# Start the BreakHis research app: API on http://127.0.0.1:8000, web app on http://localhost:3000.
# Waits until the model is loaded, opens the browser, and stops both servers on Ctrl+C. Run app/setup.sh first.
#   app/start.sh                 start (GPU when there is one: CUDA, then Apple silicon; otherwise CPU)
#   app/start.sh --no-browser    start without opening a browser
#   APP_DEVICE=cpu app/start.sh  force the CPU
# Research use only. Not a medical device.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY=$ROOT/app/api/.venv/bin/python
LOGS=$ROOT/.local/app-logs
API_URL=http://127.0.0.1:8000
WEB_URL=http://localhost:3000
MODEL_LOAD_TIMEOUT_S=900
WEB_TIMEOUT_S=300
POLL_S=2
OPEN_BROWSER=1

fail() { echo "start: $*" >&2; exit 1; }

case ${1:-} in
  "") ;;
  --no-browser) OPEN_BROWSER=0 ;;
  -h|--help) sed -n '2,7p' "$0" | cut -c3-; exit 0 ;;
  *) fail "unknown option $1 (see app/start.sh --help)" ;;
esac

[[ -x $PY && -d $ROOT/app/web/node_modules ]] || fail "run app/setup.sh first"
port_in_use() { (: >"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
for port in 8000 3000; do
  port_in_use "$port" && fail "port $port is already in use (is the app already running?). Stop that program and try again."
done

mkdir -p "$LOGS"
set -m  # each server runs in its own process group, so stopping one also stops its child processes
"$ROOT/app/run_api.sh" >"$LOGS/api.log" 2>&1 &
API_PID=$!
"$ROOT/app/run_web.sh" >"$LOGS/web.log" 2>&1 &
WEB_PID=$!

stop() {
  kill -TERM -- "-$API_PID" "-$WEB_PID" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap stop EXIT
trap 'echo; echo "Stopping."; exit 130' INT TERM

running() { kill -0 "$API_PID" 2>/dev/null && kill -0 "$WEB_PID" 2>/dev/null; }
show_log() { echo "--- last lines of $1" >&2; tail -n 25 "$1" >&2; }

model_state() {
  curl -fsS "$API_URL/api/health" 2>/dev/null | "$PY" -c '
import json, sys
health = json.load(sys.stdin)
models = health["models"]
if not models:
    print("unavailable", health["device"], "no model bundle in .local/bundles: run app/setup.sh --share PACKAGE.zip")
else:
    print(models[0]["status"], health["device"], models[0].get("detail") or "")' 2>/dev/null || true
}

echo "Loading UNI2-h and CONCH (under a minute on a GPU, a few minutes on a CPU) ..."
deadline=$((SECONDS + MODEL_LOAD_TIMEOUT_S))
while :; do
  running || { show_log "$LOGS/api.log"; show_log "$LOGS/web.log"; fail "a server stopped during start-up"; }
  read -r status device detail <<<"$(model_state)" || true
  case ${status:-} in
    ready) break ;;
    unavailable) show_log "$LOGS/api.log"; fail "the model could not load: $detail" ;;
  esac
  (( SECONDS < deadline )) || { show_log "$LOGS/api.log"; fail "the model did not load within $MODEL_LOAD_TIMEOUT_S s"; }
  sleep "$POLL_S"
done
echo "Model ready on $device."

echo "Starting the web app ..."
deadline=$((SECONDS + WEB_TIMEOUT_S))
until curl -fsS -o /dev/null "$WEB_URL"; do
  running || { show_log "$LOGS/web.log"; fail "the web app stopped during start-up"; }
  (( SECONDS < deadline )) || { show_log "$LOGS/web.log"; fail "the web app did not answer within $WEB_TIMEOUT_S s"; }
  sleep "$POLL_S"
done

if (( OPEN_BROWSER )); then
  if [[ $(uname -s) == Darwin ]]; then open "$WEB_URL"
  elif grep -qi microsoft /proc/version 2>/dev/null; then cmd.exe /c start "$WEB_URL" >/dev/null 2>&1 || true
  elif command -v xdg-open >/dev/null; then xdg-open "$WEB_URL" >/dev/null 2>&1 || true
  fi
fi

echo
echo "BreakHis app running at $WEB_URL (model on $device). Research use only."
echo "Sample photos: .local/app-samples (true labels in samples.json). Logs: .local/app-logs/"
echo "Press Ctrl+C to stop."
while running; do sleep "$POLL_S"; done
show_log "$LOGS/api.log"; show_log "$LOGS/web.log"
fail "a server stopped unexpectedly"
