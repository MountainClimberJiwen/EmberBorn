#!/usr/bin/env bash
set -euo pipefail

export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"

ACTION="restart"
START_TUNNEL=0
REMOTE="${OPENVOICE_REMOTE:-}"

if [[ $# -gt 0 && "$1" != --* ]]; then
  ACTION="$1"
  shift
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-tunnel)
      START_TUNNEL=0
      shift
      ;;
    --remote)
      REMOTE="${2:-}"
      if [[ -z "$REMOTE" ]]; then
        echo "--remote requires user@host" >&2
        exit 2
      fi
      shift 2
      ;;
    -h|--help)
      cat <<'EOF'
Usage:
  ./scripts/start_services.sh [restart|start|stop|status] [--tunnel --remote user@host]

Default action is restart.

Examples:
  ./scripts/start_services.sh
  ./scripts/start_services.sh restart
  ./scripts/start_services.sh start
  ./scripts/start_services.sh start --tunnel --remote user@host
  ./scripts/start_services.sh stop
  ./scripts/start_services.sh status
EOF
      exit 0
      ;;
    --tunnel)
      START_TUNNEL=1
      shift
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PYTHON_BIN="$RUN_DIR/.venv/bin/python"
OUT_DIR="$RUN_DIR/output"

SESSIONS=(
  openvoice_page
  openvoice_clone
  openvoice_udp_server
  openvoice_bridge
  openvoice_tunnel
)

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "missing command: $1" >&2
    exit 1
  fi
}

kill_session() {
  local name="$1"
  if tmux has-session -t "$name" 2>/dev/null; then
    tmux kill-session -t "$name"
    echo "stopped $name"
  fi
}

start_session() {
  local name="$1"
  local cmd="$2"
  if tmux has-session -t "$name" 2>/dev/null; then
    if [[ "$ACTION" == "restart" ]]; then
      kill_session "$name"
    else
      echo "already running $name"
      return
    fi
  fi
  tmux new-session -d -s "$name" "$cmd"
  echo "started $name"
}

print_status() {
  echo
  echo "tmux sessions:"
  tmux ls 2>/dev/null | grep -E 'openvoice_(page|clone|udp_server|bridge|tunnel)' || true

  echo
  echo "listening ports:"
  lsof -nP -iTCP:8010 -iTCP:8011 -iTCP:8020 -sTCP:LISTEN 2>/dev/null || true
  lsof -nP -iUDP:10086 2>/dev/null || true

  echo
  echo "health:"
  curl -sS --max-time 3 http://127.0.0.1:8011/health 2>/dev/null || true
  echo

  echo
  echo "logs:"
  echo "  tail -f $OUT_DIR/udp_server.log"
  echo "  tail -f $OUT_DIR/udp_ws_bridge.log"
  echo "  tail -f $OUT_DIR/serve_ws_test_client.log"
  echo "  tail -f $OUT_DIR/stream_clone_server.log"
}

require_cmd tmux

case "$ACTION" in
  stop)
    for name in "${SESSIONS[@]}"; do
      kill_session "$name"
    done
    exit 0
    ;;
  status)
    print_status
    exit 0
    ;;
  start|restart)
    ;;
  *)
    echo "unknown action: $ACTION" >&2
    exit 2
    ;;
esac

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "python not found or not executable: $PYTHON_BIN" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
touch \
  "$OUT_DIR/serve_ws_test_client.log" \
  "$OUT_DIR/stream_clone_server.log" \
  "$OUT_DIR/udp_server.log" \
  "$OUT_DIR/udp_ws_bridge.log"

start_session openvoice_page \
  "cd '$RUN_DIR' && '$PYTHON_BIN' scripts/serve_ws_test_client.py --host 127.0.0.1 --port 8020 >> '$OUT_DIR/serve_ws_test_client.log' 2>&1"

start_session openvoice_clone \
  "cd '$RUN_DIR' && '$PYTHON_BIN' scripts/stream_clone_server.py >> '$OUT_DIR/stream_clone_server.log' 2>&1"

start_session openvoice_udp_server \
  "cd '$RUN_DIR' && PYTHONUNBUFFERED=1 '$PYTHON_BIN' -u server/udp_server.py >> '$OUT_DIR/udp_server.log' 2>&1"

start_session openvoice_bridge \
  "cd '$RUN_DIR' && PYTHONUNBUFFERED=1 '$PYTHON_BIN' -u server/udp_ws_bridge.py >> '$OUT_DIR/udp_ws_bridge.log' 2>&1"

if [[ "$START_TUNNEL" == "1" ]]; then
  if [[ -z "$REMOTE" ]]; then
    echo "--tunnel requires --remote user@host or OPENVOICE_REMOTE" >&2
    exit 2
  fi
  require_cmd ssh
  start_session openvoice_tunnel \
    "ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -R 8010:127.0.0.1:8010 -R 8011:127.0.0.1:8011 -R 8020:127.0.0.1:8020 '$REMOTE'"
fi

sleep 2
print_status
