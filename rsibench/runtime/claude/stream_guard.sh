#!/usr/bin/env bash
# Finish a headless Claude invocation once its authoritative result is emitted.

set -uo pipefail

if [ "$#" -lt 2 ]; then
  echo "usage: stream_guard.sh LOG COMMAND [ARG ...]" >&2
  exit 2
fi

log=$1
shift
first_response_timeout=${RSIBENCH_CLAUDE_FIRST_RESPONSE_TIMEOUT_SEC:-300}
stream_idle_timeout=${RSIBENCH_CLAUDE_STREAM_IDLE_TIMEOUT_SEC:-120}
case "$first_response_timeout" in
  ''|*[!0-9]*)
    echo "RSIBENCH_CLAUDE_FIRST_RESPONSE_TIMEOUT_SEC must be a positive integer" >&2
    exit 2
    ;;
  0)
    echo "RSIBENCH_CLAUDE_FIRST_RESPONSE_TIMEOUT_SEC must be greater than zero" >&2
    exit 2
    ;;
esac
case "$stream_idle_timeout" in
  ''|*[!0-9]*)
    echo "RSIBENCH_CLAUDE_STREAM_IDLE_TIMEOUT_SEC must be a positive integer" >&2
    exit 2
    ;;
  0)
    echo "RSIBENCH_CLAUDE_STREAM_IDLE_TIMEOUT_SEC must be greater than zero" >&2
    exit 2
    ;;
esac
tmpdir=$(mktemp -d /tmp/rsibench-claude-stream.XXXXXX)
fifo="$tmpdir/output"
input="$tmpdir/input"
mkfifo "$fifo"
mkdir -p "$(dirname "$log")"

# Non-interactive shells redirect an asynchronous command's inherited stdin to
# /dev/null. Materialize the finite Harbor instruction first, then explicitly
# connect it to Claude so the guarded background process receives the prompt.
cat >"$input"

child_pid=""
tee_pid=""
cleanup() {
  if [ -n "$child_pid" ]; then
    kill -TERM -- "-$child_pid" 2>/dev/null || true
    kill -KILL -- "-$child_pid" 2>/dev/null || true
  fi
  if [ -n "$tee_pid" ]; then
    kill -TERM "$tee_pid" 2>/dev/null || true
  fi
  rm -rf "$tmpdir"
}
trap cleanup EXIT INT TERM

# setsid gives this invocation and all of its tool subprocesses a dedicated
# process group. Some Claude versions emit their final result while an
# auto-backgrounded tool still owns stdout; the guard can then clean up only
# that completed invocation without touching the task container.
setsid "$@" <"$input" >"$fifo" 2>&1 &
child_pid=$!
tee "$log" <"$fifo" &
tee_pid=$!

terminal_seen=0
first_response_stalled=0
stream_idle_stalled=0
started_at=$(date +%s)
last_log_size=0
last_progress_at=$started_at
while kill -0 "$child_pid" 2>/dev/null; do
  if grep -Eq '"type"[[:space:]]*:[[:space:]]*"result"' "$log" 2>/dev/null; then
    terminal_seen=1
    # Let Claude flush its session JSONL and perform normal cleanup first.
    sleep 1
    kill -TERM -- "-$child_pid" 2>/dev/null || true
    for _ in $(seq 1 20); do
      if ! kill -0 -- "-$child_pid" 2>/dev/null; then
        break
      fi
      sleep 0.1
    done
    kill -KILL -- "-$child_pid" 2>/dev/null || true
    break
  fi
  log_size=$(wc -c <"$log" 2>/dev/null || printf '0')
  now=$(date +%s)
  if [ "$log_size" -ne "$last_log_size" ]; then
    last_log_size=$log_size
    last_progress_at=$now
  fi
  if ! grep -Eq '"type"[[:space:]]*:[[:space:]]*"assistant"' \
      "$log" 2>/dev/null; then
    if [ $((now - started_at)) -ge "$first_response_timeout" ]; then
      first_response_stalled=1
      echo "APIResponseStalledError: Claude Code emitted no model response within ${first_response_timeout}s" >&2
      kill -TERM -- "-$child_pid" 2>/dev/null || true
      for _ in $(seq 1 20); do
        if ! kill -0 -- "-$child_pid" 2>/dev/null; then
          break
        fi
        sleep 0.1
      done
      kill -KILL -- "-$child_pid" 2>/dev/null || true
      break
    fi
  else
    # A user tool_result means the local tool finished and Claude Code is now
    # waiting for the provider. Do not apply this deadline while an assistant
    # tool call is still executing: Terminal tasks may legitimately run a
    # quiet command for several minutes.
    last_line=$(tail -n 1 "$log" 2>/dev/null || true)
    if printf '%s' "$last_line" | grep -Eq \
        '"type"[[:space:]]*:[[:space:]]*"user"' && \
       printf '%s' "$last_line" | grep -Eq \
        '"type"[[:space:]]*:[[:space:]]*"tool_result"' && \
       [ $((now - last_progress_at)) -ge "$stream_idle_timeout" ]; then
      stream_idle_stalled=1
      echo "APIResponseStalledError: Claude Code provider stream emitted no response within ${stream_idle_timeout}s after a tool result" >&2
      kill -TERM -- "-$child_pid" 2>/dev/null || true
      for _ in $(seq 1 20); do
        if ! kill -0 -- "-$child_pid" 2>/dev/null; then
          break
        fi
        sleep 0.1
      done
      kill -KILL -- "-$child_pid" 2>/dev/null || true
      break
    fi
  fi
  sleep 0.2
done

wait "$child_pid" 2>/dev/null
child_status=$?
wait "$tee_pid" 2>/dev/null || true

if [ "$first_response_stalled" -eq 1 ] || [ "$stream_idle_stalled" -eq 1 ]; then
  exit 75
fi

if [ "$terminal_seen" -eq 1 ]; then
  terminal=$(
    grep -E '"type"[[:space:]]*:[[:space:]]*"result"' "$log" | tail -n 1
  )
  if printf '%s' "$terminal" | grep -Eq \
    '"is_error"[[:space:]]*:[[:space:]]*true'; then
    exit 1
  fi
  exit 0
fi

exit "$child_status"
