#!/bin/bash
# Write / clear the GPU_BUSY sentinel that twin/__init__.py's busy layer reads.
#
# Referenced by twin/__init__.py since quick task 260903-gbz but never actually
# written until 260903-1nn needed it to run a sweep co-resident with a live
# customer twin.
#
# Deliberately a detached, unauthenticated box script: it imports nothing from
# the server package and shares no secret with it. The only contract is the file
# -- a JSON object {reason, pid, note} at $TWIN_DATA_DIR/GPU_BUSY. The reader
# validates reason against its own allowlist, checks the pid is alive, and
# ignores anything older than TWIN_GPU_BUSY_MAX_AGE_S (default 12h), so a
# forgotten sentinel expires on its own rather than wedging the twin.
#
#   gpu-busy.sh set   [note]   # claim the GPU for an experiment
#   gpu-busy.sh clear           # release it
#   gpu-busy.sh show            # print the current sentinel, if any
#
# `set` records THIS script's parent pid by default so the sentinel dies with
# the run that created it; pass GPU_BUSY_PID to override.
set -uo pipefail

DATA_DIR="${TWIN_DATA_DIR:-/opt/tsuin/data}"
SENTINEL="$DATA_DIR/GPU_BUSY"

case "${1:-}" in
  set)
    pid="${GPU_BUSY_PID:-$PPID}"
    note="${2:-}"
    mkdir -p "$DATA_DIR" 2>/dev/null
    # reason is an allowlisted value, NOT free text -- the reader rejects anything else.
    #
    # The redirect is CHECKED. $TWIN_DATA_DIR is commonly root-owned while the
    # sweep that claims the GPU runs as a normal user, so an unchecked `>` fails
    # with "Permission denied" on stderr and the script still prints "GPU_BUSY
    # set" -- the twin then serves normally through an experiment while the
    # operator believes it is gated. Announce success only after the file is
    # actually on disk and readable.
    if ! printf '{"reason":"experiment","pid":%s,"note":%s}\n' \
      "$pid" "$(printf '%s' "$note" | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))')" \
      > "$SENTINEL" 2>/dev/null; then
      echo "gpu-busy: FAILED to write $SENTINEL (permission? disk?) -- GPU NOT claimed" >&2
      exit 1
    fi
    [ -r "$SENTINEL" ] || { echo "gpu-busy: wrote $SENTINEL but cannot read it back -- GPU NOT claimed" >&2; exit 1; }
    echo "GPU_BUSY set: pid=$pid note=${note:-(none)} -> $SENTINEL"
    ;;
  clear)
    rm -f "$SENTINEL" 2>/dev/null
    # Same rule on the way out: a `clear` that leaves the file behind must not
    # report success, or the twin stays wedged busy until the 12h expiry.
    if [ -e "$SENTINEL" ]; then
      echo "gpu-busy: FAILED to remove $SENTINEL -- GPU still claimed" >&2; exit 1
    fi
    echo "GPU_BUSY cleared: $SENTINEL"
    ;;
  show)
    if [ -f "$SENTINEL" ]; then cat "$SENTINEL"; else echo "(no sentinel at $SENTINEL)"; fi
    ;;
  *)
    echo "usage: $0 {set [note]|clear|show}" >&2; exit 2 ;;
esac
