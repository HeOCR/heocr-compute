#!/usr/bin/env bash
# Run one command, append "<UTC time> <label> exit <rc>" to a log, and exit with the command's own status.
#
# Usage: run_and_log_rc.sh LOG LABEL -- CMD [ARG...]
#
# The status is taken into a variable on the line right after the command, before any other expansion.
# Writing "$(date ...) exit $?" in one word logs date's status instead (always 0). There is deliberately
# no `set -e`: a failing command must still be logged and its status returned.
set -u

if (( $# < 4 )) || [[ $3 != -- ]]; then
  echo "usage: run_and_log_rc.sh LOG LABEL -- CMD [ARG...]" >&2
  exit 2
fi
log=$1
label=$2
shift 3

"$@"
rc=$?

printf '%s %s exit %d\n' "$(date -u +%T)" "$label" "$rc" >> "$log"
exit "$rc"
