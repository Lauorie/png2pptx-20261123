#!/usr/bin/env bash
# Run the whole test suite and compare it with the failures that are already known.
#
#   scripts/check_suite.sh            exit 0 when nothing new fails
#
# tests/known_failures.txt lists failures that predate you. The list may only
# get shorter: when you fix one, delete its line. A failure that is not on the
# list makes this script exit 1 and prints it.
set -uo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON="${PNG2PPTX_CPU_ENV:-/opt/shape-cpu}/bin/python"
[ -x "$PYTHON" ] || PYTHON=python
LOG=$(mktemp); NOW=$(mktemp)
trap 'rm -f "$LOG" "$NOW"' EXIT
cd "$REPO" || exit 2
"$PYTHON" -m pytest tests -q -p no:cacheprovider --continue-on-collection-errors "$@" > "$LOG" 2>&1
grep -E '^(FAILED|ERROR) ' "$LOG" | sed 's/ - .*//' | sort -u > "$NOW"
NEW=$(comm -13 <(sort -u tests/known_failures.txt) "$NOW")
FIXED=$(comm -23 <(sort -u tests/known_failures.txt) "$NOW")
grep -E '(passed|failed|error)' "$LOG" | tail -1
if [ -n "$FIXED" ]; then
  echo "no longer failing; delete from tests/known_failures.txt:"; echo "$FIXED" | sed 's/^/  /'
fi
if [ -n "$NEW" ]; then
  echo "NEW FAILURES:"; echo "$NEW" | sed 's/^/  /'
  exit 1
fi
echo "no new failures ($(wc -l < "$NOW") known)"
