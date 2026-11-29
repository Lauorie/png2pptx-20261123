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
# The renderer wrappers start with "#!/usr/bin/env python3"; a fresh machine has no python3 on PATH.
case "$PYTHON" in /*) export PATH="$(dirname "$PYTHON"):$PATH" ;; esac
LOG=$(mktemp); NOW=$(mktemp)
trap 'rm -f "$LOG" "$NOW"' EXIT
cd "$REPO" || exit 2
# Two import trees share the name shape_integration, so each test directory gets its own process.
for SUITE in tests tests_text_backend; do
  "$PYTHON" -m pytest "$SUITE" -q -p no:cacheprovider --continue-on-collection-errors "$@" >> "$LOG" 2>&1
  CODE=$?
  # 0 and 1 mean the tests ran; anything else means pytest itself could not start or collect.
  if [ "$CODE" -gt 1 ]; then
    tail -15 "$LOG"; echo "pytest could not run $SUITE (exit $CODE)"; exit 2
  fi
done
grep -E '^(FAILED|ERROR) ' "$LOG" | sed 's/ - .*//' | sort -u > "$NOW"
NEW=$(comm -13 <(sort -u tests/known_failures.txt) "$NOW")
FIXED=$(comm -23 <(sort -u tests/known_failures.txt) "$NOW")
grep -E '[0-9]+ (passed|failed|error)' "$LOG" | grep ' in [0-9.]*s' | sed 's/, [0-9]* warnings//'
if [ -n "$FIXED" ]; then
  echo "no longer failing; delete from tests/known_failures.txt:"; echo "$FIXED" | sed 's/^/  /'
fi
if [ -n "$NEW" ]; then
  echo "NEW FAILURES:"; echo "$NEW" | sed 's/^/  /'
  exit 1
fi
echo "no new failures ($(wc -l < "$NOW") known)"
# Layout is checked when the formatter is installed; see scripts/normalize.py.
RUFF="${PNG2PPTX_TOOLS:-$REPO/../tools-venv}/bin/ruff"
if [ -x "$RUFF" ]; then
  LIVE=(full_recovery src png2pptx scripts experiment experiments chat_to_messages_adapter images_edits_adapter vendor tests tests_text_backend)
  if ! "$PYTHON" scripts/normalize.py --check --ruff "$RUFF" "${LIVE[@]}" *.py > "$LOG" 2>&1 || grep -q "would reformat" "$LOG"; then
    grep -E "would reformat|REFUSED" "$LOG" | grep -v "sam_evidence.py"
    if grep -E "would reformat" "$LOG" > /dev/null; then echo "run scripts/normalize.py on the files above"; exit 1; fi
  fi
  echo "layout is normal"
fi
