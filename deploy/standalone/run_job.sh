#!/usr/bin/env bash
# Convert every PNG in one directory into an editable PPTX.
#
#   run_job.sh IMAGES_DIR RUN_DIR
#
# RUN_DIR must not exist yet; results land in RUN_DIR/delivery/<image name>/.
# IMAGES_DIR must stay in place until the job ends (images are linked, not copied),
# and both directories must be visible to the SAM service under the same paths.
#
# Required environment:
#   PNG2PPTX_API_BASE_URL    OpenAI-compatible chat completions base URL
#   PNG2PPTX_API_KEY_FILE    file holding the API key (mode 0600)
#   PNG2PPTX_SAM_URL         SAM3 service, e.g. http://127.0.0.1:18103; several instances of the same
#                            model separated by commas share the shape branch's requests
#   PNG2PPTX_IMAGE_EDIT_URL  image edit service: the image adapter (http://127.0.0.1:18300/v1)
#                            or SenseNova (http://127.0.0.1:8091/v1)
# Optional environment:
#   PNG2PPTX_API_MODEL         default openai/gpt-6-luna
#   PNG2PPTX_REASONING_EFFORT  low | medium | high | none; default medium
#   PNG2PPTX_ARROW_REASONING_EFFORT  low | medium | high for the arrow branch only; default: same as above
#   PNG2PPTX_ARROW_MAX_TOKENS        output cap per arrow-branch request; default 32000, empty: backend's own
#   PNG2PPTX_API_MAX_TOKENS          output cap for every model request; default 32000, empty: backends' own
#   PNG2PPTX_API_IDLE_TIMEOUT_SECONDS  give up a silent model stream after this long; default: 300
#   PNG2PPTX_API_HEDGE_AFTER_SECONDS   ask a request a second time when unanswered this long; default: never
#   PNG2PPTX_CASE_WORKERS      images the shape and arrow branches each work on at once; default 6
#   PNG2PPTX_TEXT_WORKERS      images the text branch works on at once; default 6
#   PNG2PPTX_CPU_ENV           Python environment prefix; default /opt/shape-cpu
#   PNG2PPTX_GATEWAY_PORT     first of three local ports for the worker's model relay; default 18188.
#                              Workers sharing a network namespace each need their own
set -euo pipefail

if [ "$#" -ne 2 ]; then
  sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//' >&2
  exit 2
fi
: "${PNG2PPTX_API_BASE_URL:?set PNG2PPTX_API_BASE_URL}"
: "${PNG2PPTX_API_KEY_FILE:?set PNG2PPTX_API_KEY_FILE}"
: "${PNG2PPTX_SAM_URL:?set PNG2PPTX_SAM_URL}"
: "${PNG2PPTX_IMAGE_EDIT_URL:?set PNG2PPTX_IMAGE_EDIT_URL}"

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
IMAGES=$(realpath "$1")
RUN_DIR=$(realpath -m "$2")
CATALOG="${RUN_DIR}.input"
export PNG2PPTX_CPU_ENV="${PNG2PPTX_CPU_ENV:-/opt/shape-cpu}"
export PATH="${PNG2PPTX_CPU_ENV}/bin:${PATH}"
export SSL_CERT_FILE="${SSL_CERT_FILE:-/etc/ssl/certs/ca-certificates.crt}"
PYTHON="${PNG2PPTX_CPU_ENV}/bin/python"
EFFORT="${PNG2PPTX_REASONING_EFFORT:-medium}"
# Unset means the measured default; set but empty means the backend's own value.
PNG2PPTX_ARROW_MAX_TOKENS="${PNG2PPTX_ARROW_MAX_TOKENS-32000}"
PNG2PPTX_API_MAX_TOKENS="${PNG2PPTX_API_MAX_TOKENS-32000}"
PNG2PPTX_CASE_WORKERS="${PNG2PPTX_CASE_WORKERS:-6}"
PNG2PPTX_TEXT_WORKERS="${PNG2PPTX_TEXT_WORKERS:-6}"

if [ -e "$RUN_DIR" ] || [ -e "$CATALOG" ]; then
  echo "run directory or its .input catalog already exists: $RUN_DIR" >&2
  exit 2
fi

"$PYTHON" -B "$REPO/scripts/make_input_catalog.py" --images "$IMAGES" --output "$CATALOG"

PREPARE=("$PYTHON" -B "$REPO/scripts/prepare_forward.py"
  --input-root "$CATALOG" --run-dir "$RUN_DIR"
  --api-base-url "$PNG2PPTX_API_BASE_URL"
  --api-model "${PNG2PPTX_API_MODEL:-openai/gpt-6-luna}"
  --api-key-file "$PNG2PPTX_API_KEY_FILE"
  --sam-url "$PNG2PPTX_SAM_URL"
  --image-edit-url "$PNG2PPTX_IMAGE_EDIT_URL")
if [ "$EFFORT" != "none" ]; then
  PREPARE+=(--force-reasoning-effort "$EFFORT")
fi
if [ -n "${PNG2PPTX_ARROW_REASONING_EFFORT:-}" ]; then
  PREPARE+=(--arrow-reasoning-effort "$PNG2PPTX_ARROW_REASONING_EFFORT")
fi
if [ -n "${PNG2PPTX_ARROW_MAX_TOKENS:-}" ]; then
  PREPARE+=(--arrow-max-tokens "$PNG2PPTX_ARROW_MAX_TOKENS")
fi
if [ -n "${PNG2PPTX_API_MAX_TOKENS:-}" ]; then
  PREPARE+=(--api-max-tokens "$PNG2PPTX_API_MAX_TOKENS")
fi
if [ -n "${PNG2PPTX_API_IDLE_TIMEOUT_SECONDS:-}" ]; then
  PREPARE+=(--api-idle-timeout-seconds "$PNG2PPTX_API_IDLE_TIMEOUT_SECONDS")
fi
if [ -n "${PNG2PPTX_CASE_WORKERS:-}" ]; then
  PREPARE+=(--case-workers "$PNG2PPTX_CASE_WORKERS")
fi
if [ -n "${PNG2PPTX_TEXT_WORKERS:-}" ]; then
  PREPARE+=(--text-workers "$PNG2PPTX_TEXT_WORKERS")
fi
if [ -n "${PNG2PPTX_API_HEDGE_AFTER_SECONDS:-}" ]; then
  PREPARE+=(--api-hedge-after-seconds "$PNG2PPTX_API_HEDGE_AFTER_SECONDS")
fi
"${PREPARE[@]}"

cd "$RUN_DIR"
# The worker records failures in status.json; its exit code alone is not the verdict.
"$PYTHON" -B -u "$RUN_DIR/code/full_recovery/api_worker.py" --run-dir "$RUN_DIR" || true

STATE=$("$PYTHON" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["state"])' "$RUN_DIR/status.json")
echo "state: $STATE  delivery: $RUN_DIR/delivery"
[ "$STATE" = "completed" ]
