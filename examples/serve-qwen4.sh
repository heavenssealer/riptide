#!/bin/sh
# Parameterized launcher template for Qwen4-35B-A3B on Riptide (Apple M1/M2/M3+ Silicon).
# Usage:
#   MODEL_DIR=/path/to/prepared-qwen4 ./examples/serve-qwen4.sh [extra server args...]
# Optional environment variables:
#   PYTHON_BIN     Python 3.12+ binary (defaults to .venv/bin/python3 or python3)
#   SPLASH_HOST    Bind address (default: 127.0.0.1)
#   SPLASH_PORT    Listen port (default: 18188)
#   SPLASH_MODEL   Public OpenAI/Anthropic model id (default: local/qwen4-35b-a3b)
#   SPLASH_LANES   Max concurrent decode lanes (default: 4)
#   SPLASH_CTX     Max context tokens (default: 131072)
#   SPLASH_PLE_MEM PLE RAM cache size (default: 2G)
#   SPLASH_CACHE   Persistent disk prefix cache cap (default: 16G)
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
model="${MODEL_DIR:-}"
if [ -z "$model" ] || [ ! -d "$model" ]; then
    echo "Usage: MODEL_DIR=/path/to/prepared-qwen4 $0 [extra server.server args]" >&2
    exit 1
fi
if [ -n "${PYTHON_BIN:-}" ]; then
    py="$PYTHON_BIN"
elif [ -x "$root/.venv/bin/python3" ]; then
    py="$root/.venv/bin/python3"
else
    py="python3"
fi
export PYTHONPATH="$root"
exec "$py" -s -P -u -m server.server "$model" \
    --binary "$root/build/splash" \
    --model "${SPLASH_MODEL:-local/qwen4-35b-a3b}" \
    --host "${SPLASH_HOST:-127.0.0.1}" --port "${SPLASH_PORT:-18188}" \
    --max-concurrent-requests "${SPLASH_LANES:-4}" \
    --max-context "${SPLASH_CTX:-131072}" \
    --kv-format int8 --cached-states int8 \
    --state-format fp32 --ple-memory "${SPLASH_PLE_MEM:-2G}" \
    --weights original --verify-rows auto \
    --persistent-cache --max-cache-disk "${SPLASH_CACHE:-16G}" "$@"
