#!/bin/sh
# Parameterized launcher template for Muse-Glimmer-1.5-30B (Meta QAT INT4 draft + ANE FFN) on Riptide.
# Usage:
#   MODEL_DIR=/path/to/prepared-muse-glimmer ./examples/serve-muse-glimmer.sh [extra server args...]
# Optional environment variables:
#   PYTHON_BIN     Python 3.12+ binary (defaults to .venv/bin/python3 or python3)
#   SPLASH_HOST    Bind address (default: 127.0.0.1)
#   SPLASH_PORT    Listen port (default: 18189)
#   SPLASH_MODEL   Public OpenAI/Anthropic model id (default: local/muse-glimmer-1.5-30b)
#   SPLASH_LANES   Max concurrent decode lanes (default: 4)
#   SPLASH_CTX     Max context tokens (default: 131072)
#   SPLASH_CACHE   Persistent disk prefix cache cap (default: 16G)
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
model="${MODEL_DIR:-}"
if [ -z "$model" ] || [ ! -d "$model" ]; then
    echo "Usage: MODEL_DIR=/path/to/prepared-muse-glimmer $0 [extra server.server args]" >&2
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
    --model "${SPLASH_MODEL:-local/muse-glimmer-1.5-30b}" \
    --host "${SPLASH_HOST:-127.0.0.1}" --port "${SPLASH_PORT:-18189}" \
    --max-concurrent-requests "${SPLASH_LANES:-4}" \
    --max-context "${SPLASH_CTX:-131072}" \
    --kv-format int8 --weights original --verify-rows auto \
    --persistent-cache --max-cache-disk "${SPLASH_CACHE:-16G}" "$@"
