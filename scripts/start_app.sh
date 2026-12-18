#!/usr/bin/env bash
# The image's default command, for single-container hosting (Render): the API on
# 127.0.0.1:8000 (reachable only inside the container), then the Streamlit UI on $PORT (set by
# Render; 8501 otherwise). If either process exits, the script exits with its status so the
# platform restarts the container.
#
# Defaults for this mode, each overridable from the environment:
# - Qdrant runs embedded in the API process (QDRANT_PATH), unless QDRANT_URL names a server.
# - AUTO_INGEST indexes corpus/ at startup when the index is empty. Render's free disk is wiped
#   on every restart and wake from sleep, so each start embeds the sample filings again.
set -uo pipefail

if [ -z "${QDRANT_URL:-}" ]; then
    export QDRANT_PATH="${QDRANT_PATH:-data/qdrant}"
fi
export AUTO_INGEST="${AUTO_INGEST:-true}"
export DD_API_URL="${DD_API_URL:-http://127.0.0.1:8000}"

uvicorn api.main:app --host 127.0.0.1 --port 8000 &
api=$!

# Wait for the API so the UI's first page load does not report it as down. AUTO_INGEST runs in
# the background, so the API answers /health right away.
python - <<'EOF'
import time
import urllib.request

for _ in range(60):
    try:
        urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2)
        break
    except OSError:
        time.sleep(1)
EOF

streamlit run ui/app.py \
    --server.address=0.0.0.0 \
    --server.port="${PORT:-8501}" \
    --server.headless=true \
    --browser.gatherUsageStats=false &
ui=$!

trap 'kill -TERM "$api" "$ui" 2>/dev/null' TERM INT
wait -n "$api" "$ui"
status=$?
kill -TERM "$api" "$ui" 2>/dev/null
exit "$status"
