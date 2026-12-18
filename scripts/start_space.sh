#!/usr/bin/env bash
# Entry point of Dockerfile.space: the API on 127.0.0.1:8000 (reachable only inside the
# container), then the Streamlit UI on $PORT (7860 on Hugging Face Spaces). If either process
# exits, the script exits with its status so the platform restarts the container.
set -uo pipefail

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

# XSRF protection is off because Spaces shows the app in an iframe on another domain, where
# Streamlit's XSRF cookie is blocked and file uploads fail with 403. The app has no logins.
streamlit run ui/app.py \
    --server.address=0.0.0.0 \
    --server.port="${PORT:-7860}" \
    --server.headless=true \
    --server.enableXsrfProtection=false \
    --browser.gatherUsageStats=false &
ui=$!

trap 'kill -TERM "$api" "$ui" 2>/dev/null' TERM INT
wait -n "$api" "$ui"
status=$?
kill -TERM "$api" "$ui" 2>/dev/null
exit "$status"
