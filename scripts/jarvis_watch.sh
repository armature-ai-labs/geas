#!/usr/bin/env bash
# Polls the JarvisLabs instance; when every run and eval is done, copies results back and
# destroys the instance. Safety cap: pause (keeps data, stops billing) after MAX_HOURS.
# Usage: JL_ID=<instance id> JL_HOST=root@<ip> scripts/jarvis_watch.sh
ID="${JL_ID:?set JL_ID}"; HOST="${JL_HOST:?set JL_HOST}"; MAX_HOURS="${MAX_HOURS:-6}"
DEST="${DEST:-$(cd "$(dirname "$0")/.." && pwd)/runs/jarvis}"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
START=$(date +%s)
while true; do
  if ssh -o ConnectTimeout=20 $HOST 'grep -q ALL_DONE /home/work/runs/timeline.txt'; then
    rsync -az $HOST:/home/work/runs/ "$DEST/" && ssh $HOST 'ls /home/work/runs' > "$DEST/.remote_listing" \
      && echo "$(date) copied, destroying $ID" >> "$DEST/watch.log" && jl destroy $ID --yes >> "$DEST/watch.log" 2>&1
    exit 0
  fi
  rsync -az --exclude '*.pt' $HOST:/home/work/runs/ "$DEST/" 2>/dev/null
  if (( $(date +%s) - START > MAX_HOURS * 3600 )); then
    rsync -az $HOST:/home/work/runs/ "$DEST/"; echo "$(date) safety cap, pausing $ID" >> "$DEST/watch.log"; jl pause $ID --yes >> "$DEST/watch.log" 2>&1; exit 1
  fi
  sleep 300
done
