#!/usr/bin/env bash
# Quota helper: re-run until every record succeeds. Finished records come from the
# response cache, so each pass only spends tokens on what is still missing.
# Usage: scripts/run_until_done.sh <input.jsonl> <output.jsonl> <trace.jsonl> [max_passes] [pause_s]
set -u
in="$1"; out="$2"; trace="$3"; passes="${4:-120}"; pause="${5:-600}"
for i in $(seq 1 "$passes"); do
  echo "=== pass $i $(date '+%F %T')"
  if python run.py --input "$in" --output "$out" --trace "$trace" --workers 1 2>&1 | grep -E "ERROR|\"errors\"|prompt_tokens"; then :; fi
  if python -c "import json,sys; t=[json.loads(l) for l in open(sys.argv[1],encoding='utf-8')]; sys.exit(0 if t[-1]['summary']['errors']==0 else 1)" "$trace"; then
    echo "=== all records succeeded"; exit 0
  fi
  sleep "$pause"
done
exit 1
