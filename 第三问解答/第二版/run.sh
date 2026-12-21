#!/bin/bash
cd "$(dirname "$0")"
mkdir -p 日志
pids=()
for kind in Rank Tree Net linear; do
  count=1
  if [[ $kind == Tree || $kind == Rank || $kind == Net ]]; then count=2; fi
  for ((i=0;i<count;i++)); do
    "$(cd ../.. && pwd)/.venv/bin/python" stage1.py "$kind" "$i" "$count" >>"日志/${kind}_$i.log" 2>&1 &
    pids+=($!)
  done
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if [[ $status -ne 0 ]]; then exit "$status"; fi
py="$(cd ../.. && pwd)/.venv/bin/python"
"$py" analyse.py && "$py" charts.py
