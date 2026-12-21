#!/bin/bash
cd "$(dirname "$0")"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py="$(cd .. && pwd)/.venv/bin/python"
mkdir -p 日志
pids=()
task(){
  local name="$1";shift
  "$py" -u "$@" >"日志/$name.log" 2>&1 &
  pids+=($!)
}
for w in full last5; do
  task "linear_$w" 模型/paths.py "$w"
  for k in Rank Tree Net; do task "${k}_$w" 模型/models.py "$w" "$k";done
done
status=0
for pid in "${pids[@]}";do wait "$pid" || status=1;done
exit "$status"
