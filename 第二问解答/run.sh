#!/bin/bash
set -eu
cd "$(dirname "$0")"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py="$(cd .. && pwd)/.venv/bin/python"
bash train.sh
"$py" 模型/review.py lock
for kind in linear Tree Rank Net; do
  "$py" 模型/review.py test "$kind"
done
"$py" 模型/review.py report
"$py" 模型/cosine_baseline.py
"$py" 模型/reader_cosine.py
