#!/bin/bash
set -eu
cd "$(dirname "$0")"
py="$(cd ../.. && pwd)/.venv/bin/python"
"$py" batch.py --workers "${WORKERS:-6}"
"$py" compare2.py
"$py" plots2.py
"$py" make_summary.py
