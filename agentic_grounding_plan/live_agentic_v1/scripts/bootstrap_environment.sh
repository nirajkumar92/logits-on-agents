#!/usr/bin/env bash
set -euo pipefail

study_root="$(cd "$(dirname "$0")/.." && pwd)"
python3 -m venv "$study_root/.venv"
"$study_root/.venv/bin/python" -m pip install \
  --requirement "$study_root/environment/requirements.lock"
"$study_root/.venv/bin/python" -m unittest discover \
  -q "$study_root"
