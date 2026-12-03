#!/usr/bin/env bash
set -euo pipefail
# No developer-machine execution or CPU fallback.
: "${BT_MODEL_DEPLOYMENT_ID:?Baseten cloud deployment required}"
cd /packages/iq_runtime
exec bash scripts/hf_container_venv.sh python -m scripts.serve_iq_baseten
