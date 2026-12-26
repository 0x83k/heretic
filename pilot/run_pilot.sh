#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 || -z ${1:-} ]]; then
    echo "Uso: $0 LEASE_ID" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src:$PWD"
exec "$HOME/ramax-test-env/bin/python" -m pilot.lease "$1"
