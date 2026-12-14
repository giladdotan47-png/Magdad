#!/bin/bash
# double-click this file: it trains the fast detection model again (about 2 hours), makes the mac version,
# compares it with the big model and measures the speed. the fast model in the models folder is replaced.
cd "$(dirname "$0")"
export PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
TRAIN_PY=../../.venv/bin/python
COREML_PY=../../.cmlenv/bin/python
[ -x $COREML_PY ] || COREML_PY=../../.venv/bin/python

set -o pipefail
{
    echo "===== 1 of 2: training the fast model ====="
    caffeinate -is $TRAIN_PY train_fast.py || exit 1
    echo "===== 2 of 2: making the mac version and comparing the two models ====="
    $COREML_PY export_fast.py || exit 1
} 2>&1 | tee make_fast_log.txt
read -p "press enter to close"
