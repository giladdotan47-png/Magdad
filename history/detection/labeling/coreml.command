#!/bin/bash
# double-click this file: it converts bottle_seg.pt to core ml (bottle_seg.mlpackage) and compares speed and accuracy
cd "$(dirname "$0")"
UV=$(command -v uv || echo "$HOME/.local/bin/uv")
if [ ! -x .cmlenv/bin/python ]; then
    echo "first time: installing a small separate python for core ml (torch 2.7, a minute or two)..."
    "$UV" venv --seed --python 3.12 .cmlenv || exit 1
    "$UV" pip install --python .cmlenv/bin/python torch==2.7.0 torchvision==0.22.0 ultralytics==8.4.190 coremltools==9.0 "numpy==2.3.5" || exit 1
fi
"$UV" pip install -q --python .cmlenv/bin/python "numpy==2.3.5"  # core ml conversion fails with numpy 2.5
.cmlenv/bin/python export_coreml.py 2>&1 | tee coreml_log.txt
read -p "press enter to close"
