#!/usr/bin/env bash
# Crop-size sensitivity (224 / 512 / 640 / 768 / 1024 px) and comparison with the 400 px run.
# Run scripts/run_crop400.sh first. Resumable. Usage: bash scripts/run_crop_sizes.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}

for s in 224 512 640 768 1024; do
  C="--config configs/crop$s.yaml"
  $PY src/prepare_data.py $C
  $PY src/splits.py $C
  $PY src/tabular_baselines.py $C
  $PY src/train_deep.py $C --scheme sgkf --models mm_resnet18 resnet18_img tab_mlp scratch_img
  $PY src/train_deep.py $C --scheme sgkf --seeds 0 --models tab_mlp__shuffle mm_resnet18__shuffle
  $PY src/train_deep.py $C --scheme lopo --seeds 0 --models mm_resnet18 resnet18_img
  for step in explain analysis make_figures checks report; do $PY src/$step.py $C; done
done
$PY src/compare_crop_sizes.py --out outputs/crop_size_comparison --configs configs/crop224.yaml configs/crop400.yaml \
    configs/crop512.yaml configs/crop640.yaml configs/crop768.yaml configs/crop1024.yaml
