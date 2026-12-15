#!/usr/bin/env bash
# Main 400 px analysis, end to end. Resumable: finished folds are skipped.
# Usage: bash scripts/run_crop400.sh      (set PYTHON=... to choose the interpreter)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
C="--config configs/crop400.yaml"

$PY src/prepare_data.py $C
$PY src/prepare_data.py $C --stride 200      # overlapping crops, used by one ablation
$PY src/splits.py $C
$PY src/tabular_baselines.py $C              # 5 original + 8 additional classifiers, powder and crop level

$PY src/train_deep.py $C --scheme sgkf \
    --models mm_resnet18 resnet18_img tab_mlp scratch_img mm_resnet18_coral
$PY src/train_deep.py $C --scheme sgkf --seeds 0 --models tab_mlp__shuffle mm_resnet18__shuffle
$PY src/train_deep.py $C --scheme lopo --seeds 0 --models mm_resnet18 resnet18_img tab_mlp scratch_img

# ablations and fusion variants (SGKF, seeds 0-2)
$PY src/train_deep.py $C --scheme sgkf --seeds 0 1 2 --models \
    mm_resnet18__drop-coverage mm_resnet18__drop-largest_component_frac mm_resnet18__drop-granulometric_r50_px \
    mm_resnet18__drop-branch_density_per1000skel mm_resnet18__drop-circ_med \
    tab_mlp__drop-coverage tab_mlp__drop-largest_component_frac tab_mlp__drop-granulometric_r50_px \
    tab_mlp__drop-branch_density_per1000skel tab_mlp__drop-circ_med \
    mm_resnet18__nopre mm_resnet18__noaug mm_scratch mm_resnet18_gated mm_resnet18_moddrop mm_resnet18__stride200

for step in explain analysis make_figures checks report; do $PY src/$step.py $C; done
