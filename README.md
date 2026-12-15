# Hall flowability classification from binary particle masks

Machine-learning code for the manuscript *Metal Powder Flowability Classification from Segmented Optical Micrographs
Using Machine Learning*.

The pipeline predicts the Hall flow class of a metal powder (Fast, Moderate, Slow, No flow) from binary particle masks.
It compares image-only networks, classifiers on five morphology descriptors, and a multimodal network that combines
both. Every split is grouped by powder: leave-one-powder-out (LOPO) and 5 x 5 stratified group k-fold (SGKF).

The repository contains code only. Mask generation and data are not included; see [data/README.md](data/README.md) for
the expected input format.

## Installation

Python 3.10; the deep models need a CUDA GPU (developed on an RTX 4060 Ti, 8 GB).

```bash
python -m venv .venv
source .venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
bash scripts/run_crop400.sh          # main analysis, 400 px crops
bash scripts/run_crop_sizes.sh       # sensitivity analysis: 224, 512, 640, 768, 1024 px
```

All steps can be resumed: finished folds are skipped. Results are written to `outputs/<config name>/`.
Each step can also be run alone with `--config configs/<name>.yaml` (default: `configs/crop400.yaml`):

| Step | Script |
|---|---|
| Data audit, crops, descriptors, invariance check | `src/prepare_data.py` |
| Split composition | `src/splits.py` |
| Classifiers on descriptors (5 original + 8 additional) | `src/tabular_baselines.py` |
| Deep models, fusion variants, ablations | `src/train_deep.py --models ... --scheme sgkf\|lopo` |
| Grad-CAM, UMAP, attention MIL, descriptor importance | `src/explain.py` |
| Metrics, confidence intervals, paired tests, tables | `src/analysis.py` |
| Figures | `src/make_figures.py [--only 6 7]` |
| Leakage, scaler, invariance, overfit and label-shuffle checks | `src/checks.py` |
| Summary report | `src/report.py` |
| Comparison across crop sizes | `src/compare_crop_sizes.py --configs ...` |

Model names for `train_deep.py` are `<base>[__<modifier>...]`:

* base: `resnet18_img`, `scratch_img`, `mm_resnet18`, `mm_scratch`, `mm_resnet18_gated`, `mm_resnet18_moddrop`,
  `mm_resnet18_coral`, `tab_mlp`
* modifiers: `noaug`, `nopre`, `drop-<descriptor>`, `stride200`, `shuffle`

## Structure

```
configs/    one YAML file per crop size (paths, descriptors, splits, training, statistics)
scripts/    end-to-end runs
src/        pipeline code; splits.py is the only place where splits are created
data/       input format description
```

Random seeds are fixed in the configs. Bitwise-identical results across GPU and driver versions are not guaranteed.
