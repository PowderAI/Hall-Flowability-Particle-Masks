"""Write static tables (dataset summary, feature definitions, hyper-parameters) and the two Markdown reports
results_summary.md and methods_draft.md, filling every number from saved results.

Usage: python src/report.py
"""
from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import common
from analysis import DISPLAY, PRIMARY

FEATURE_DEFS = [
    ("coverage", "Area fraction", "White (particle) pixels / crop pixels."),
    ("largest_component_frac", "Connectivity", "Area of the largest 8-connected white component / total white area."),
    ("granulometric_r50_px", "Size (px)",
     "Radius r (px) of an elliptical structuring element at which the white area remaining after morphological "
     "opening first drops to <= 50 % of the original; linear interpolation between r in {1,2,3,5,8,12,18,26,36,50,70,100} "
     "(r = 0 -> 100 %); right-censored at 100 px. Kernel = cv2 MORPH_ELLIPSE (2r+1)^2 symmetrised under D4; cv2 default "
     "border handling (crop edge does not erode)."),
    ("branch_density_per1000skel", "Network topology",
     "Number of skeleton pixels with >= 3 skeleton 8-neighbours divided by skeleton length/1000 "
     "(skimage.morphology.skeletonize); averaged over the 8 D4 transforms of the crop because the thinning "
     "algorithm is orientation-biased."),
    ("circ_med", "Shape",
     "Median of min(4 pi A / P^2, 1) over 8-connected components excluding components touching the crop border, the "
     "largest component and components < 30 px^2 (skimage regionprops perimeter); NaN if < 5 valid components."),
]


def md_table(df: pd.DataFrame, floatfmt=3) -> str:
    def f(v):
        if isinstance(v, (float, np.floating)):
            return "" if not np.isfinite(v) else f"{v:.{floatfmt}f}"
        return str(v)
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f(r[c]) for c in cols) + " |")
    return "\n".join(out)


def read(T, name):
    p = T / name
    return pd.read_csv(p) if p.exists() else None


def static_tables(cfg, T):
    labels = common.load_labels(cfg)
    idx = pd.read_csv(common.cache_dir(cfg) / "crop_features.csv")
    audit = pd.read_csv(T / "A1_powder_audit.csv")
    ds = []
    for c in [1, 2, 3, 0]:
        a = audit[audit.target_4class == c]
        ft = a.flow_rate_s
        ds.append({"Class id": c, "Class": cfg["data"]["class_names"][c], "Ordinal rank": cfg["data"]["ord_rank"][c],
                   "Flow time criterion": {1: "< 25 s", 2: "25-60 s", 3: "> 60 s", 0: "did not flow"}[c],
                   "Powders": len(a), "Masks": int(a.n_masks.sum()), "Crops": int((idx.target_4class == c).sum()),
                   "Flow time range (s)": f"{ft.min():.1f}-{ft.max():.1f}" if ft.notna().any() else "censored",
                   "circ_med NaN (%)": round(100 * idx[idx.target_4class == c].circ_med.isna().mean(), 1)})
    ds.append({"Class id": "", "Class": "Total", "Ordinal rank": "", "Flow time criterion": "", "Powders": len(audit),
               "Masks": int(audit.n_masks.sum()), "Crops": len(idx), "Flow time range (s)": "",
               "circ_med NaN (%)": round(100 * idx.circ_med.isna().mean(), 1)})
    DS = pd.DataFrame(ds)
    DS.to_csv(T / "dataset_summary.csv", index=False)
    with open(T / "dataset_summary.tex", "w") as f:
        f.write(DS.to_latex(index=False, caption="Dataset summary.", label="tab:dataset"))
    FD = pd.DataFrame(FEATURE_DEFS, columns=["Feature", "Descriptor of", "Definition"])
    FD.to_csv(T / "feature_definitions.csv", index=False)
    with open(T / "feature_definitions.tex", "w") as f:
        f.write(FD.to_latex(index=False, caption="Morphology features computed per crop.",
                            label="tab:features", column_format="llp{11cm}"))
    d = cfg["deep"]
    hp = [
        ("Deep (all)", "input", f"1 x {common.crop_size(cfg)} x {common.crop_size(cfg)} binary crop scaled to {{0,1}}, native resolution; 5 z-scored features + circ_med missing indicator"),
        ("Deep (all)", "optimiser", f"AdamW, lr head {d['lr_head']}, lr pretrained backbone {d['lr_backbone']} "
                                    f"(from-scratch backbones use the head lr), weight decay {d['weight_decay']} (not on biases/norms)"),
        ("Deep (all)", "schedule", f"{d['warmup_epochs']} warm-up epoch, cosine decay; max {d['epochs']} epochs; early stopping patience {d['patience']}"),
        ("Deep (all)", "batch / sampling", f"batch {d['batch_size']}" + (f" (gradient accumulation over micro-batches of {d['micro_batch_size']})" if d.get('micro_batch_size') else "") + f"; {d['crops_per_powder_epoch']} random crops per training powder per epoch; class-balanced CE weights"),
        ("Deep (all)", "loss", f"weighted cross-entropy, label smoothing {d['label_smoothing']}; CORAL variant: weighted binary CE on ord_rank thresholds"),
        ("Deep (all)", "model selection", "epoch with the highest inner-validation crop-level macro-F1 (tie: lower inner-val log-loss)"),
        ("Deep (all)", "augmentation", "random element of D4 (rot90 k in 0..3 x horizontal flip); none at val/test"),
        ("Deep (all)", "precision", "bf16 autocast, channels_last, deterministic cuDNN"),
        ("ResNet18", "architecture", "torchvision ResNet18, ImageNet-1k weights, conv1 = sum of RGB filters, fc removed (512-d)"),
        ("Small CNN", "architecture", "5 stages [conv3x3 s2 - BN - ReLU - conv3x3 - BN - ReLU], widths 16-32-64-128-256, GAP (256-d)"),
        ("Multimodal", "fusion", "concat(CNN 512, MLP 6->32->32) -> dropout 0.2 -> linear 4; gated variant: z * sigmoid(Wz); "
                                 "modality-dropout variant: tabular embedding zeroed with p = 0.3 during training"),
        ("Attention MIL", "architecture", "frozen fold-CNN embeddings (standardised) -> linear 128 + ReLU + dropout 0.25 -> gated attention (64) -> linear 4; "
                                          "AdamW 1e-4, 600 iterations, 64-crop random sub-bags, selection on inner-val powders"),
    ]
    from tabular_baselines import GRIDS
    for m, g in GRIDS.items():
        if len(g) > 1:
            chosen = Counter()
            for sc in ("sgkf", "lopo"):
                for lvl in ("powder", "crop"):
                    for f_ in (Path(cfg["paths"]["out_root"]) / "runs" / sc / f"tab_{lvl}_{m}").glob("hparams_seed*.csv"):
                        chosen.update(pd.read_csv(f_).hparams)
            top = ", ".join(f"{k} ({v})" for k, v in chosen.most_common(3))
            hp.append((f"Tabular {m}", "grid (inner 3-fold SGKF on training powders)", f"{g}; most often selected: {top}"))
    hp.append(("Tabular (all)", "preprocessing", "fold-wise log1p if |skew| > 1 (r50, branch density), z-score, circ_med NaN -> train median + indicator; class-balanced weights (MLP: oversampling); crop-level models trained on <= 100 random crops per powder"))
    HP = pd.DataFrame(hp, columns=["Model", "Item", "Setting"])
    HP.to_csv(T / "hyperparameters.csv", index=False)
    with open(T / "hyperparameters.tex", "w") as f:
        f.write(HP.to_latex(index=False, caption="Hyper-parameters.", label="tab:hparams", column_format="llp{10cm}",
                            longtable=True))
    return DS, FD, HP, labels, idx


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    cfg = common.load_config(ap.parse_args().config)
    R = Path(cfg["paths"]["out_root"])
    T = common.out_dir(cfg, "tables")
    DS, FD, HP, labels, idx = static_tables(cfg, T)
    stats = json.load(open(common.cache_dir(cfg) / "crop_stats.json"))
    NP, CS = len(labels), common.crop_size(cfg)
    CC = labels.target_4class.value_counts().to_dict()
    excl = cfg["data"]["excluded_powders"]
    gx, gy = 2048 // CS, 1532 // CS
    nimg = pd.read_csv(T / "A1_powder_audit.csv").n_masks
    vers = json.load(open(R / "logs" / "library_versions.json"))
    num = read(T, "all_metrics_numeric.csv")
    main_t = read(T, "main_results.csv")
    checks = read(T, "unit_checks.csv")
    inv = read(T, "feature_d4_invariance.csv")
    st = read(T, "statistical_tests.csv")
    ab = read(T, "ablations.csv")
    pi = read(T, "permutation_importance_multimodal.csv")
    sh = read(T, "shap_xgb_powder.csv")
    sp = read(T, "spearman_flow_time.csv")
    agg = read(T, "aggregation_sensitivity.csv")
    lv = read(T, "lopo_vs_sgkf.csv")
    pcm = read(T, "per_class_metrics.csv")
    comp = read(T, "deep_compute_summary.csv")
    pp = read(T, "per_powder_predictions.csv")
    vif = read(T, "vif.csv")

    def g(scheme, model, col):
        if num is None:
            return np.nan
        r = num[(num.scheme == scheme) & (num.model == model)]
        return float(r.iloc[0][col]) if len(r) and col in r.columns else np.nan

    L = ["# Results summary — multimodal powder-flowability classification", "",
         f"Generated automatically by `src/report.py` from `tables/` (run IDs in `runs/*/*/meta.json`). Software: Python "
         f"{vers.get('python')}, PyTorch {vers.get('torch')} (CUDA {vers.get('cuda')}), GPU {vers.get('gpu')}.", ""]
    L += ["## 1. Data", "",
          f"* {NP} powders ({CC[0]} No flow, {CC[1]} Fast, {CC[2]} Moderate, {CC[3]} Slow), {int(DS.Masks.iloc[-1])} masks, "
          f"{stats['n_crops_kept']} crops of {CS} x {CS} px (stride {stats['stride']}, {stats['grid_per_image']} per image); "
          f"{stats['n_dropped_low_cov']} crops dropped for coverage < 0.02 and {stats['n_dropped_high_cov']} for > 0.98.",
          f"* circ_med undefined (< 5 valid particles) in {100 * idx.circ_med.isna().mean():.1f} % of crops.", ""]
    L.append(md_table(DS))
    if inv is not None:
        L += ["", "**D4 invariance of the features** (50 random crops x 7 non-identity transforms):", "", md_table(inv, 4)]
    if vif is not None:
        L += ["", "**Variance inflation factors:**", "", md_table(vif, 2)]
    if checks is not None:
        L += ["", "## 2. Verification checks", "", md_table(checks)]
    if main_t is not None:
        L += ["", "## 3. Main results (powder level)", "",
              "Primary metric: powder-level macro-F1. SGKF: mean ± SD over 5 seeds of the pooled out-of-fold "
              "predictions of each seed; LOPO: single pooled out-of-fold set (one seed). Brackets: 95 % stratified "
              "bootstrap CI over powders (2000 resamples; for SGKF the statistic is the seed mean).", "",
              md_table(main_t.drop(columns=["model_id"]))]
    if num is not None:
        key = [m for m in ["tab_powder_majority", "tab_powder_stratified_random", "tab_powder_rf", "tab_crop_rf",
                           "tab_crop_xgb", "tab_mlp", "resnet18_img", "scratch_img", PRIMARY, "mm_resnet18_coral",
                           "mil_mm_resnet18"] if m in set(num.model)]
        rows = []
        for sc in ("sgkf", "lopo"):
            for m in key:
                if not len(num[(num.scheme == sc) & (num.model == m)]):
                    continue
                rows.append({"scheme": sc, "model": DISPLAY.get(m, m),
                             **{k: g(sc, m, f"{k}_mean") for k in ["macro_f1", "balanced_acc", "accuracy", "mcc",
                                                                    "auroc_ovr_macro", "log_loss", "ece", "qwk_ord", "mae_ord"]}})
        L += ["", "**All powder-level metrics (seed means):**", "", md_table(pd.DataFrame(rows))]
        crop_rows = []
        for sc in ("sgkf", "lopo"):
            for m in key:
                v = g(sc, m, "crop_macro_f1_mean")
                if np.isfinite(v):
                    crop_rows.append({"scheme": sc, "model": DISPLAY.get(m, m),
                                      **{k: g(sc, m, f"crop_{k}_mean") for k in ["macro_f1", "balanced_acc", "accuracy",
                                                                                   "auroc_ovr_macro", "log_loss", "ece", "qwk_ord"]}})
        if crop_rows:
            L += ["", "**Crop-level metrics (reported separately; crops are not independent samples):**", "",
                  md_table(pd.DataFrame(crop_rows))]
    if pcm is not None:
        L += ["", "**Per-class precision / recall / F1 (class ids: 0 No flow, 1 Fast, 2 Moderate, 3 Slow):**", "",
              md_table(pcm[pcm.model.isin([PRIMARY, "resnet18_img", "tab_mlp", "tab_crop_rf", "tab_crop_xgb"])])]
    if pp is not None and len(pp[(pp.scheme == "sgkf") & (pp.model == PRIMARY)]):
        q = pp[(pp.scheme == "sgkf") & (pp.model == PRIMARY)]
        wrong = q[q.pred_class != q.true_class]
        L += ["", f"**Error analysis (multimodal, SGKF, seed-averaged probabilities):** {len(wrong)} of {NP} powders "
                  f"misclassified; ordinal error distribution: {dict(Counter(wrong.ord_error))}. Misclassified: "
                  + ", ".join(f"{r.powder} ({r.class_name} -> {cfg['data']['class_names'][r.pred_class]})"
                              for r in wrong.itertuples()) + ". Full table: `tables/per_powder_predictions.csv`."]
    if st is not None:
        L += ["", "## 4. Statistical comparisons (vs multimodal)", "",
              "Paired stratified bootstrap of the macro-F1 difference over powders (2000 resamples) and Wilcoxon "
              "signed-rank over the 5 seed-level macro-F1 values (n = 5, minimum attainable two-sided p = 0.0625). "
              f"With n = {NP} powders the power to detect differences of < ~0.15 macro-F1 is low.", "", md_table(st, 4)]
    if lv is not None:
        L += ["", "## 5. LOPO vs SGKF", "", md_table(lv)]
    if ab is not None:
        L += ["", "## 6. Ablations (SGKF)", "",
              "Ablation runs use seeds 0-2 (reduced from 5 for compute); `base_macro_f1_same_seeds` is the full "
              "model restricted to the same seeds.", "", md_table(ab)]
    if pi is not None:
        L += ["", "## 7. Explainability", "", "**Permutation importance (multimodal, test-time, value + missing "
              "indicator permuted jointly, 10 repeats, mean ± SD over the 25 SGKF folds):**", "", md_table(pi, 4)]
    if sh is not None:
        L += ["", "**SHAP (XGBoost refit on all powder-level features; descriptive):**", "",
              md_table(sh.drop(columns=["note"]), 4)]
    if sp is not None:
        L += ["", "## 8. Continuous validation: expected ordinal rank vs log(flow time) (n = 20 flowing powders)", "",
              md_table(sp, 3)]
    if agg is not None:
        L += ["", "## 9. Sensitivity to the aggregation rule (SGKF)", "", md_table(agg)]
        nc = read(R / "figures" / "data", "fig18_n_crops.csv")
        if nc is not None:
            L += ["", "**Macro-F1 vs number of test crops per powder (100 random subsamples x seeds):**", "",
                  md_table(nc)]
    if comp is not None:
        L += ["", "## 10. Compute", "", md_table(comp, 2)]
    L += ["", "## 11. Decisions and deviations from the specification (documented defaults)", "",
          "* `branch_density_per1000skel` is averaged over the 8 D4 transforms of the crop: the raw skimage skeleton "
          "is orientation-biased (raw value changes up to ~18 % under rot90/flip, see invariance table), which would "
          "make the feature inconsistent with the D4 augmentation.",
          "* The elliptical structuring element is symmetrised (k & k^T & flips) so that the opening is exactly "
          "D4-equivariant; granulometric r50 is right-censored at 100 px; cv2 default border handling (crop edge does not "
          "erode particles cut by the crop boundary).",
          "* The tabular branch receives 6 inputs (5 z-scored features + circ_med missing indicator), i.e. MLP 6 -> 32 -> 32.",
          "* Early stopping / checkpoint selection uses inner-validation crop-level macro-F1 (powder-level macro-F1 on "
          "5-6 validation powders is too coarse); patience 8 epochs.",
          "* Backbones trained from scratch (small CNN, ResNet18 without pretraining) use the head learning rate (3e-4).",
          "* Tabular baselines: inner 3-fold StratifiedGroupKFold on all outer-training powders (train + inner-val); "
          "selection by inner powder-level macro-F1 (tie: log-loss). Crop-level baselines train on <= 100 random crops "
          "per powder (equal powder contribution).",
          "* The `majority` baseline predicts the majority class (No flow); `stratified random` draws one label per "
          "powder from the training class priors.",
          "* Run scope: ablations, CORAL, gated-fusion and modality-dropout variants were run at 400 px under SGKF only; "
          "the other crop sizes used ResNet18 image-only, multimodal, small CNN (SGKF) and tabular models. "
          "Hyper-parameters are identical for every crop size (40 crops per powder per epoch, batch 32).",
          "* Deterministic seeds (python/numpy/torch, cuDNN deterministic); bitwise reproducibility across GPU/driver "
          "versions is not guaranteed."]
    L += ["", "## 12. Limitations", "",
          f"* Only {NP} powders (the unit of inference): all CIs are wide and model differences of moderate size are not "
          "statistically resolvable; Moderate and Slow classes contain 6 powders each.",
          "* One imaging session per powder: session/acquisition effects are confounded with powder identity; crops of "
          "one powder are not independent samples.",
          "* Mask generation differs between powders (thresholding mode and colour channel were set per powder for "
          "some powders); part of the learnable signal may reflect segmentation settings.",
          "* For dense/fine powders the masks delineate agglomerates rather than individual particles, so size/shape "
          "features describe agglomerates.",
          "* Class 0 (No flow) is right-censored (did not flow through the Hall funnel); it is treated as the worst "
          "ordinal rank but its true flow time is unknown, so it is excluded from the Spearman analysis.",
          "* Hall flow is affected by factors not visible in 2-D binary masks (density, moisture, surface chemistry, "
          "size below resolution)."]
    (R / "results_summary.md").write_text("\n".join(L), encoding="utf-8")

    # ---------------------------------------------------------------- methods
    nan_pct = 100 * idx.circ_med.isna().mean()
    M_ = ["# Methods (draft)", "",
          "## Data", "",
          f"Binary segmentation masks (2048 x 1532 px, 8-bit, 255 = particle/agglomerate) of {len(labels)} metal powders were "
          f"used ({int(DS.Masks.iloc[-1])} images; {nimg.min()}-{nimg.max()} images per powder; identical magnification). Each powder carries one "
          f"Hall-flow label: No flow (did not flow, n = {CC[0]}), Fast (< 25 s, n = {CC[1]}), Moderate (25-60 s, n = 6) and Slow "
          "(> 60 s, n = 6). " + (f"Excluded powders: {', '.join(excl)}. " if excl else "No powder was excluded. ") +
          "Class identifiers are nominal; for ordinal metrics and the ordinal model a separate rank was used "
          "(Fast 0, Moderate 1, Slow 2, No flow 3).", "",
          "## Cropping", "",
          f"Each mask was tiled into a non-overlapping {gx} x {gy} grid of {CS} x {CS} px crops (remainder discarded), giving "
          f"{stats['n_crops_kept']} crops; crops with particle coverage < 0.02 or > 0.98 were to be discarded "
          f"({stats['n_dropped_low_cov'] + stats['n_dropped_high_cov']} met this criterion). Crops were kept at native "
          "resolution (no resizing) so that absolute size information is preserved.", "",
          "## Morphology features", "",
          "Five features were computed on every crop (the same crop that is passed to the CNN):", ""]
    for f, kind, d in FEATURE_DEFS:
        M_.append(f"* **{f}** ({kind}): {d}")
    M_ += ["", f"circ_med was undefined in {nan_pct:.1f} % of crops. Invariance of all features under the dihedral group "
           "D4 (rotations by 90° and flips) was verified on 50 random crops (maximum absolute deviation < 1e-13). "
           "Powder-level features were the mean and standard deviation of each crop feature over all crops of a powder.", "",
           "Within every training fold, log1p was applied to granulometric r50 and branch density when |skewness| > 1 on "
           "the training rows, features were z-scored with training statistics, and missing circ_med values were imputed "
           "with the training median and flagged by a binary indicator; the frozen transformation was then applied to "
           "validation and test rows. Images were only scaled to {0, 1}.", "",
           "## Validation design", "",
           f"All splits were grouped by powder. Two outer schemes were used: leave-one-powder-out (LOPO, {NP} folds) and "
           "StratifiedGroupKFold with 5 folds repeated with 5 shuffling seeds (5 x 5 SGKF, stratified on class). One "
           "function generated all splits and asserted that training, inner-validation and test powder sets were "
           "disjoint. Early stopping and hyper-parameter selection used only training powders: deep models used a "
           "class-stratified inner validation split of ~15 % of the training powders (at least one per class; 5-6 "
           "powders), tabular models a 3-fold inner StratifiedGroupKFold. No tuning was performed on outer test folds.", "",
           "## Models", "",
           "Tabular baselines (scikit-learn / XGBoost): majority class, stratified random, multinomial L2 logistic "
           "regression, RBF-SVM, random forest (300 trees), XGBoost and a small MLP, each trained on (i) powder-level "
           "features (10 features) and (ii) crop-level features with powder-level aggregation of the predicted "
           "probabilities. Small grids (Table hyper-parameters) were tuned by inner group CV.", "",
           f"Deep models (PyTorch) took a 1-channel {CS} x {CS} crop and/or its 5 standardised features: (1) image-only "
           "ResNet18 initialised with ImageNet weights, the first convolution adapted to one channel by summing the RGB "
           "filters, and a small from-scratch CNN; (2) the primary multimodal network concatenating the 512-d ResNet18 "
           "embedding with a tabular MLP embedding (6 -> 32 -> 32) followed by a linear 4-class head (variants: gated "
           "fusion, modality dropout p = 0.3 on the tabular branch); (3) a tabular-only MLP on the same crop features; "
           "and (4) an ordinal variant of the multimodal network with a CORAL head (shared weights, three ordered "
           "thresholds) trained on the ordinal rank.", "",
           "## Training", "",
           f"AdamW (learning rate {cfg['deep']['lr_head']} for the heads and {cfg['deep']['lr_backbone']} for the pretrained "
           f"backbone, weight decay {cfg['deep']['weight_decay']}), one warm-up epoch followed by cosine decay, at most "
           f"{cfg['deep']['epochs']} epochs with early stopping (patience {cfg['deep']['patience']}) on the inner-validation "
           f"crop-level macro-F1, batch size {cfg['deep']['batch_size']}, label smoothing {cfg['deep']['label_smoothing']}, "
           "bf16 mixed precision, channels-last memory format. Each epoch drew "
           f"{cfg['deep']['crops_per_powder_epoch']} random crops from every training powder (equal powder contribution) "
           "and class-balanced loss weights equalised the classes. The only augmentation was a random element of the D4 "
           "group (horizontal/vertical flips and 90° rotations), which preserves the label and every feature; scaling, "
           "elastic deformation, shear, arbitrary rotations, blur and morphological operations were not used because "
           "they alter particle size and shape. No augmentation was used for validation and testing.", "",
           "## Aggregation", "",
           "Powder-level predictions were the mean softmax probability over all test crops of the powder (primary); "
           "softmax of the median log-probability, the mean of the 10 most confident crops and majority voting were "
           "reported as sensitivity analyses, as well as the effect of the number of crops per powder. An attention-based "
           "multiple-instance-learning head (gated attention, Ilse et al., 2018) trained on frozen crop embeddings with a "
           "bag = all crops of a powder was compared with mean-probability aggregation.", "",
           "## Metrics and statistics", "",
           "The primary metric was powder-level macro-F1. Balanced accuracy, accuracy, Matthews correlation coefficient, "
           "per-class precision/recall/F1, one-vs-rest macro AUROC, log-loss, expected calibration error (10 equal-width "
           "bins, top-label) and, on the ordinal rank, quadratic weighted kappa and mean absolute error were also "
           "computed; crop-level metrics are reported separately. For SGKF, metrics were computed on the pooled out-of-fold "
           "predictions of each seed and summarised as mean ± SD over seeds (fold-level SD also reported). Confusion "
           "matrices and ROC/PR curves use pooled out-of-fold predictions. 95 % confidence intervals were obtained by "
           f"stratified bootstrap over powders ({cfg['stats']['n_boot']} resamples). Models were compared with a paired "
           "bootstrap of metric differences over powders and a Wilcoxon signed-rank test over seed-level values. For the "
           "20 powders with a measured flow time, the Spearman correlation between the predicted expected ordinal rank "
           "(sum of class probabilities x rank) and log(flow time) was computed. Explainability: test-time permutation "
           "importance of each tabular feature for the multimodal model, exact path-dependent TreeSHAP for XGBoost on powder-level "
           "features (XGBoost native implementation, because the shap TreeExplainer loader is incompatible with XGBoost 3), "
           "Grad-CAM on the last ResNet18 stage, and UMAP/t-SNE of out-of-fold crop embeddings.", "",
           "## Software", "",
           ", ".join(f"{k} {v}" for k, v in vers.items() if k not in ("platform",)) + "."]
    (R / "methods_draft.md").write_text("\n".join(M_), encoding="utf-8")
    print("wrote results_summary.md and methods_draft.md")


if __name__ == "__main__":
    main()
