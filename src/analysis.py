"""Collect all saved predictions -> metrics, CIs, statistical tests, tables (CSV + LaTeX) and figure source data.

Usage: python src/analysis.py            (reads runs/, writes tables/ and figures/data/)
       python src/analysis.py --best     (prints the best deep model under SGKF, used to choose the LOPO runs)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

import common
import metrics as M

PRIMARY = "mm_resnet18"
DEEP_MAIN = ["tab_mlp", "resnet18_img", "scratch_img", "mm_resnet18", "mm_resnet18_coral", "mm_resnet18_gated",
             "mm_resnet18_moddrop", "mm_scratch"]
TAB_NAMES = {"logreg": "Logistic regression", "svm_rbf": "SVM-RBF", "rf": "Random forest", "xgb": "XGBoost",
             "mlp": "MLP", "et": "Extra trees", "hgb": "HistGradientBoosting", "lda": "LDA (shrinkage)",
             "gnb": "Gaussian naive Bayes", "knn": "k-NN", "logreg_wide": "Logistic regression (wide grid)",
             "svm_wide": "SVM-RBF (wide grid)", "rf_wide": "Random forest (wide grid)"}
TAB_MODELS = list(TAB_NAMES)
DISPLAY = {
    "tab_powder_majority": "Majority class", "tab_powder_stratified_random": "Stratified random",
    **{f"tab_powder_{m}": f"{n} (powder features)" for m, n in TAB_NAMES.items()},
    **{f"tab_crop_{m}": f"{n} (crop features)" for m, n in TAB_NAMES.items()},
    "tab_mlp": "Tabular MLP (deep, crop features)", "resnet18_img": "ResNet18 image-only",
    "scratch_img": "Small CNN image-only", "mm_resnet18": "Multimodal ResNet18 + MLP",
    "mm_scratch": "Multimodal small CNN + MLP", "mm_resnet18_coral": "Multimodal CORAL (ordinal)",
    "mm_resnet18_gated": "Multimodal gated fusion", "mm_resnet18_moddrop": "Multimodal + modality dropout",
    "mil_mm_resnet18": "Multimodal embeddings + attention MIL", "mil_resnet18_img": "ResNet18 embeddings + attention MIL",
}
GROUP = {"tab_powder_majority": "Baseline", "tab_powder_stratified_random": "Baseline"}


def group_of(m):
    if m in GROUP:
        return GROUP[m]
    if m.startswith("tab_powder") or m.startswith("tab_crop") or m.startswith("tab_mlp"):
        return "Tabular"
    if m.startswith("mm_") or m.startswith("mil_mm"):
        return "Multimodal"
    return "Image-only"


# ----------------------------------------------------------------------------- loading
def runs_root(cfg):
    return Path(cfg["paths"]["out_root"]) / "runs"


def list_models(cfg, scheme):
    d = runs_root(cfg) / scheme
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []


def load_preds(cfg, scheme, model, complete_only=True):
    """Return (df, level). level 'crop' (has crop_id >= 0) or 'powder'. For SGKF keep only complete seeds."""
    d = runs_root(cfg) / scheme / model
    files = sorted(d.glob("preds_seed*.csv")) + sorted(d.glob("seed*_fold*/preds.csv"))
    if not files:
        return None, None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if complete_only:
        keep = [s for s, g in df.groupby("seed") if g.powder.nunique() == common.n_powders(cfg)]
        df = df[df.seed.isin(keep)]
        if df.empty:
            return None, None
    level = "crop" if (df["crop_id"] >= 0).any() else "powder"
    return df, level


def powder_table(df, level, rule="mean_prob"):
    if level == "powder":
        return df[["seed", "fold", "powder", "y_true"] + M.PCOLS].copy()
    out = []
    for (s, f), g in df.groupby(["seed", "fold"]):
        a = M.aggregate_powder(g, rule)
        a.insert(0, "fold", f)
        a.insert(0, "seed", s)
        out.append(a)
    return pd.concat(out, ignore_index=True)


def seed_matrices(pw, powders):
    """list over seeds of (n_powders x 4) probability matrices in the given powder order."""
    mats = []
    for s, g in pw.groupby("seed"):
        g = g.set_index("powder").loc[powders]
        mats.append(g[M.PCOLS].to_numpy())
    return mats


# ----------------------------------------------------------------------------- metrics per model
def evaluate_model(cfg, scheme, model, labels, rule="mean_prob", n_boot=None):
    df, level = load_preds(cfg, scheme, model)
    if df is None:
        return None
    n_boot = n_boot or cfg["stats"]["n_boot"]
    pw = powder_table(df, level, rule)
    powders = labels.powder.tolist()
    y = labels.set_index("powder").loc[powders, "target_4class"].to_numpy()
    mats = seed_matrices(pw, powders)
    per_seed = pd.DataFrame([M.all_metrics(y, P, cfg["stats"]["ece_bins"]) for P in mats])
    row = {"scheme": scheme, "model": model, "display": DISPLAY.get(model, model), "group": group_of(model),
           "level": level, "n_seeds": len(mats)}
    for k in per_seed.columns:
        row[f"{k}_mean"] = per_seed[k].mean()
        row[f"{k}_sd"] = per_seed[k].std(ddof=1) if len(mats) > 1 else np.nan
    for name, fn in [("macro_f1", M.macro_f1_fn), ("balanced_acc", M.bacc_fn), ("qwk_ord", M.qwk_fn)]:
        _, lo, hi = M.boot_ci_multi(y, mats, fn, n_boot, cfg["stats"]["boot_seed"])
        row[f"{name}_ci_lo"], row[f"{name}_ci_hi"] = lo, hi
    if scheme == "sgkf":  # fold-level spread within seeds
        ff = []
        for (s, f), g in pw.groupby(["seed", "fold"]):
            ff.append(M.macro_f1_fn(g.y_true.to_numpy(), g[M.PCOLS].to_numpy()))
        row["macro_f1_fold_mean"], row["macro_f1_fold_sd"] = float(np.mean(ff)), float(np.std(ff, ddof=1))
    if level == "crop":
        cm = []
        for s, g in df.groupby("seed"):
            cm.append(M.all_metrics(g.y_true.to_numpy(), g[M.PCOLS].to_numpy(), cfg["stats"]["ece_bins"], False))
        cm = pd.DataFrame(cm)
        for k in ["macro_f1", "balanced_acc", "accuracy", "mcc", "auroc_ovr_macro", "log_loss", "ece", "qwk_ord",
                  "mae_ord"]:
            row[f"crop_{k}_mean"] = cm[k].mean()
            row[f"crop_{k}_sd"] = cm[k].std(ddof=1) if len(cm) > 1 else np.nan
    return row, pw, mats, y, df, level


def fmt(m, s=None, lo=None, hi=None, nd=3):
    t = f"{m:.{nd}f}"
    if s is not None and np.isfinite(s):
        t += f" ± {s:.{nd}f}"
    if lo is not None and np.isfinite(lo):
        t += f" [{lo:.{nd}f}, {hi:.{nd}f}]"
    return t


def to_latex(df, path, caption, label):
    with open(path, "w", encoding="utf-8") as f:
        f.write(df.to_latex(index=False, escape=True, caption=caption, label=label, longtable=len(df) > 25))


# ----------------------------------------------------------------------------- main analysis
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--best", action="store_true")
    ap.add_argument("--n-boot", type=int, default=None)
    a = ap.parse_args()
    cfg = common.load_config(a.config)
    log = common.get_logger(cfg, "analysis")
    labels = common.load_labels(cfg)
    T = common.out_dir(cfg, "tables")
    FD = common.out_dir(cfg, "figures", "data")
    powders = labels.powder.tolist()

    if a.best:
        res = []
        for m in DEEP_MAIN:
            r = evaluate_model(cfg, "sgkf", m, labels, n_boot=10)
            if r and r[0]["n_seeds"] == len(cfg["splits"]["sgkf_seeds"]):
                res.append((round(float(r[0]["macro_f1_mean"]), 4), m))
        print(sorted(res, reverse=True))
        return

    results, cache = [], {}
    for scheme in ["sgkf", "lopo"]:
        for m in list_models(cfg, scheme):
            if m == "tab_crop_majority" or m == "tab_crop_stratified_random":
                continue
            r = evaluate_model(cfg, scheme, m, labels, n_boot=a.n_boot)
            if r is None:
                continue
            results.append(r[0])
            cache[(scheme, m)] = r
            log.info("%s %-40s macro-F1 %.3f ± %.3f  [%.3f, %.3f]", scheme, m, r[0]["macro_f1_mean"],
                     r[0].get("macro_f1_sd", np.nan), r[0]["macro_f1_ci_lo"], r[0]["macro_f1_ci_hi"])
    R = pd.DataFrame(results)
    R.to_csv(T / "all_results_long.csv", index=False)

    is_ablation = R.model.str.contains("__")
    main_r = R[~is_ablation].copy()

    # ---- main results table (one row per model, SGKF and LOPO side by side)
    rows = []
    order = (["tab_powder_majority", "tab_powder_stratified_random"] + [f"tab_powder_{m}" for m in TAB_MODELS] +
             [f"tab_crop_{m}" for m in TAB_MODELS] + DEEP_MAIN + ["mil_resnet18_img", "mil_mm_resnet18"])
    for m in [o for o in order if o in set(main_r.model)]:
        row = {"Model": DISPLAY.get(m, m), "Group": group_of(m), "model_id": m}
        for sc, tag in [("sgkf", "SGKF 5x5"), ("lopo", "LOPO")]:
            r = main_r[(main_r.model == m) & (main_r.scheme == sc)]
            if len(r):
                r = r.iloc[0]
                row[f"{tag} macro-F1"] = fmt(r.macro_f1_mean, r.macro_f1_sd if sc == "sgkf" else None,
                                             r.macro_f1_ci_lo, r.macro_f1_ci_hi)
                row[f"{tag} bal. acc."] = fmt(r.balanced_acc_mean, r.balanced_acc_sd if sc == "sgkf" else None)
                row[f"{tag} MCC"] = fmt(r.mcc_mean, r.mcc_sd if sc == "sgkf" else None)
                row[f"{tag} AUROC"] = fmt(r.auroc_ovr_macro_mean, None)
                row[f"{tag} QWK"] = fmt(r.qwk_ord_mean, None)
                row[f"{tag} log-loss"] = fmt(r.log_loss_mean, None)
        rows.append(row)
    MT = pd.DataFrame(rows)
    MT.to_csv(T / "main_results.csv", index=False)
    to_latex(MT.drop(columns=["model_id"]), T / "main_results.tex",
             "Powder-level performance (mean ± SD over seeds for SGKF; [95% stratified bootstrap CI over powders]).",
             "tab:main")

    # full numeric table for every metric
    keep = ["scheme", "model", "display", "group", "level", "n_seeds"] + [c for c in R.columns if c.endswith(("_mean", "_sd", "_lo", "_hi"))]
    R[keep].to_csv(T / "all_metrics_numeric.csv", index=False)

    # ---- per-class metrics for main deep models
    pcs = []
    for (sc, m), r in cache.items():
        if "__" in m:
            continue
        d = {"scheme": sc, "model": m}
        for c in range(4):
            for k in ("precision", "recall", "f1"):
                d[f"{k}_c{c}"] = r[0].get(f"{k}_c{c}_mean")
        pcs.append(d)
    pd.DataFrame(pcs).to_csv(T / "per_class_metrics.csv", index=False)

    # ---- figure source data: model comparison (fig 6)
    fig6 = main_r[["scheme", "model", "display", "group", "macro_f1_mean", "macro_f1_sd", "macro_f1_ci_lo",
                   "macro_f1_ci_hi", "balanced_acc_mean", "balanced_acc_ci_lo", "balanced_acc_ci_hi"]]
    fig6.to_csv(FD / "fig06_model_comparison.csv", index=False)

    # ---- per-powder table + confusion + ROC/PR + calibration for key models
    key = [m for m in ["mm_resnet18", "resnet18_img", "tab_mlp", "mm_resnet18_coral", "tab_crop_rf", "tab_powder_rf",
                       "mil_mm_resnet18", "scratch_img"] if ("sgkf", m) in cache]
    lab = labels.set_index("powder")
    pp_rows, cm_rows, roc_rows, pr_rows, cal_rows, sp_rows, heat_rows = [], [], [], [], [], [], []
    for sc in ["sgkf", "lopo"]:
        for m in key:
            if (sc, m) not in cache:
                continue
            row, pw, mats, y, df, level = cache[(sc, m)]
            Pm = np.mean(mats, 0)  # seed-averaged probabilities per powder (for the per-powder table / heatmap)
            for i, p in enumerate(powders):
                pred = int(Pm[i].argmax())
                pp_rows.append({"scheme": sc, "model": m, "powder": p, "true_class": int(y[i]),
                                "class_name": lab.loc[p, "class_name"], "flow_rate_s": lab.loc[p, "flow_rate_s"],
                                "pred_class": pred, **{f"p{c}": Pm[i, c] for c in range(4)},
                                "ord_error": int(M.ORD_RANK[pred] - M.ORD_RANK[y[i]]),
                                "expected_rank": float(M.expected_rank(Pm[i])),
                                "n_seeds_correct": int(sum(P[i].argmax() == y[i] for P in mats)), "n_seeds": len(mats)})
            # pooled OOF over seeds
            Pall = np.vstack(mats)
            yall = np.tile(y, len(mats))
            cmx = confusion_matrix(yall, Pall.argmax(1), labels=[0, 1, 2, 3])
            for i in range(4):
                for j in range(4):
                    cm_rows.append({"scheme": sc, "model": m, "true": i, "pred": j, "count": int(cmx[i, j]),
                                    "row_frac": cmx[i, j] / max(1, cmx[i].sum())})
            for c in range(4):
                fpr, tpr, _ = roc_curve(yall == c, Pall[:, c])
                prc, rec, _ = precision_recall_curve(yall == c, Pall[:, c])
                roc_rows += [{"scheme": sc, "model": m, "class": c, "fpr": a_, "tpr": b_} for a_, b_ in zip(fpr, tpr)]
                pr_rows += [{"scheme": sc, "model": m, "class": c, "recall": a_, "precision": b_,
                             "prevalence": float((yall == c).mean())} for a_, b_ in zip(rec, prc)]
            # calibration (top-label reliability), powder level and crop level
            for lvl, (yy, PP) in {"powder": (yall, Pall),
                                  **({"crop": (df.y_true.to_numpy(), df[M.PCOLS].to_numpy())} if level == "crop" else {})}.items():
                conf, pred = PP.max(1), PP.argmax(1)
                bins = np.linspace(0, 1, 11)
                for lo, hi in zip(bins[:-1], bins[1:]):
                    mm = (conf > lo) & (conf <= hi)
                    if mm.any():
                        cal_rows.append({"scheme": sc, "model": m, "level": lvl, "bin_lo": lo, "bin_hi": hi,
                                         "n": int(mm.sum()), "mean_conf": conf[mm].mean(),
                                         "accuracy": (pred[mm] == yy[mm]).mean(), "ece": M.ece(yy, PP)})
            # Spearman: expected ordinal rank vs log flow time (classes 1-3, n=20)
            msk = labels.flow_rate_s.notna().to_numpy()
            lt = np.log(labels.flow_rate_s.to_numpy()[msk])
            rho_seed = [spearmanr(M.expected_rank(P[msk]), lt)[0] for P in mats]
            er = M.expected_rank(Pm[msk])
            rho, pval = spearmanr(er, lt)
            rng = np.random.default_rng(0)
            boots = []
            for _ in range(cfg["stats"]["n_boot"]):
                ii = rng.integers(0, msk.sum(), msk.sum())
                if len(set(lt[ii])) > 2:
                    boots.append(spearmanr(er[ii], lt[ii])[0])
            sp_rows.append({"scheme": sc, "model": m, "n": int(msk.sum()), "spearman_rho_seedavg_probs": rho,
                            "p_value": pval, "ci_lo": np.nanpercentile(boots, 2.5), "ci_hi": np.nanpercentile(boots, 97.5),
                            "rho_per_seed_mean": float(np.mean(rho_seed)),
                            "rho_per_seed_sd": float(np.std(rho_seed, ddof=1)) if len(rho_seed) > 1 else np.nan})
    PP = pd.DataFrame(pp_rows)
    PP.to_csv(T / "per_powder_predictions.csv", index=False)
    pm = PP[(PP.scheme == "sgkf") & (PP.model == PRIMARY)] if len(PP) else PP
    if len(pm):
        to_latex(pm[["powder", "class_name", "flow_rate_s", "pred_class", "p0", "p1", "p2", "p3", "ord_error",
                     "n_seeds_correct"]].round(3), T / "per_powder_predictions.tex",
                 "Per-powder out-of-fold predictions of the multimodal model (SGKF, probabilities averaged over 5 seeds).",
                 "tab:perpowder")
    PP.to_csv(FD / "fig13_per_powder_probabilities.csv", index=False)
    pd.DataFrame(cm_rows).to_csv(FD / "fig07_confusion_matrices.csv", index=False)
    pd.DataFrame(roc_rows).to_csv(FD / "fig08_roc_curves.csv", index=False)
    pd.DataFrame(pr_rows).to_csv(FD / "fig08_pr_curves.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(FD / "fig14_calibration.csv", index=False)
    SP = pd.DataFrame(sp_rows)
    SP.to_csv(T / "spearman_flow_time.csv", index=False)
    if len(PP):
        sc16 = PP[PP.flow_rate_s.notna()][["scheme", "model", "powder", "true_class", "flow_rate_s", "expected_rank"]]
        sc16.to_csv(FD / "fig16_expected_rank_vs_flowtime.csv", index=False)

    # ---- statistical tests: every model vs primary (SGKF and LOPO)
    st = []
    for sc in ["sgkf", "lopo"]:
        if (sc, PRIMARY) not in cache:
            continue
        _, _, mA_all, y, dfA, _ = cache[(sc, PRIMARY)]
        seedsA = sorted(dfA.seed.unique())
        for (sc2, m), r in cache.items():
            if sc2 != sc or m == PRIMARY:
                continue
            # compare on the seeds both models share (ablations use 3 of the 5 seeds)
            seedsB = sorted(r[4].seed.unique())
            common_seeds = [s for s in seedsA if s in seedsB]
            mA = [P for s, P in zip(seedsA, mA_all) if s in common_seeds]
            mB = [P for s, P in zip(seedsB, r[2]) if s in common_seeds]
            d, lo, hi, p = M.paired_boot_diff(y, mA, mB, M.macro_f1_fn, cfg["stats"]["n_boot"], cfg["stats"]["boot_seed"])
            row = {"scheme": sc, "model_A": PRIMARY, "model_B": m, "seeds": ";".join(map(str, common_seeds)),
                   "delta_macro_f1": d, "ci_lo": lo, "ci_hi": hi, "p_paired_bootstrap": p}
            if sc == "sgkf" and len(mA) == len(mB) and len(mA) >= 5:
                a_ = [M.macro_f1_fn(y, P) for P in mA]
                b_ = [M.macro_f1_fn(y, P) for P in mB]
                try:
                    row["p_wilcoxon_seeds"] = wilcoxon(a_, b_).pvalue
                except ValueError:
                    row["p_wilcoxon_seeds"] = np.nan
            st.append(row)
    ST = pd.DataFrame(st)
    ST.to_csv(T / "statistical_tests.csv", index=False)
    if len(ST):
        to_latex(ST.round(4), T / "statistical_tests.tex",
                 "Paired comparisons against the multimodal model (macro-F1 difference A-B, paired stratified "
                 "bootstrap over powders, 2000 resamples; Wilcoxon signed-rank over 5 seed-level means, minimum "
                 "attainable two-sided p = 0.0625).", "tab:stats")

    # ---- LOPO vs SGKF table for each model class
    lv = []
    for m in sorted(set(main_r.model)):
        a_ = main_r[(main_r.model == m) & (main_r.scheme == "sgkf")]
        b_ = main_r[(main_r.model == m) & (main_r.scheme == "lopo")]
        if len(a_) and len(b_):
            lv.append({"Model": DISPLAY.get(m, m), "Group": group_of(m),
                       "SGKF macro-F1": fmt(a_.iloc[0].macro_f1_mean, a_.iloc[0].macro_f1_sd),
                       "LOPO macro-F1": fmt(b_.iloc[0].macro_f1_mean, None, b_.iloc[0].macro_f1_ci_lo, b_.iloc[0].macro_f1_ci_hi),
                       "SGKF bal. acc.": fmt(a_.iloc[0].balanced_acc_mean), "LOPO bal. acc.": fmt(b_.iloc[0].balanced_acc_mean)})
    LV = pd.DataFrame(lv)
    LV.to_csv(T / "lopo_vs_sgkf.csv", index=False)
    if len(LV):
        to_latex(LV, T / "lopo_vs_sgkf.tex", "LOPO versus 5x5 SGKF powder-level performance.", "tab:lopo_sgkf")

    # ---- ablations
    ab = []
    for sc, m in cache:
        if sc != "sgkf":
            continue
        base = m.split("__")[0]
        if "__" not in m and m not in ("resnet18_img", "tab_mlp", "mm_resnet18", "scratch_img", "mm_scratch"):
            continue
        r = cache[(sc, m)][0]
        mods = m.split("__")[1:] if "__" in m else []
        ab.append({"model": m, "base": base, "modifier": "+".join(mods) if mods else "none",
                   "n_seeds": r["n_seeds"], "macro_f1_mean": r["macro_f1_mean"], "macro_f1_sd": r["macro_f1_sd"],
                   "macro_f1_ci_lo": r["macro_f1_ci_lo"], "macro_f1_ci_hi": r["macro_f1_ci_hi"],
                   "balanced_acc_mean": r["balanced_acc_mean"], "qwk_ord_mean": r["qwk_ord_mean"]})
    AB = pd.DataFrame(ab)
    if len(AB):
        # seed-matched reference: ablations may use fewer seeds -> also report the primary on the same seeds
        ref_rows = []
        for m in AB.model:
            df_, lvl_ = load_preds(cfg, "sgkf", m)
            seeds = sorted(df_.seed.unique())
            base = m.split("__")[0]
            dfb, lb = load_preds(cfg, "sgkf", base)
            if dfb is None:
                ref_rows.append(np.nan)
                continue
            dfb = dfb[dfb.seed.isin(seeds)]
            mats_b = seed_matrices(powder_table(dfb, lb), powders)
            ref_rows.append(np.mean([M.macro_f1_fn(labels.target_4class.to_numpy(), P) for P in mats_b]) if mats_b else np.nan)
        AB["base_macro_f1_same_seeds"] = ref_rows
        AB["delta_vs_base"] = AB.macro_f1_mean - AB.base_macro_f1_same_seeds
        AB.to_csv(T / "ablations.csv", index=False)
        AB.to_csv(FD / "fig09_ablations.csv", index=False)
        to_latex(AB.round(3), T / "ablations.tex", "Ablations under SGKF (powder-level macro-F1).", "tab:ablations")

    # ---- aggregation-rule sensitivity + number of crops per powder (fig 18)
    agg_rows, ncrop_rows = [], []
    for m in [k for k in ["mm_resnet18", "resnet18_img", "tab_mlp", "mm_resnet18_coral", "tab_crop_rf"] if ("sgkf", k) in cache]:
        df, level = cache[("sgkf", m)][4], cache[("sgkf", m)][5]
        y = labels.target_4class.to_numpy()
        for rule in ["mean_prob", "median_logit", "topk_mean", "majority_vote"]:
            mats = seed_matrices(powder_table(df, level, rule), powders)
            vals = [M.macro_f1_fn(y, P) for P in mats]
            _, lo, hi = M.boot_ci_multi(y, mats, M.macro_f1_fn, 500, 1)
            agg_rows.append({"model": m, "rule": rule, "macro_f1_mean": np.mean(vals), "macro_f1_sd": np.std(vals, ddof=1),
                             "ci_lo": lo, "ci_hi": hi,
                             "balanced_acc_mean": np.mean([M.bacc_fn(y, P) for P in mats])})
        rng = np.random.default_rng(7)
        groups = {(s, p): g[M.PCOLS].to_numpy() for (s, p), g in df.groupby(["seed", "powder"])}
        yv = labels.set_index("powder").target_4class
        for k in [1, 2, 3, 5, 10, 20, 50, 100, 200]:
            vals = []
            for rep in range(100):
                for s in sorted(df.seed.unique()):
                    P = np.vstack([groups[(s, p)][rng.choice(len(groups[(s, p)]), min(k, len(groups[(s, p)])),
                                                             replace=False)].mean(0) for p in powders])
                    vals.append(M.macro_f1_fn(yv.loc[powders].to_numpy(), P))
            ncrop_rows.append({"model": m, "n_crops": k, "macro_f1_mean": np.mean(vals),
                               "macro_f1_p025": np.percentile(vals, 2.5), "macro_f1_p975": np.percentile(vals, 97.5)})
    pd.DataFrame(agg_rows).to_csv(T / "aggregation_sensitivity.csv", index=False)
    pd.DataFrame(agg_rows).to_csv(FD / "fig18_aggregation_rules.csv", index=False)
    pd.DataFrame(ncrop_rows).to_csv(FD / "fig18_n_crops.csv", index=False)

    # ---- learning curves (fig 15)
    lc = []
    for m in ["mm_resnet18", "resnet18_img", "tab_mlp", "scratch_img"]:
        for h in (runs_root(cfg) / "sgkf" / m).glob("seed*_fold*/history.csv"):
            d = pd.read_csv(h)
            d["model"], d["run"] = m, h.parent.name
            lc.append(d)
    if lc:
        LC = pd.concat(lc)
        LC.to_csv(FD / "fig15_learning_curves_raw.csv", index=False)
        LC.groupby(["model", "epoch"]).agg(
            n_runs=("run", "size"), train_loss=("train_loss", "mean"), train_loss_sd=("train_loss", "std"),
            val_loss=("val_loss", "mean"), val_loss_sd=("val_loss", "std"),
            train_acc=("train_acc", "mean"), val_crop_macro_f1=("val_crop_macro_f1", "mean"),
            val_crop_macro_f1_sd=("val_crop_macro_f1", "std"), val_powder_macro_f1=("val_powder_macro_f1", "mean"),
        ).reset_index().to_csv(FD / "fig15_learning_curves.csv", index=False)
        be = []
        for meta in (runs_root(cfg)).glob("*/*/seed*_fold*/meta.json"):
            mm_ = json.load(open(meta))
            be.append({"scheme": meta.parent.parent.parent.name, "model": meta.parent.parent.name,
                       "run": meta.parent.name, "best_epoch": mm_["best_epoch"], "epochs_run": mm_["epochs_run"],
                       "sec_per_epoch": mm_["sec_per_epoch"], "log1p_cols": ";".join(mm_.get("log1p_cols", []))})
        BE = pd.DataFrame(be)
        BE.to_csv(T / "deep_run_summary.csv", index=False)
        BE.groupby(["scheme", "model"]).agg(n_folds=("run", "size"), best_epoch_mean=("best_epoch", "mean"),
                                            epochs_run_mean=("epochs_run", "mean"),
                                            sec_per_epoch=("sec_per_epoch", "mean")).reset_index().to_csv(
            T / "deep_compute_summary.csv", index=False)
    log.info("analysis written to %s", T)


if __name__ == "__main__":
    main()
