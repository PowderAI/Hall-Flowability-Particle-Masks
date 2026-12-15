"""Compare results across crop sizes (one finished output tree per size).

Usage: python src/compare_crop_sizes.py --configs configs/crop224.yaml configs/crop400.yaml configs/crop512.yaml
Writes comparison/ (tables CSV + LaTeX, figure PNG/PDF/SVG + source data, comparison_summary.md).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import analysis as A
import common
import figstyle as S
import metrics as M
from report import md_table

FIG_KEY = ["tab_powder_rf", "tab_crop_rf", "tab_crop_xgb", "tab_crop_et", "tab_crop_hgb", "tab_mlp", "scratch_img",
           "resnet18_img", "mm_resnet18"]
KEY = (["tab_powder_majority"] + [f"tab_powder_{m}" for m in A.TAB_MODELS] + [f"tab_crop_{m}" for m in A.TAB_MODELS] +
       ["tab_mlp", "scratch_img", "resnet18_img", "mm_resnet18"])
_PAL = [S.OKABE_ITO[k] for k in ("skyblue", "blue", "vermillion", "orange", "green", "purple", "yellow")]
COLORS = {s_: _PAL[i] for i, s_ in enumerate([224, 400, 512, 640, 768, 1024])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--reference", type=int, default=400)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=None, help="output folder (default: <parent of first out_root>/comparison)")
    a = ap.parse_args()
    cfgs = {common.crop_size(c): c for c in (common.load_config(p) for p in a.configs)}
    sizes = sorted(cfgs)
    out = Path(a.out) if a.out else Path(cfgs[sizes[0]]["paths"]["out_root"]).parent / "comparison"
    (out / "figures" / "data").mkdir(parents=True, exist_ok=True)
    labels = common.load_labels(cfgs[sizes[0]])
    powders = labels.powder.tolist()
    y = labels.target_4class.to_numpy()

    # ---------------------------------------------------------------- data / compute per size
    ds = []
    for s in sizes:
        c = cfgs[s]
        R = Path(c["paths"]["out_root"])
        st = json.load(open(R / "cache" / "crop_stats.json"))
        feats = pd.read_csv(R / "cache" / "crop_features.csv")
        comp = R / "tables" / "deep_compute_summary.csv"
        comp = pd.read_csv(comp) if comp.exists() else pd.DataFrame()
        row = {"crop_px": s, "crops_per_image": st["grid_per_image"], "n_crops": st["n_crops_kept"],
               "dropped_low_cov": st["n_dropped_low_cov"], "dropped_high_cov": st["n_dropped_high_cov"],
               "image_area_used_pct": round(100 * st["grid_per_image"] * s * s / (2048 * 1532), 1),
               "crops_per_powder_median": int(feats.groupby("powder").size().median()),
               "circ_med_nan_pct": round(100 * feats.circ_med.isna().mean(), 1)}
        for m in ("resnet18_img", "mm_resnet18"):
            r = comp[(comp.get("scheme") == "sgkf") & (comp.get("model") == m)] if len(comp) else comp
            if len(r):
                row[f"{m}_sec_per_epoch"] = round(float(r.sec_per_epoch.iloc[0]), 2)
                row[f"{m}_best_epoch_mean"] = round(float(r.best_epoch_mean.iloc[0]), 1)
        ds.append(row)
    DS = pd.DataFrame(ds)
    DS.to_csv(out / "data_by_crop_size.csv", index=False)

    # ---------------------------------------------------------------- metrics per size/model/scheme
    rows, mats = [], {}
    for s in sizes:
        for sc in ("sgkf", "lopo"):
            for m in KEY:
                r = A.evaluate_model(cfgs[s], sc, m, labels, n_boot=a.n_boot)
                if r is None:
                    continue
                res, pw, mm, _, df, level = r
                mats[(s, sc, m)] = (mm, sorted(df.seed.unique()))
                rows.append({"crop_px": s, "scheme": sc, "model": m, "display": A.DISPLAY.get(m, m),
                             "n_seeds": res["n_seeds"], **{k: res.get(k) for k in [
                                 "macro_f1_mean", "macro_f1_sd", "macro_f1_ci_lo", "macro_f1_ci_hi",
                                 "balanced_acc_mean", "balanced_acc_sd", "mcc_mean", "auroc_ovr_macro_mean",
                                 "qwk_ord_mean", "log_loss_mean", "ece_mean", "crop_macro_f1_mean"]}})
    L = pd.DataFrame(rows)
    L.to_csv(out / "metrics_by_crop_size_long.csv", index=False)
    L.to_csv(out / "figures" / "data" / "fig_crop_size_comparison.csv", index=False)

    wide = []
    for m in KEY:
        r = {"Model": A.DISPLAY.get(m, m)}
        for s in sizes:
            for sc, tag in (("sgkf", "SGKF"), ("lopo", "LOPO")):
                q = L[(L.crop_px == s) & (L.scheme == sc) & (L.model == m)]
                if len(q):
                    q = q.iloc[0]
                    r[f"{s} px {tag}"] = A.fmt(q.macro_f1_mean, q.macro_f1_sd if sc == "sgkf" else None,
                                               q.macro_f1_ci_lo, q.macro_f1_ci_hi)
        wide.append(r)
    W = pd.DataFrame(wide)
    W.to_csv(out / "macro_f1_by_crop_size.csv", index=False)
    with open(out / "macro_f1_by_crop_size.tex", "w", encoding="utf-8") as f:
        f.write(W.to_latex(index=False, caption="Powder-level macro-F1 by crop size (SGKF mean ± SD over 5 seeds "
                                                "[95 % bootstrap CI]; LOPO one seed).", label="tab:cropsize"))

    # ---------------------------------------------------------------- paired tests vs reference size
    tests = []
    ref = a.reference
    for m in KEY:
        for sc in ("sgkf", "lopo"):
            if (ref, sc, m) not in mats:
                continue
            mA, seA = mats[(ref, sc, m)]
            for s in sizes:
                if s == ref or (s, sc, m) not in mats:
                    continue
                mB, seB = mats[(s, sc, m)]
                common_seeds = [x for x in seA if x in seB]
                PA = [P for x, P in zip(seA, mA) if x in common_seeds]
                PB = [P for x, P in zip(seB, mB) if x in common_seeds]
                d, lo, hi, p = M.paired_boot_diff(y, PB, PA, M.macro_f1_fn, a.n_boot, 0)
                row = {"model": m, "scheme": sc, "size_B": s, "size_A_ref": ref, "delta_macro_f1_B_minus_A": d,
                       "ci_lo": lo, "ci_hi": hi, "p_paired_bootstrap": p}
                if len(PA) >= 5:
                    try:
                        row["p_wilcoxon_seeds"] = wilcoxon([M.macro_f1_fn(y, P) for P in PB],
                                                           [M.macro_f1_fn(y, P) for P in PA]).pvalue
                    except ValueError:
                        row["p_wilcoxon_seeds"] = np.nan
                tests.append(row)
    TT = pd.DataFrame(tests)
    TT.to_csv(out / "paired_tests_vs_reference_size.csv", index=False)

    # ---------------------------------------------------------------- figure
    S.setup()
    fig, axs = plt.subplots(1, 2, figsize=(S.DOUBLE, 75 * S.MM), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axs[0]
    w = 0.8 / len(sizes)
    for k, s in enumerate(sizes):
        for i, m in enumerate(FIG_KEY):
            q = L[(L.crop_px == s) & (L.scheme == "sgkf") & (L.model == m)]
            if not len(q):
                continue
            q = q.iloc[0]
            x = i + (k - (len(sizes) - 1) / 2) * w
            ax.bar(x, q.macro_f1_mean, width=w * 0.95, color=COLORS.get(s, "0.5"), label=f"{s} px" if i == 0 else None)
            ax.errorbar(x, q.macro_f1_mean, yerr=[[q.macro_f1_mean - q.macro_f1_ci_lo], [q.macro_f1_ci_hi - q.macro_f1_mean]],
                        fmt="none", ecolor="0.2", elinewidth=0.6, capsize=1.2)
            lq = L[(L.crop_px == s) & (L.scheme == "lopo") & (L.model == m)]
            if len(lq):
                ax.scatter(x, lq.macro_f1_mean.iloc[0], marker="D", s=9, color="black", zorder=4,
                           label="LOPO" if (i == FIG_KEY.index("mm_resnet18") and k == 0) else None)
    short = {"tab_powder_rf": "RF\n(powder)", "tab_crop_rf": "RF\n(crop)", "tab_crop_xgb": "XGBoost\n(crop)",
             "tab_crop_et": "Extra trees\n(crop)", "tab_crop_hgb": "HistGB\n(crop)",
             "tab_mlp": "Tabular\nMLP", "scratch_img": "Small CNN\n(image)", "resnet18_img": "ResNet18\n(image)",
             "mm_resnet18": "Multi-\nmodal"}
    ax.set_xticks(range(len(FIG_KEY)), [short.get(m, m) for m in FIG_KEY], fontsize=5)
    ax.set_ylabel("Powder-level macro-F1\n(bars: SGKF mean, 95% CI; diamonds: LOPO)")
    ax.set_ylim(0, 1)
    ax.axhline(0.25, color="0.6", ls=":", lw=0.6)
    ax.legend(fontsize=5, ncol=min(7, len(sizes) + 1), loc="upper left")
    S.panel_label(ax, "a", x=-0.1)
    ax = axs[1]
    for m, col in (("resnet18_img", S.OKABE_ITO["purple"]), ("mm_resnet18", S.OKABE_ITO["blue"]),
                   ("tab_crop_rf", S.OKABE_ITO["green"])):
        q = L[(L.scheme == "sgkf") & (L.model == m)].sort_values("crop_px")
        if len(q):
            ax.errorbar(q.crop_px, q.macro_f1_mean, yerr=q.macro_f1_sd, fmt="-o", ms=3, color=col, capsize=1.5,
                        lw=0.9, label=A.DISPLAY.get(m, m).replace(" (crop features)", " (crop)"))
            if q.crop_macro_f1_mean.notna().any():
                ax.plot(q.crop_px, q.crop_macro_f1_mean, ls="--", marker="s", ms=2, color=col, lw=0.6)
    ax.set_xticks(sizes)
    ax.set_xlabel("Crop size (px)")
    ax.set_ylabel("Macro-F1 (SGKF)\nsolid: powder level, dashed: crop level")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=4.8, loc="lower left")
    S.panel_label(ax, "b", x=-0.3)
    fig.tight_layout()
    S.save(fig, out / "figures", "fig_crop_size_comparison")

    # ---------------------------------------------------------------- heatmap: every model x size, per scheme
    for sc in ("sgkf", "lopo"):
        H = (L[L.scheme == sc].pivot_table(index="display", columns="crop_px", values="macro_f1_mean")
             .reindex(columns=sizes))
        if not len(H):
            continue
        H = H.loc[H.mean(1).sort_values(ascending=False).index]
        H.to_csv(out / "figures" / "data" / f"fig_heatmap_macro_f1_{sc}.csv")
        fig, ax = plt.subplots(figsize=(S.DOUBLE * 0.75, max(2.0, 0.16 * len(H) + 0.6)))
        im = ax.imshow(H.to_numpy(float), cmap="viridis", vmin=0.2, vmax=0.8, aspect="auto")
        ax.set_xticks(range(len(sizes)), [f"{x} px" for x in sizes], fontsize=5.5)
        ax.set_yticks(range(len(H)), H.index, fontsize=5)
        for i_ in range(H.shape[0]):
            for j_ in range(H.shape[1]):
                v = H.iat[i_, j_]
                if np.isfinite(v):
                    ax.text(j_, i_, f"{v:.2f}", ha="center", va="center", fontsize=4.5,
                            color="white" if v < 0.55 else "black")
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).set_label("Powder-level macro-F1", fontsize=5.5)
        ax.set_title(f"{'SGKF 5x5 (mean of 5 seeds)' if sc == 'sgkf' else 'LOPO (1 seed)'}", fontsize=6.5)
        fig.tight_layout()
        S.save(fig, out / "figures", f"fig_heatmap_macro_f1_{sc}")

    best_per_size = []
    for sc in ("sgkf", "lopo"):
        for s in sizes:
            q = L[(L.scheme == sc) & (L.crop_px == s)].sort_values("macro_f1_mean", ascending=False).head(3)
            for rank, (_, r) in enumerate(q.iterrows(), 1):
                best_per_size.append({"scheme": sc, "crop_px": s, "rank": rank, "model": r.display,
                                      "macro_f1": r.macro_f1_mean, "ci_lo": r.macro_f1_ci_lo, "ci_hi": r.macro_f1_ci_hi,
                                      "balanced_acc": r.balanced_acc_mean, "mcc": r.mcc_mean})
    BPS = pd.DataFrame(best_per_size)
    BPS.to_csv(out / "best_models_per_crop_size.csv", index=False)

    # ---------------------------------------------------------------- markdown
    best = L[L.scheme == "sgkf"].sort_values("macro_f1_mean", ascending=False).head(10)
    best_lopo = L[L.scheme == "lopo"].sort_values("macro_f1_mean", ascending=False).head(10)
    md = [f"# Crop-size comparison ({len(labels)} powders; masks: {cfgs[sizes[0]]['paths']['mask_root']}; "
          f"labels: {cfgs[sizes[0]]['paths']['labels_csv']})", "",
          "All runs share code, splits, seeds and hyper-parameters; only the crop size (= stride, non-overlapping) "
          "differs. Powder-level prediction = mean softmax over all crops of the powder.", "",
          "## Data per crop size", "", md_table(DS, 2), "",
          "## Powder-level macro-F1", "", md_table(W), "",
          "## Top-10 (model, crop size) under SGKF", "",
          md_table(best[["crop_px", "display", "macro_f1_mean", "macro_f1_sd", "macro_f1_ci_lo", "macro_f1_ci_hi",
                         "balanced_acc_mean", "qwk_ord_mean"]]), "",
          "## Top-10 (model, crop size) under LOPO", "",
          md_table(best_lopo[["crop_px", "display", "macro_f1_mean", "macro_f1_ci_lo", "macro_f1_ci_hi",
                              "balanced_acc_mean", "qwk_ord_mean"]]), "",
          "## Best 3 models per crop size", "", md_table(BPS, 3), "",
          f"## Paired comparisons against {ref} px (same model, same seeds, paired bootstrap over powders)", "",
          md_table(TT, 4) if len(TT) else "(none)", "",
          f"Wilcoxon over 5 seed-level values cannot go below p = 0.0625. With {len(labels)} powders, differences "
          "below ~0.1 macro-F1 are not resolvable. Picking the best of many (model, size) pairs on the same powders "
          "is optimistic: the top entries above are a selection, not an unbiased estimate.", "",
          "## All metrics", "", md_table(L.drop(columns=["model"]), 3)]
    (out / "comparison_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:30]))


if __name__ == "__main__":
    main()
