"""Journal figures from saved results only (tables/, figures/data/, cache/). Each figure gets a source-data CSV.

Usage: python src/make_figures.py [--only 1 2 6]
"""
from __future__ import annotations

import argparse
import traceback

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

import common
import figstyle as S
from features import FEATURE_NAMES

FEAT_LABEL = {"coverage": "Coverage", "largest_component_frac": "Largest component fraction",
              "granulometric_r50_px": "Granulometric $r_{50}$ (px)",
              "branch_density_per1000skel": "Branch points per 1000 skel. px", "circ_med": "Median circularity"}
FEAT_SHORT = {"coverage": "Coverage", "largest_component_frac": "Largest comp.", "granulometric_r50_px": "$r_{50}$",
              "branch_density_per1000skel": "Branch dens.", "circ_med": "Circularity"}
KEY_MODELS = {"mm_resnet18": "Multimodal", "resnet18_img": "Image-only (ResNet18)", "tab_mlp": "Tabular MLP",
              "tab_crop_rf": "Random forest (crop)", "tab_powder_rf": "Random forest (powder)",
              "mm_resnet18_coral": "Multimodal CORAL", "mil_mm_resnet18": "Multimodal + MIL",
              "scratch_img": "Small CNN (image)"}
GROUP_COLORS = {"Baseline": S.OKABE_ITO["grey"], "Tabular": S.OKABE_ITO["skyblue"],
                "Image-only": S.OKABE_ITO["purple"], "Multimodal": S.OKABE_ITO["blue"]}


class Ctx:
    def __init__(self, cfg):
        self.cfg = cfg
        self.F = common.out_dir(cfg, "figures")
        self.FD = common.out_dir(cfg, "figures", "data")
        self.T = common.out_dir(cfg, "tables")
        self.C = common.cache_dir(cfg)
        self.labels = common.load_labels(cfg)

    def data(self, name):
        p = self.FD / name
        return pd.read_csv(p) if p.exists() else None

    def src(self, df, name):
        df.to_csv(self.FD / name, index=False)


def crop_image(ctx, crop_id):
    crops = np.load(ctx.C / "crops.npy", mmap_mode="r")
    return np.asarray(crops[int(crop_id)])


# ----------------------------------------------------------------------------- 1 workflow
def fig01(ctx):
    idx = pd.read_csv(ctx.C / "crop_index.csv")
    p = ctx.labels[ctx.labels.target_4class == 1].powder.iloc[0]
    row = idx[idx.powder == p].iloc[0]
    from PIL import Image
    path = f"{ctx.cfg['paths']['mask_root']}/{p}/{row.image}_mask.png"
    mask = np.array(Image.open(path))
    fig = plt.figure(figsize=(S.DOUBLE, 62 * S.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 180)
    ax.set_ylim(0, 62)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#F2F2F2", ec="0.3"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.5", fc=fc, ec=ec, lw=0.6))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, lw=0.7, color="0.25"))

    # mask with crop grid
    im_ax = fig.add_axes([0.01, 0.30, 0.17, 0.55])
    im_ax.imshow(mask, cmap="gray", interpolation="nearest")
    cs = common.crop_size(ctx.cfg)
    ys, xs = range(0, 1532 - cs + 1, cs), range(0, 2048 - cs + 1, cs)
    for y in ys:
        for x in xs:
            im_ax.add_patch(Rectangle((x, y), cs, cs, fill=False, ec=S.OKABE_ITO["orange"], lw=0.6))
    im_ax.set_xticks([])
    im_ax.set_yticks([])
    ax.text(16, 14, f"Binary mask\n2048 × 1532 px\n({len(xs)} × {len(ys)} grid of {cs} × {cs} crops)", ha="center",
            va="top", fontsize=6)
    crop_ax = fig.add_axes([0.215, 0.38, 0.10, 0.36])
    crop_ax.imshow(mask[:cs, :cs], cmap="gray", interpolation="nearest")
    crop_ax.set_xticks([])
    crop_ax.set_yticks([])
    ax.text(48, 20, f"Crop {cs} × {cs}\n(native resolution,\nD4 augmentation)", ha="center", va="top", fontsize=6)
    arrow(33, 36, 38, 36)
    arrow(58, 36, 64, 46)
    arrow(58, 36, 64, 22)
    box(65, 41, 30, 11, "ResNet18 (1-channel,\nImageNet init.) → 512-d")
    box(65, 16, 30, 13, "5 morphology features\n(z-scored, train fold)\nMLP 5 → 32 → 32")
    arrow(97, 46, 104, 38)
    arrow(97, 22, 104, 32)
    box(105, 29, 22, 12, "Concatenate\n(544-d) → 4-class\nsoftmax head", fc="#DCEBF7")
    arrow(129, 35, 135, 35)
    box(136, 27, 40, 16, "Powder-level prediction:\nmean softmax over all\ncrops of the powder\n→ No flow / Fast / Moderate / Slow",
        fc="#FCE9D9")
    ax.text(120, 7, "Splits grouped by powder: leave-one-powder-out and 5-fold × 5-seed StratifiedGroupKFold;\n"
                    "early stopping on an inner validation split of training powders only", ha="center", fontsize=5.5,
            color="0.3")
    S.save(fig, ctx.F, "fig01_workflow")
    ctx.src(pd.DataFrame({"element": ["mask", "crop", "cnn", "tab_mlp", "fusion", "aggregation"],
                          "description": [f"{p}/{row.image}", f"{cs}x{cs}, stride {cs}", "ResNet18 512-d",
                                          "5->32->32", "concat 544 -> 4", "mean softmax over crops"]}),
            "fig01_workflow.csv")


# ----------------------------------------------------------------------------- 2 dataset overview
def fig02(ctx):
    tab = pd.read_csv(ctx.T / "A1_powder_audit.csv")
    idx = pd.read_csv(ctx.C / "crop_index.csv")
    fig = plt.figure(figsize=(S.DOUBLE, 105 * S.MM))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.8], width_ratios=[0.8, 2, 0.01], hspace=0.62, wspace=0.3)
    ax = fig.add_subplot(gs[0, 0])
    cnt = tab.groupby("target_4class").size()
    ncrop = idx.groupby("target_4class").size()
    for j, c in enumerate(S.CLASS_ORDER):
        ax.bar(j, cnt[c], color=S.CLASS_COLORS[c], width=0.7)
        ax.text(j, cnt[c] + 0.3, f"{cnt[c]}\n({ncrop[c]} crops)", ha="center", fontsize=5)
    ax.set_xticks(range(4), [S.CLASS_SHORT[c] for c in S.CLASS_ORDER])
    ax.set_ylabel("Number of powders")
    ax.set_ylim(0, cnt.max() * 1.35)
    S.panel_label(ax, "a", x=-0.3)
    ax = fig.add_subplot(gs[0, 1])
    t = tab[tab.flow_rate_s.notna()].sort_values("flow_rate_s").reset_index(drop=True)
    ax.scatter(range(len(t)), t.flow_rate_s, c=[S.CLASS_COLORS[c] for c in t.target_4class], s=14, zorder=3,
               edgecolor="white", lw=0.3)
    ax.set_yscale("log")
    for b in ctx.cfg["data"]["flow_boundaries_s"]:
        ax.axhline(b, color="0.5", ls="--", lw=0.6)
        ax.text(len(t) - 0.5, b * 1.05, f"{b} s", fontsize=5, color="0.4", ha="right", va="bottom")
    ax.set_xticks(range(len(t)), t.powder, rotation=60, ha="right", fontsize=4.5)
    ax.set_ylabel("Hall flow time (s)")
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
    ax.yaxis.set_major_locator(FixedLocator([10, 20, 50, 100, 200]))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(10, 220)
    ax.set_xlim(-0.7, len(t) - 0.3)
    nf = int((tab.target_4class == 0).sum())
    ax.text(0.01, 0.97, f"No flow (n = {nf}) not shown: did not flow (right-censored)", transform=ax.transAxes,
            fontsize=5, va="top", color=S.CLASS_COLORS[0])
    S.panel_label(ax, "b", x=-0.08)
    # example masks: 2 per class
    sub = gs[1, :].subgridspec(1, 8, wspace=0.08)
    ex_rows = []
    rng = np.random.default_rng(3)
    from PIL import Image
    k = 0
    for c in S.CLASS_ORDER:
        ps = tab[tab.target_4class == c].powder.to_numpy()
        for p in rng.choice(ps, 2, replace=False):
            im = idx[idx.powder == p].image.iloc[0]
            m = np.array(Image.open(f"{ctx.cfg['paths']['mask_root']}/{p}/{im}_mask.png"))
            a = fig.add_subplot(sub[0, k])
            a.imshow(m[:800, :800], cmap="gray", interpolation="nearest")
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(True)
                sp.set_color(S.CLASS_COLORS[c])
                sp.set_linewidth(1.5)
            a.set_xlabel(f"{p}\n{S.CLASS_SHORT[c]}", fontsize=5)
            if k == 0:
                S.panel_label(a, "c", x=-0.12, y=1.03)
            ex_rows.append({"powder": p, "image": im, "class": c, "region": "y0:800, x0:800"})
            k += 1
    S.save(fig, ctx.F, "fig02_dataset")
    ctx.src(tab, "fig02_dataset_powders.csv")
    ctx.src(pd.DataFrame(ex_rows), "fig02_example_masks.csv")


# ----------------------------------------------------------------------------- 3 feature distributions
def fig03(ctx):
    pf = pd.read_csv(ctx.C / "powder_features.csv")
    fig, axs = plt.subplots(1, 5, figsize=(S.DOUBLE, 52 * S.MM))
    rng = np.random.default_rng(0)
    for j, (ax, f) in enumerate(zip(axs, FEATURE_NAMES)):
        col = f"{f}_mean"
        data = [pf[pf.target_4class == c][col].dropna().to_numpy() for c in S.CLASS_ORDER]
        bp = ax.boxplot(data, positions=range(4), widths=0.55, showfliers=False, patch_artist=True,
                        medianprops=dict(color="black", lw=0.8), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6),
                        boxprops=dict(lw=0.6))
        for patch, c in zip(bp["boxes"], S.CLASS_ORDER):
            patch.set_facecolor(S.CLASS_COLORS[c])
            patch.set_alpha(0.35)
        for i, (d, c) in enumerate(zip(data, S.CLASS_ORDER)):
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=6, color=S.CLASS_COLORS[c], zorder=3, lw=0)
        ax.set_xticks(range(4), [S.CLASS_SHORT[c] for c in S.CLASS_ORDER], rotation=45, ha="right")
        ax.set_ylabel(FEAT_LABEL[f], fontsize=6)
        if f == "granulometric_r50_px":
            from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(FixedLocator([5, 10, 20, 50]))
            ax.yaxis.set_major_formatter(ScalarFormatter())
            ax.yaxis.set_minor_locator(NullLocator())
        S.panel_label(ax, "abcde"[j], x=-0.42, y=1.06)
    fig.supylabel("")
    fig.text(0.5, -0.02, "Each point is one powder (mean over its crops)", ha="center", fontsize=6, color="0.35")
    fig.tight_layout(w_pad=1.2)
    S.save(fig, ctx.F, "fig03_feature_distributions")
    ctx.src(pf, "fig03_feature_distributions.csv")


# ----------------------------------------------------------------------------- 4 correlation + VIF
def fig04(ctx):
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    feats = pd.read_csv(ctx.C / "crop_features.csv")
    pf = pd.read_csv(ctx.C / "powder_features.csv")
    cols = [f"{f}_mean" for f in FEATURE_NAMES]
    Cc = feats[FEATURE_NAMES].corr(method="spearman")
    Cp = pf[cols].corr(method="spearman")
    Cp.index = Cp.columns = FEATURE_NAMES
    X = feats[FEATURE_NAMES].copy()
    X["circ_med"] = X.circ_med.fillna(X.circ_med.median())
    for c in ("granulometric_r50_px", "branch_density_per1000skel"):
        X[c] = np.log1p(X[c])
    Z = ((X - X.mean()) / X.std()).to_numpy()
    Z1 = np.column_stack([np.ones(len(Z)), Z])
    vif_c = [variance_inflation_factor(Z1, i + 1) for i in range(5)]
    Xp = pf[cols].fillna(pf[cols].median())
    Zp = ((Xp - Xp.mean()) / Xp.std()).to_numpy()
    vif_p = [variance_inflation_factor(np.column_stack([np.ones(len(Zp)), Zp]), i + 1) for i in range(5)]
    vif = pd.DataFrame({"feature": FEATURE_NAMES, "VIF_crop_level": vif_c, "VIF_powder_level": vif_p})
    vif.round(2).to_csv(ctx.T / "vif.csv", index=False)
    with open(ctx.T / "vif.tex", "w") as f:
        f.write(vif.round(2).to_latex(index=False, caption="Variance inflation factors of the five features.",
                                      label="tab:vif"))
    cmap = LinearSegmentedColormap.from_list("bwr_ok", [S.OKABE_ITO["blue"], "white", S.OKABE_ITO["vermillion"]])
    fig = plt.figure(figsize=(S.DOUBLE, 68 * S.MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.9], wspace=0.6)
    for j, (Cm, ttl) in enumerate([(Cc, "Crop level (n = %d)" % len(feats)), (Cp, "Powder level (n = %d)" % len(pf))]):
        ax = fig.add_subplot(gs[0, j])
        im = ax.imshow(Cm.to_numpy(), cmap=cmap, vmin=-1, vmax=1)
        for a in range(5):
            for b in range(5):
                ax.text(b, a, f"{Cm.iloc[a, b]:.2f}", ha="center", va="center", fontsize=5)
        ax.set_xticks(range(5), [FEAT_SHORT[f] for f in FEATURE_NAMES], rotation=45, ha="right")
        ax.set_yticks(range(5), [FEAT_SHORT[f] for f in FEATURE_NAMES])
        ax.set_xlabel(ttl)
        S.panel_label(ax, "ab"[j], x=-0.5)
    cb = fig.colorbar(im, ax=fig.axes, fraction=0.02, pad=0.01, shrink=0.8)
    cb.set_label("Spearman ρ")
    ax = fig.add_subplot(gs[0, 2])
    ax.axis("off")
    tb = ax.table(cellText=[[FEAT_SHORT[f], f"{a:.2f}", f"{b:.2f}"] for f, a, b in zip(FEATURE_NAMES, vif_c, vif_p)],
                  colLabels=["Feature", "Crop", "Powder"], cellLoc="center",
                  colWidths=[0.46, 0.27, 0.27], bbox=[0.0, 0.12, 1.0, 0.72])
    tb.auto_set_font_size(False)
    tb.set_fontsize(5.5)
    tb.scale(1, 1.6)
    for cell in tb.get_celld().values():
        cell.set_linewidth(0.4)
    ax.text(0.5, 0.88, "Variance inflation factor", ha="center", fontsize=6, transform=ax.transAxes)
    S.panel_label(ax, "c", x=-0.12, y=0.95)
    S.save(fig, ctx.F, "fig04_correlation_vif")
    out = pd.concat([Cc.assign(level="crop"), Cp.assign(level="powder")]).reset_index().rename(columns={"index": "feature"})
    ctx.src(out, "fig04_correlation.csv")
    ctx.src(vif, "fig04_vif.csv")


# ----------------------------------------------------------------------------- 5 PCA / LDA
def fig05(ctx):
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    pf = pd.read_csv(ctx.C / "powder_features.csv")
    cols = [f"{f}_mean" for f in FEATURE_NAMES]
    X = pf[cols].copy()
    for c in ("granulometric_r50_px_mean", "branch_density_per1000skel_mean"):
        X[c] = np.log1p(X[c])
    X = X.fillna(X.median())
    Z = ((X - X.mean()) / X.std()).to_numpy()
    y = pf.target_4class.to_numpy()
    pca = PCA(2).fit(Z)
    P = pca.transform(Z)
    L = LinearDiscriminantAnalysis(n_components=2).fit(Z, y).transform(Z)
    fig, axs = plt.subplots(1, 2, figsize=(S.DOUBLE, 72 * S.MM))
    for j, (ax, E, xl, yl) in enumerate([(axs[0], P, f"PC1 ({pca.explained_variance_ratio_[0]:.0%})",
                                          f"PC2 ({pca.explained_variance_ratio_[1]:.0%})"),
                                         (axs[1], L, "LD1", "LD2")]):
        for c in S.CLASS_ORDER:
            m = y == c
            ax.scatter(E[m, 0], E[m, 1], s=16, color=S.CLASS_COLORS[c], label=S.CLASS_LABELS[c], edgecolor="white", lw=0.3)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        S.panel_label(ax, "ab"[j], x=-0.14)
    for k, f in enumerate(FEATURE_NAMES):  # PCA loadings
        v = pca.components_[:, k] * 2.2
        axs[0].annotate("", xy=(v[0], v[1]), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=0.5, color="0.35"))
        dy = {"coverage": 0.18, "largest_component_frac": -0.18}.get(f, 0.0)
        axs[0].text(v[0] * 1.15, v[1] * 1.15 + dy, FEAT_SHORT[f], fontsize=5, color="0.25", ha="left" if v[0] > 0 else "center")
    axs[1].text(0.02, 0.02, "LDA fitted on all powders (descriptive,\nnot a validated classifier)",
                transform=axs[1].transAxes, fontsize=5, color="0.4")
    axs[0].legend(loc="best", fontsize=5)
    fig.tight_layout()
    S.save(fig, ctx.F, "fig05_projection")
    ctx.src(pd.DataFrame({"powder": pf.powder, "class": y, "pc1": P[:, 0], "pc2": P[:, 1], "ld1": L[:, 0],
                          "ld2": L[:, 1]}), "fig05_projection.csv")


# ----------------------------------------------------------------------------- 6 model comparison
def fig06(ctx):
    d = ctx.data("fig06_model_comparison.csv")
    if d is None:
        return
    d = d[~d.model.isin(["tab_crop_majority", "tab_crop_stratified_random"])]
    order_groups = ["Baseline", "Tabular", "Image-only", "Multimodal"]
    s = d[d.scheme == "sgkf"].copy()
    s["g"] = s.group.map({g: i for i, g in enumerate(order_groups)})
    s = s.sort_values(["g", "macro_f1_mean"])
    models = s.model.tolist()
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Patch
    fig, ax = plt.subplots(figsize=(S.DOUBLE, max(70, 5.2 * len(models)) * S.MM))
    yy = np.arange(len(models))
    # SGKF = solid group colour; LOPO = light group colour + diagonal hatch, so a light multimodal bar
    # cannot be mistaken for a tabular bar. Models without a LOPO run keep a single (SGKF) bar.
    LOPO_HATCH, LOPO_ALPHA = "//////", 0.35
    with plt.rc_context({"hatch.linewidth": 0.4}):
        for sc, off in [("sgkf", 0.18), ("lopo", -0.18)]:
            dd = d[d.scheme == sc].set_index("model")
            for i, m in enumerate(models):
                if m not in dd.index:
                    continue
                r = dd.loc[m]
                col = GROUP_COLORS[r.group]
                if sc == "sgkf":
                    ax.barh(i + off, r.macro_f1_mean, height=0.34, color=to_rgba(col, 0.9), edgecolor=col, lw=0.6)
                else:
                    ax.barh(i + off, r.macro_f1_mean, height=0.34, color=to_rgba(col, LOPO_ALPHA), edgecolor=col,
                            lw=0.6, hatch=LOPO_HATCH)
                ax.errorbar(r.macro_f1_mean, i + off, xerr=[[r.macro_f1_mean - r.macro_f1_ci_lo],
                                                           [r.macro_f1_ci_hi - r.macro_f1_mean]],
                            fmt="none", ecolor="0.2", elinewidth=0.6, capsize=1.5)
        ax.set_yticks(yy, [s.set_index("model").loc[m, "display"] for m in models], fontsize=5.5)
        ax.set_xlabel("Powder-level macro-F1 (95% bootstrap CI)")
        ax.set_xlim(0, 1)
        # one legend entry per group: (solid SGKF swatch, hatched LOPO swatch) in the group colour
        from matplotlib.legend_handler import HandlerTuple
        handles, labels = [], []
        for g in order_groups:
            c = GROUP_COLORS[g]
            handles.append((Patch(facecolor=to_rgba(c, 0.9), edgecolor=c, lw=0.6),
                            Patch(facecolor=to_rgba(c, LOPO_ALPHA), edgecolor=c, lw=0.6, hatch=LOPO_HATCH)))
            labels.append(g)
        handles.append(Patch(facecolor="none", edgecolor="none"))
        labels.append("Single bar: SGKF only")
        ax.legend(handles, labels, loc="lower right", fontsize=5, handlelength=3.2, handleheight=1.0,
                  handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)},
                  title="Solid (upper bar): 5 × 5 SGKF\nHatched (lower bar): LOPO", title_fontsize=5)
    S.save(fig, ctx.F, "fig06_model_comparison")
    ctx.src(d, "fig06_model_comparison.csv")


# ----------------------------------------------------------------------------- 7 confusion matrices
def fig07(ctx):
    d = ctx.data("fig07_confusion_matrices.csv")
    if d is None:
        return
    panels = [(sc, m) for sc, m in [("sgkf", "mm_resnet18"), ("sgkf", "resnet18_img"), ("sgkf", "tab_mlp"),
                                     ("sgkf", "tab_crop_rf"), ("lopo", "mm_resnet18"), ("lopo", "tab_crop_rf")]
              if len(d[(d.scheme == sc) & (d.model == m)])]
    n = len(panels)
    ncol = min(3, n)
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(S.DOUBLE, 58 * nrow * S.MM), squeeze=False)
    cmap = LinearSegmentedColormap.from_list("ok_blue", ["white", S.OKABE_ITO["blue"]])
    for k, (sc, m) in enumerate(panels):
        ax = axs.flat[k]
        g = d[(d.scheme == sc) & (d.model == m)]
        Mx = np.zeros((4, 4))
        Cn = np.zeros((4, 4), int)
        for _, r in g.iterrows():
            Mx[S.CLASS_ORDER.index(r.true), S.CLASS_ORDER.index(r.pred)] = r.row_frac
            Cn[S.CLASS_ORDER.index(r.true), S.CLASS_ORDER.index(r.pred)] = r["count"]
        ax.imshow(Mx, cmap=cmap, vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{Mx[i, j]:.2f}\n({Cn[i, j]})", ha="center", va="center", fontsize=5,
                        color="white" if Mx[i, j] > 0.6 else "black")
        ax.set_xticks(range(4), [S.CLASS_SHORT[c] for c in S.CLASS_ORDER], rotation=45, ha="right")
        ax.set_yticks(range(4), [S.CLASS_SHORT[c] for c in S.CLASS_ORDER])
        ax.set_xlabel(f"Predicted class\n{KEY_MODELS.get(m, m)}, {'SGKF' if sc == 'sgkf' else 'LOPO'}")
        ax.set_ylabel("True class")
        S.panel_label(ax, "abcdef"[k], x=-0.45)
    for ax in list(axs.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    S.save(fig, ctx.F, "fig07_confusion_matrices")
    ctx.src(d, "fig07_confusion_matrices.csv")


# ----------------------------------------------------------------------------- 8 ROC / PR
def fig08(ctx):
    roc, pr = ctx.data("fig08_roc_curves.csv"), ctx.data("fig08_pr_curves.csv")
    if roc is None:
        return
    m, sc = "mm_resnet18", "sgkf"
    fig, axs = plt.subplots(1, 2, figsize=(S.DOUBLE, 72 * S.MM))
    from sklearn.metrics import auc
    for c in S.CLASS_ORDER:
        g = roc[(roc.model == m) & (roc.scheme == sc) & (roc["class"] == c)]
        if len(g):
            axs[0].plot(g.fpr, g.tpr, color=S.CLASS_COLORS[c], label=f"{S.CLASS_SHORT[c]} (AUC {auc(g.fpr, g.tpr):.2f})")
        g = pr[(pr.model == m) & (pr.scheme == sc) & (pr["class"] == c)]
        if len(g):
            axs[1].step(g.recall, g.precision, where="post", color=S.CLASS_COLORS[c],
                        label=f"{S.CLASS_SHORT[c]} (AP {-np.trapz(g.precision, g.recall):.2f})")
            axs[1].axhline(g.prevalence.iloc[0], color=S.CLASS_COLORS[c], ls=":", lw=0.5)
    axs[0].plot([0, 1], [0, 1], color="0.6", ls="--", lw=0.6)
    axs[0].set_xlabel("False positive rate")
    axs[0].set_ylabel("True positive rate")
    axs[1].set_xlabel("Recall")
    axs[1].set_ylabel("Precision")
    for j, ax in enumerate(axs):
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect("equal")
        ax.legend(loc="lower right" if j == 0 else "lower left", fontsize=5)
        S.panel_label(ax, "ab"[j], x=-0.2)
    axs[1].text(0.98, 0.98, "dotted: class prevalence", transform=axs[1].transAxes, ha="right", va="top", fontsize=5,
                color="0.4")
    fig.tight_layout()
    S.save(fig, ctx.F, "fig08_roc_pr")
    ctx.src(roc[(roc.model == m) & (roc.scheme == sc)], "fig08_roc_curves_primary.csv")
    ctx.src(pr[(pr.model == m) & (pr.scheme == sc)], "fig08_pr_curves_primary.csv")


# ----------------------------------------------------------------------------- 9 ablations
def fig09(ctx):
    d = ctx.data("fig09_ablations.csv")
    if d is None:
        return
    lab = {"resnet18_img": "Image only", "tab_mlp": "Tabular only", "mm_resnet18": "Multimodal (full)",
           "mm_resnet18__nopre": "Multimodal, no pretraining", "mm_resnet18__noaug": "Multimodal, no augmentation",
           "mm_resnet18__stride200": "Multimodal, stride 200", "scratch_img": "Image only, small CNN",
           "mm_scratch": "Multimodal, small CNN"}
    a = d[~d.modifier.str.startswith("drop-")]
    a = a[a.model.isin(lab)].copy()
    a["label"] = a.model.map(lab)
    a = a.sort_values("macro_f1_mean")
    b = d[d.modifier.str.startswith("drop-")].copy()
    fig, axs = plt.subplots(1, 2, figsize=(S.DOUBLE, 62 * S.MM), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axs[0]
    cols = [S.OKABE_ITO["blue"] if m.startswith("mm") else (S.OKABE_ITO["skyblue"] if m.startswith("tab")
                                                              else S.OKABE_ITO["purple"]) for m in a.model]
    ax.barh(range(len(a)), a.macro_f1_mean, color=cols, height=0.6)
    ax.errorbar(a.macro_f1_mean, range(len(a)), xerr=[a.macro_f1_mean - a.macro_f1_ci_lo, a.macro_f1_ci_hi - a.macro_f1_mean],
                fmt="none", ecolor="0.2", elinewidth=0.6, capsize=1.5)
    ax.set_yticks(range(len(a)), [f"{l} ({n} seeds)" for l, n in zip(a.label, a.n_seeds)], fontsize=5.5)
    ax.set_xlabel("Powder-level macro-F1 (SGKF, 95% CI)")
    ax.set_xlim(0, 1)
    S.panel_label(ax, "a", x=-0.6)
    ax = axs[1]
    if len(b):
        b["feat"] = b.modifier.str[5:]
        feats = [f for f in FEATURE_NAMES if f in set(b.feat)]
        for k, (base, col, nm) in enumerate([("mm_resnet18", S.OKABE_ITO["blue"], "Multimodal"),
                                             ("tab_mlp", S.OKABE_ITO["skyblue"], "Tabular MLP")]):
            h = b[b.base == base].set_index("feat")
            ys = [i + (k - 0.5) * 0.38 for i, f in enumerate(feats) if f in h.index]
            ax.barh(ys, [h.loc[f, "delta_vs_base"] for f in feats if f in h.index], height=0.36, color=col, label=nm)
        ax.set_yticks(range(len(feats)), ["Without " + FEAT_SHORT[f] for f in feats])
        ax.axvline(0, color="0.3", lw=0.6)
        ax.set_xlabel("Δ macro-F1 vs the same model with all\nfive features (same seeds)")
        ax.legend(fontsize=5)
    S.panel_label(ax, "b", x=-0.45)
    fig.tight_layout()
    S.save(fig, ctx.F, "fig09_ablations")
    ctx.src(d, "fig09_ablations.csv")


# ----------------------------------------------------------------------------- 10 feature importance
def fig10(ctx):
    pi, sh = ctx.data("fig10_permutation_importance.csv"), ctx.data("fig10_shap_xgb.csv")
    if pi is None and sh is None:
        return
    fig, axs = plt.subplots(1, 2, figsize=(S.DOUBLE, 62 * S.MM), gridspec_kw={"width_ratios": [1, 1.2]})
    if pi is not None:
        pi = pi.sort_values("increase_crop_logloss_mean")
        ax = axs[0]
        ax.barh(range(len(pi)), pi.increase_crop_logloss_mean, xerr=pi.increase_crop_logloss_sd,
                color=S.OKABE_ITO["blue"], height=0.6, error_kw=dict(elinewidth=0.6, capsize=1.5))
        ax.set_yticks(range(len(pi)), [FEAT_SHORT[f] for f in pi.feature])
        ax.set_xlabel("Increase in crop-level log-loss\nwhen permuted (multimodal, mean ± SD over folds)")
        ax.axvline(0, color="0.3", lw=0.6)
        S.panel_label(ax, "a", x=-0.35)
    if sh is not None:
        ax = axs[1]
        sh = sh.sort_values("mean_abs_shap_all")
        left = np.zeros(len(sh))
        for c in S.CLASS_ORDER:
            v = sh[f"mean_abs_shap_c{c}"].to_numpy() / 4
            ax.barh(range(len(sh)), v, left=left, color=S.CLASS_COLORS[c], height=0.6, label=S.CLASS_SHORT[c])
            left += v

        def nm(f):
            for b in FEATURE_NAMES:
                if f.startswith(b):
                    return FEAT_SHORT[b] + f.replace(b, "").replace("_", " ")
            return f
        ax.set_yticks(range(len(sh)), [nm(f) for f in sh.feature], fontsize=5.5)
        ax.set_xlabel("Mean |SHAP| (XGBoost, powder features;\nstacked by class, averaged)")
        ax.legend(fontsize=5, loc="lower right")
        S.panel_label(ax, "b", x=-0.42)
    fig.tight_layout()
    S.save(fig, ctx.F, "fig10_feature_importance")


# ----------------------------------------------------------------------------- 11 Grad-CAM
def fig11(ctx):
    meta = ctx.data("fig11_gradcam_meta.csv")
    if meta is None:
        return
    z = np.load(ctx.FD / "fig11_gradcam_maps.npz")
    cams = dict(zip(z["crop_id"], z["cams"]))
    cols = [(c, ok) for c in S.CLASS_ORDER for ok in (True, False)]
    nrow = 2
    fig, axs = plt.subplots(nrow * 2, len(cols), figsize=(S.DOUBLE, 100 * S.MM))
    for j, (c, ok) in enumerate(cols):
        g = meta[(meta.true_class == c) & (meta.correct == ok)].head(nrow)
        for i in range(nrow):
            a0, a1 = axs[2 * i, j], axs[2 * i + 1, j]
            for a in (a0, a1):
                a.set_xticks([])
                a.set_yticks([])
            if i >= len(g):
                a0.axis("off")
                a1.axis("off")
                continue
            r = g.iloc[i]
            im = crop_image(ctx, r.crop_id)
            a0.imshow(im, cmap="gray", interpolation="nearest")
            a1.imshow(im, cmap="gray", interpolation="nearest")
            a1.imshow(cams[r.crop_id].astype(float), cmap="inferno", alpha=0.5, vmin=0, vmax=1)
            a0.set_title(f"{r.powder}\npred: {S.CLASS_SHORT[int(r.pred_class)]} ({r.conf:.2f})", fontsize=4.5, pad=1.5)
        axs[0, j].text(0.5, 1.45, f"{S.CLASS_SHORT[c]}\n{'correct' if ok else 'incorrect'}", transform=axs[0, j].transAxes,
                       ha="center", fontsize=5.5, color=S.CLASS_COLORS[c], fontweight="bold")
    S.panel_label(axs[0, 0], "a", x=-0.3, y=1.3)
    fig.subplots_adjust(wspace=0.05, hspace=0.25)
    S.save(fig, ctx.F, "fig11_gradcam")
    ctx.src(meta, "fig11_gradcam_meta.csv")


# ----------------------------------------------------------------------------- 12 UMAP
def fig12(ctx):
    d = ctx.data("fig12_embeddings_2d.csv")
    if d is None:
        return
    models = [m for m in ["mm_resnet18", "resnet18_img"] if m in set(d.model)]
    fig, axs = plt.subplots(len(models), 2, figsize=(S.DOUBLE, 78 * len(models) * S.MM), squeeze=False)
    powders = sorted(d.powder.unique())
    import matplotlib.cm as cm
    pcol = {p: cm.get_cmap("tab20" if i < 20 else "tab20b")(i % 20) for i, p in enumerate(powders)}
    for i, m in enumerate(models):
        g = d[d.model == m]
        ax = axs[i, 0]
        for c in S.CLASS_ORDER:
            h = g[g.target_4class == c]
            ax.scatter(h.umap1, h.umap2, s=0.6, color=S.CLASS_COLORS[c], label=S.CLASS_LABELS[c], rasterized=True, lw=0)
        ax.legend(markerscale=6, fontsize=5, loc="best")
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel(f"UMAP 2\n({KEY_MODELS.get(m, m)})")
        S.panel_label(ax, "abcd"[2 * i], x=-0.15)
        ax = axs[i, 1]
        ax.scatter(g.umap1, g.umap2, s=0.6, c=[pcol[p] for p in g.powder], rasterized=True, lw=0)
        for p, h in g.groupby("powder"):
            ax.text(h.umap1.median(), h.umap2.median(), p, fontsize=3.2, ha="center", va="center",
                    color=S.CLASS_COLORS[int(h.target_4class.iloc[0])])
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        S.panel_label(ax, "abcd"[2 * i + 1], x=-0.15)
    fig.tight_layout()
    S.save(fig, ctx.F, "fig12_umap")


# ----------------------------------------------------------------------------- 13 per-powder heatmap
def fig13(ctx):
    d = ctx.data("fig13_per_powder_probabilities.csv")
    if d is None:
        return
    panels = [(sc, m) for sc, m in [("sgkf", "mm_resnet18"), ("lopo", "mm_resnet18"), ("sgkf", "tab_crop_rf")]
              if len(d[(d.scheme == sc) & (d.model == m)])]
    fig, axs = plt.subplots(1, len(panels), figsize=(S.DOUBLE, 120 * S.MM), squeeze=False)
    for k, (sc, m) in enumerate(panels):
        g = d[(d.scheme == sc) & (d.model == m)].copy()
        g["rank_key"] = g.true_class.map({1: 0, 2: 1, 3: 2, 0: 3})
        g = g.sort_values(["rank_key", "flow_rate_s", "powder"])
        P = g[[f"p{c}" for c in S.CLASS_ORDER]].to_numpy()
        ax = axs[0, k]
        cmap = LinearSegmentedColormap.from_list("ok_blue", ["white", S.OKABE_ITO["blue"]])
        im = ax.imshow(P, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(len(g)):
            t = S.CLASS_ORDER.index(int(g.true_class.iloc[i]))
            ax.add_patch(Rectangle((t - 0.5, i - 0.5), 1, 1, fill=False, ec=S.OKABE_ITO["vermillion"], lw=0.7))
            pr = int(np.argmax(P[i]))
            ax.text(pr, i, "•", ha="center", va="center", fontsize=5, color="black")
        lbl = [f"{p} ({f:.0f} s)" if np.isfinite(f) else f"{p} (no flow)" for p, f in zip(g.powder, g.flow_rate_s)]
        ax.set_yticks(range(len(g)), lbl if k == 0 else [""] * len(g), fontsize=4.5)
        if k == 0:
            for i, c in enumerate(g.true_class):
                ax.get_yticklabels()[i].set_color(S.CLASS_COLORS[int(c)])
        ax.set_xticks(range(4), [S.CLASS_SHORT[c] for c in S.CLASS_ORDER], rotation=45, ha="right")
        ax.set_xlabel(f"Predicted probability\n{KEY_MODELS.get(m, m)}, {'SGKF (5-seed mean)' if sc == 'sgkf' else 'LOPO'}")
        S.panel_label(ax, "abc"[k], x=-0.1 if k else -0.75, y=1.01)
    axs[0, -1].text(1.02, 0.0, "box: true class\n•: predicted class", transform=axs[0, -1].transAxes, fontsize=5,
                    va="bottom")
    fig.tight_layout()
    S.save(fig, ctx.F, "fig13_per_powder_heatmap")


# ----------------------------------------------------------------------------- 14 calibration
def fig14(ctx):
    d = ctx.data("fig14_calibration.csv")
    if d is None:
        return
    fig, axs = plt.subplots(1, 2, figsize=(S.DOUBLE, 70 * S.MM))
    styles = {"mm_resnet18": S.OKABE_ITO["blue"], "resnet18_img": S.OKABE_ITO["purple"], "tab_mlp": S.OKABE_ITO["skyblue"],
              "tab_crop_rf": S.OKABE_ITO["green"]}
    for j, lvl in enumerate(["powder", "crop"]):
        ax = axs[j]
        for m, col in styles.items():
            g = d[(d.scheme == "sgkf") & (d.model == m) & (d.level == lvl)]
            if len(g):
                ax.plot(g.mean_conf, g.accuracy, "-o", ms=2.5, color=col, label=f"{KEY_MODELS[m]} (ECE {g.ece.iloc[0]:.2f})")
        ax.plot([0, 1], [0, 1], "--", color="0.6", lw=0.6)
        ax.set_xlabel(f"Mean top-label confidence ({lvl} level)")
        ax.set_ylabel("Observed accuracy")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.legend(fontsize=5, loc="upper left")
        S.panel_label(ax, "ab"[j], x=-0.2)
    fig.tight_layout()
    S.save(fig, ctx.F, "fig14_calibration")


# ----------------------------------------------------------------------------- 15 learning curves
def fig15(ctx):
    d = ctx.data("fig15_learning_curves.csv")
    if d is None:
        return
    styles = {"mm_resnet18": S.OKABE_ITO["blue"], "resnet18_img": S.OKABE_ITO["purple"], "tab_mlp": S.OKABE_ITO["skyblue"],
              "scratch_img": S.OKABE_ITO["orange"]}
    fig, axs = plt.subplots(1, 2, figsize=(S.DOUBLE, 64 * S.MM))
    for m, col in styles.items():
        g = d[d.model == m]
        g = g[g.n_runs >= 0.5 * g.n_runs.max()]  # runs stop early: show epochs still covered by >= 50 % of runs
        if not len(g):
            continue
        axs[0].plot(g.epoch, g.train_loss, color=col, ls="-", label=f"{KEY_MODELS[m]} train")
        axs[0].plot(g.epoch, g.val_loss, color=col, ls="--", label=f"{KEY_MODELS[m]} inner-val")
        axs[1].plot(g.epoch, g.val_crop_macro_f1, color=col, label=KEY_MODELS[m])
        axs[1].fill_between(g.epoch, g.val_crop_macro_f1 - g.val_crop_macro_f1_sd,
                            g.val_crop_macro_f1 + g.val_crop_macro_f1_sd, color=col, alpha=0.12, lw=0)
    axs[0].set_xlabel("Epoch")
    axs[0].set_ylabel("Loss (mean over runs)")
    axs[0].text(0.02, 0.02, "Epochs reached by >= 50 % of the 25 SGKF runs (early stopping)", transform=axs[0].transAxes,
                fontsize=5, color="0.4")
    axs[1].set_xlabel("Epoch")
    axs[1].set_ylabel("Inner-validation crop macro-F1 (mean ± SD)")
    axs[0].legend(fontsize=4.5, ncol=2)
    axs[1].legend(fontsize=5)
    for j, ax in enumerate(axs):
        S.panel_label(ax, "ab"[j], x=-0.15)
    fig.tight_layout()
    S.save(fig, ctx.F, "fig15_learning_curves")


# ----------------------------------------------------------------------------- 16 expected rank vs flow time
def fig16(ctx):
    d = ctx.data("fig16_expected_rank_vs_flowtime.csv")
    sp = pd.read_csv(ctx.T / "spearman_flow_time.csv") if (ctx.T / "spearman_flow_time.csv").exists() else None
    if d is None:
        return
    panels = [(sc, m) for sc, m in [("sgkf", "mm_resnet18"), ("lopo", "mm_resnet18")] if len(d[(d.scheme == sc) & (d.model == m)])]
    fig, axs = plt.subplots(1, len(panels), figsize=(S.DOUBLE if len(panels) > 1 else S.SINGLE, 68 * S.MM), squeeze=False)
    for k, (sc, m) in enumerate(panels):
        ax = axs[0, k]
        g = d[(d.scheme == sc) & (d.model == m)]
        for c in (1, 2, 3):
            h = g[g.true_class == c]
            ax.scatter(h.flow_rate_s, h.expected_rank, s=16, color=S.CLASS_COLORS[c], label=S.CLASS_LABELS[c],
                       edgecolor="white", lw=0.3, zorder=3)
        ax.set_xscale("log")
        from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
        ax.xaxis.set_major_locator(FixedLocator([10, 20, 50, 100, 200]))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(10, 200)
        ax.set_ylim(-0.1, 3.4)
        for b in ctx.cfg["data"]["flow_boundaries_s"]:
            ax.axvline(b, color="0.6", ls="--", lw=0.5)
        ax.set_xlabel("Hall flow time (s)")
        ax.set_ylabel("Predicted expected ordinal rank\n(0 fast … 3 no flow)")
        if sp is not None:
            r = sp[(sp.scheme == sc) & (sp.model == m)]
            if len(r):
                r = r.iloc[0]
                ax.text(0.03, 0.97, f"Spearman ρ = {r.spearman_rho_seedavg_probs:.2f} "
                                    f"[{r.ci_lo:.2f}, {r.ci_hi:.2f}], p = {r.p_value:.3f}, n = {int(r.n)}\n"
                                    f"{'SGKF (5-seed mean)' if sc == 'sgkf' else 'LOPO'}",
                        transform=ax.transAxes, va="top", fontsize=5)
        ax.legend(fontsize=5, loc="lower right")
        S.panel_label(ax, "ab"[k], x=-0.18)
    fig.tight_layout()
    S.save(fig, ctx.F, "fig16_expected_rank_flowtime")


# ----------------------------------------------------------------------------- 18 sensitivity
def fig18(ctx):
    a, b = ctx.data("fig18_aggregation_rules.csv"), ctx.data("fig18_n_crops.csv")
    if a is None:
        return
    rules = ["mean_prob", "median_logit", "topk_mean", "majority_vote"]
    rl = {"mean_prob": "Mean probability", "median_logit": "Median log-prob.", "topk_mean": "Top-10 confident mean",
          "majority_vote": "Majority vote"}
    models = [m for m in ["mm_resnet18", "resnet18_img", "tab_mlp", "tab_crop_rf"] if m in set(a.model)]
    cols = {"mm_resnet18": S.OKABE_ITO["blue"], "resnet18_img": S.OKABE_ITO["purple"], "tab_mlp": S.OKABE_ITO["skyblue"],
            "tab_crop_rf": S.OKABE_ITO["green"]}
    fig, axs = plt.subplots(1, 2, figsize=(S.DOUBLE, 64 * S.MM))
    w = 0.8 / len(models)
    for k, m in enumerate(models):
        g = a[a.model == m].set_index("rule").loc[rules]
        x = np.arange(len(rules)) + (k - (len(models) - 1) / 2) * w
        axs[0].bar(x, g.macro_f1_mean, width=w, color=cols[m], label=KEY_MODELS[m])
        axs[0].errorbar(x, g.macro_f1_mean, yerr=g.macro_f1_sd, fmt="none", ecolor="0.2", elinewidth=0.6, capsize=1.2)
    axs[0].set_xticks(range(len(rules)), [rl[r] for r in rules], rotation=20, ha="right")
    axs[0].set_ylabel("Powder-level macro-F1\n(mean ± SD over seeds)")
    axs[0].set_ylim(0, 1)
    axs[0].legend(fontsize=5)
    if b is not None:
        for m in models:
            g = b[b.model == m]
            axs[1].plot(g.n_crops, g.macro_f1_mean, "-o", ms=2.5, color=cols[m], label=KEY_MODELS[m])
            axs[1].fill_between(g.n_crops, g.macro_f1_p025, g.macro_f1_p975, color=cols[m], alpha=0.12, lw=0)
        axs[1].set_xscale("log")
        from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
        axs[1].xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100, 200]))
        axs[1].xaxis.set_major_formatter(ScalarFormatter())
        axs[1].xaxis.set_minor_locator(NullLocator())
        axs[1].set_xlabel("Test crops per powder (random subsample)")
        axs[1].set_ylabel("Powder-level macro-F1")
        axs[1].set_ylim(0, 1)
    for j, ax in enumerate(axs):
        S.panel_label(ax, "ab"[j], x=-0.2, y=1.05)
    fig.tight_layout()
    S.save(fig, ctx.F, "fig18_sensitivity")


FIGS = {1: fig01, 2: fig02, 3: fig03, 4: fig04, 5: fig05, 6: fig06, 7: fig07, 8: fig08, 9: fig09, 10: fig10,
        11: fig11, 12: fig12, 13: fig13, 14: fig14, 15: fig15, 16: fig16, 18: fig18}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--only", nargs="+", type=int, default=None)
    a = ap.parse_args()
    cfg = common.load_config(a.config)
    fam = S.setup()
    log = common.get_logger(cfg, "make_figures")
    log.info("font family: %s", fam)
    ctx = Ctx(cfg)
    for k, fn in FIGS.items():
        if a.only and k not in a.only:
            continue
        try:
            fn(ctx)
            log.info("figure %d done", k)
        except Exception:  # noqa: BLE001
            log.error("figure %d failed:\n%s", k, traceback.format_exc())


if __name__ == "__main__":
    main()
