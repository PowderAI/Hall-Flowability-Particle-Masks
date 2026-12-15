"""Classification / ordinal / calibration metrics, aggregation of crop predictions, bootstrap statistics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logit, softmax
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score, log_loss,
                             matthews_corrcoef, precision_recall_fscore_support, roc_auc_score)

PCOLS = ["p0", "p1", "p2", "p3"]
ORD_RANK = np.array([3, 0, 1, 2])  # class id -> ordinal rank (Fast 0, Moderate 1, Slow 2, No flow 3)


def ece(y, P, n_bins=10):
    conf = P.max(1)
    pred = P.argmax(1)
    acc = (pred == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def all_metrics(y, P, n_bins=10, per_class=True) -> dict:
    y = np.asarray(y).astype(int)
    P = np.clip(np.asarray(P, dtype=float), 1e-7, 1)
    P = P / P.sum(1, keepdims=True)
    pred = P.argmax(1)
    out = {
        "macro_f1": f1_score(y, pred, average="macro", labels=[0, 1, 2, 3], zero_division=0),
        "balanced_acc": balanced_accuracy_score(y, pred),
        "accuracy": accuracy_score(y, pred),
        "mcc": matthews_corrcoef(y, pred),
        "log_loss": log_loss(y, P, labels=[0, 1, 2, 3]),
        "ece": ece(y, P, n_bins),
    }
    try:
        out["auroc_ovr_macro"] = roc_auc_score(y, P, multi_class="ovr", average="macro", labels=[0, 1, 2, 3])
    except ValueError:
        out["auroc_ovr_macro"] = np.nan
    ry, rp = ORD_RANK[y], ORD_RANK[pred]
    out["qwk_ord"] = cohen_kappa_score(ry, rp, weights="quadratic", labels=[0, 1, 2, 3]) if len(set(ry)) > 1 else np.nan
    out["mae_ord"] = float(np.abs(ry - rp).mean())
    if per_class:
        pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2, 3], zero_division=0)
        for c in range(4):
            out[f"precision_c{c}"], out[f"recall_c{c}"], out[f"f1_c{c}"] = pr[c], rc[c], f1[c]
    return out


def aggregate_powder(crop_df: pd.DataFrame, rule: str = "mean_prob", topk: int = 10) -> pd.DataFrame:
    """crop_df has powder, y_true, p0..p3 (one model/seed/fold). Returns one row per powder."""
    rows = []
    for p, g in crop_df.groupby("powder", sort=False):
        P = np.clip(g[PCOLS].to_numpy(float), 1e-7, 1)
        if rule == "mean_prob":
            q = P.mean(0)
        elif rule == "median_logit":
            q = softmax(np.median(np.log(P), 0))
        elif rule == "topk_mean":  # mean over the k most confident crops
            k = min(topk, len(P))
            q = P[np.argsort(-P.max(1))[:k]].mean(0)
        elif rule == "majority_vote":
            q = np.bincount(P.argmax(1), minlength=4) / len(P)
            q = (q + 1e-3) / (q + 1e-3).sum()
        else:
            raise ValueError(rule)
        rows.append({"powder": p, "y_true": int(g.y_true.iloc[0]), "n_crops": len(g), **dict(zip(PCOLS, q / q.sum()))})
    return pd.DataFrame(rows)


def expected_rank(P):
    return np.asarray(P) @ ORD_RANK


# ----------------------------------------------------------------------------- bootstrap
def stratified_boot_indices(y, n_boot, seed):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    groups = [np.where(y == c)[0] for c in np.unique(y)]
    for _ in range(n_boot):
        yield np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])


def boot_ci_multi(y, P_list, metric_fn, n_boot=2000, seed=0, alpha=0.05):
    """P_list: list of (n_powders x 4) arrays (e.g. one per seed, same powder order). Statistic = mean over list.
    Returns point, lo, hi."""
    point = float(np.mean([metric_fn(y, P) for P in P_list]))
    vals = []
    for idx in stratified_boot_indices(y, n_boot, seed):
        vals.append(np.mean([metric_fn(y[idx], P[idx]) for P in P_list]))
    vals = np.array(vals)
    return point, float(np.nanpercentile(vals, 100 * alpha / 2)), float(np.nanpercentile(vals, 100 * (1 - alpha / 2)))


def paired_boot_diff(y, PA_list, PB_list, metric_fn, n_boot=2000, seed=0):
    """Difference A - B of the (seed-averaged) metric; two-sided bootstrap p-value (sign-flip proportion)."""
    d0 = np.mean([metric_fn(y, P) for P in PA_list]) - np.mean([metric_fn(y, P) for P in PB_list])
    ds = []
    for idx in stratified_boot_indices(y, n_boot, seed):
        ds.append(np.mean([metric_fn(y[idx], P[idx]) for P in PA_list]) -
                  np.mean([metric_fn(y[idx], P[idx]) for P in PB_list]))
    ds = np.array(ds)
    p = 2 * min((ds <= 0).mean(), (ds >= 0).mean())
    return float(d0), float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5)), float(min(1.0, p))


def macro_f1_fn(y, P):
    return f1_score(y, np.asarray(P).argmax(1), average="macro", labels=[0, 1, 2, 3], zero_division=0)


def bacc_fn(y, P):
    return balanced_accuracy_score(y, np.asarray(P).argmax(1))


def qwk_fn(y, P):
    ry, rp = ORD_RANK[np.asarray(y)], ORD_RANK[np.asarray(P).argmax(1)]
    return cohen_kappa_score(ry, rp, weights="quadratic", labels=[0, 1, 2, 3])


__all__ = ["all_metrics", "aggregate_powder", "ece", "expected_rank", "boot_ci_multi", "paired_boot_diff",
           "macro_f1_fn", "bacc_fn", "qwk_fn", "PCOLS", "ORD_RANK", "logit"]
