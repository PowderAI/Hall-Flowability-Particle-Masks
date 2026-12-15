"""Phase A5: tabular baselines on powder-level features and on crop-level features (mean-probability aggregation).

Usage:  python src/tabular_baselines.py [--schemes sgkf lopo] [--levels powder crop] [--models ...] [--n-jobs 10]
Outputs: runs/<scheme>/tab_<level>_<model>/preds_seed<s>.csv (+ hparams_seed<s>.csv); resumable.
"""
from __future__ import annotations

import argparse
import itertools
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

import common
import metrics as M
from features import FEATURE_NAMES
from preprocess import FeaturePreprocessor
from splits import inner_cv, make_splits

MODELS_V1 = ["majority", "stratified_random", "logreg", "svm_rbf", "rf", "xgb", "mlp"]
# added models (new names, so the v1 grids and their saved results stay untouched)
MODELS_EXTRA = ["et", "hgb", "lda", "gnb", "knn", "logreg_wide", "svm_wide", "rf_wide"]
MODELS = MODELS_V1 + MODELS_EXTRA
GRIDS = {
    "majority": [{}],
    "stratified_random": [{}],
    "logreg": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)],
    "svm_rbf": [{"C": c, "gamma": g} for c in (0.1, 1.0, 10.0) for g in ("scale", 0.1)],
    "rf": [{"max_depth": d, "min_samples_leaf": l} for d in (None, 3, 6) for l in (1, 3)],
    "xgb": [{"max_depth": d, "n_estimators": n} for d in (2, 3) for n in (100, 300)],
    "mlp": [{"hidden_layer_sizes": h, "alpha": a} for h in ((16,), (32, 16)) for a in (1e-3, 1e-1)],
    # ---- extra models
    "et": [{"max_depth": d, "min_samples_leaf": l, "max_features": f}
           for d in (None, 4, 8) for l in (1, 3, 10) for f in ("sqrt", 0.5, 1.0)],
    "hgb": [{"learning_rate": lr, "max_leaf_nodes": n, "min_samples_leaf": l, "l2_regularization": r}
            for lr in (0.05, 0.1) for n in (7, 15) for l in (3, 10, 30) for r in (0.0, 1.0)],
    "lda": [{"shrinkage": s_} for s_ in ("auto", 0.0, 0.1, 0.3, 0.5, 0.7, 0.9)],
    "gnb": [{"var_smoothing": v} for v in (1e-9, 1e-7, 1e-5, 1e-3, 1e-2, 1e-1)],
    "knn": [{"n_neighbors": k, "weights": w, "p": p_}
            for k in (3, 5, 7, 11, 15, 25, 41) for w in ("uniform", "distance") for p_ in (1, 2)],
    "logreg_wide": [{"C": c, "penalty": pen} for c in (1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
                    for pen in ("l2", "l1")],
    "svm_wide": [{"C": c, "gamma": g} for c in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
                 for g in ("scale", 0.01, 0.03, 0.1, 0.3, 1.0)],
    "rf_wide": [{"max_depth": d, "min_samples_leaf": l, "max_features": f}
                for d in (None, 4, 8, 16) for l in (1, 3, 10) for f in ("sqrt", 0.5, 1.0)],
}
# models trained on a class-balanced oversample (no class_weight / sample_weight support)
OVERSAMPLE = {"mlp", "knn"}


def feature_columns(level):
    if level == "powder":
        return [f"{f}_mean" for f in FEATURE_NAMES] + [f"{f}_std" for f in FEATURE_NAMES]
    return list(FEATURE_NAMES)


def nan_columns(level):
    return ["circ_med_mean", "circ_med_std"] if level == "powder" else ["circ_med"]


def class_balanced_weights(y):
    cnt = np.bincount(y, minlength=4).astype(float)
    w = np.where(cnt[y] > 0, len(y) / (4 * np.maximum(cnt[y], 1)), 0.0)
    return w


def make_estimator(name, hp, seed):
    if name == "logreg":
        return LogisticRegression(C=hp["C"], max_iter=5000, class_weight="balanced", random_state=seed)
    if name == "svm_rbf":
        return SVC(C=hp["C"], gamma=hp["gamma"], probability=True, class_weight="balanced", random_state=seed)
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, max_depth=hp["max_depth"], min_samples_leaf=hp["min_samples_leaf"],
                                      class_weight="balanced", random_state=seed, n_jobs=1)
    if name == "xgb":
        return XGBClassifier(n_estimators=hp["n_estimators"], max_depth=hp["max_depth"], learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, objective="multi:softprob",
                             num_class=4, random_state=seed, n_jobs=1, tree_method="hist", verbosity=0)
    if name == "et":
        return ExtraTreesClassifier(n_estimators=300, max_depth=hp["max_depth"], min_samples_leaf=hp["min_samples_leaf"],
                                    max_features=hp["max_features"], class_weight="balanced", random_state=seed, n_jobs=1)
    if name == "rf_wide":
        return RandomForestClassifier(n_estimators=300, max_depth=hp["max_depth"], min_samples_leaf=hp["min_samples_leaf"],
                                      max_features=hp["max_features"], class_weight="balanced", random_state=seed,
                                      n_jobs=1)
    if name == "hgb":
        return HistGradientBoostingClassifier(learning_rate=hp["learning_rate"], max_iter=200,
                                              max_leaf_nodes=hp["max_leaf_nodes"],
                                              min_samples_leaf=hp["min_samples_leaf"],
                                              l2_regularization=hp["l2_regularization"], early_stopping=False,
                                              class_weight="balanced", random_state=seed)
    if name == "lda":  # priors set to uniform in fit_predict (class balance)
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage=hp["shrinkage"])
    if name == "gnb":  # priors set to uniform in fit_predict (class balance)
        return GaussianNB(var_smoothing=hp["var_smoothing"])
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=hp["n_neighbors"], weights=hp["weights"], p=hp["p"])
    if name == "logreg_wide":
        return LogisticRegression(C=hp["C"], penalty=hp["penalty"], solver="saga", max_iter=10000,
                                  class_weight="balanced", random_state=seed)
    if name == "svm_wide":
        return SVC(C=hp["C"], gamma=hp["gamma"], probability=True, class_weight="balanced", random_state=seed)
    if name == "mlp":
        return MLPClassifier(hidden_layer_sizes=hp["hidden_layer_sizes"], alpha=hp["alpha"], max_iter=2000,
                             early_stopping=False, random_state=seed)
    raise ValueError(name)


def fit_predict(name, hp, level, train_df, test_df, seed):
    """Fit preprocessing + model on train_df rows only; return (n_test x 4) probabilities."""
    cols = feature_columns(level)
    y = train_df["target_4class"].to_numpy(int)
    if name == "majority":  # most frequent class (by powders) in the training fold
        if level == "crop":
            cls = train_df.groupby("powder").target_4class.first().value_counts().idxmax()
        else:
            cls = pd.Series(y).value_counts().idxmax()
        P = np.full((len(test_df), 4), 1e-3)
        P[:, cls] = 1.0
        return P / P.sum(1, keepdims=True)
    if name == "stratified_random":  # random labels drawn from training class priors (by powder)
        prior = np.bincount(train_df.groupby("powder").target_4class.first(), minlength=4) / train_df.powder.nunique()
        rng = np.random.default_rng(seed)
        if level == "crop":  # one random label per test powder, shared by its crops
            ps = test_df.powder.unique()
            lab = dict(zip(ps, rng.choice(4, size=len(ps), p=prior)))
            draw = test_df.powder.map(lab).to_numpy()
        else:
            draw = rng.choice(4, size=len(test_df), p=prior)
        P = np.full((len(test_df), 4), 1e-3)
        P[np.arange(len(test_df)), draw] = 1.0
        return P / P.sum(1, keepdims=True)
    pp = FeaturePreprocessor(cols, ["granulometric_r50_px", "branch_density_per1000skel"], 1.0, nan_columns(level))
    Xtr = pp.fit_transform(train_df)
    Xte = pp.transform(test_df)
    present = np.unique(y)
    est = make_estimator(name, hp, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name == "xgb":
            # xgboost needs contiguous labels: remap classes present in training
            remap = {c: i for i, c in enumerate(present)}
            est.set_params(num_class=len(present)) if len(present) > 2 else est.set_params(objective="binary:logistic")
            est.fit(Xtr, np.array([remap[c] for c in y]), sample_weight=class_balanced_weights(y))
            pr = est.predict_proba(Xte)
        elif name in OVERSAMPLE:  # no sample_weight: oversample to balanced classes
            rng = np.random.default_rng(seed)
            n_max = max((y == c).sum() for c in present)
            idx = np.concatenate([rng.choice(np.where(y == c)[0], n_max, replace=True) for c in present])
            if name == "knn":  # k cannot exceed the number of training rows
                est.set_params(n_neighbors=min(est.n_neighbors, len(idx)))
            est.fit(Xtr[idx], y[idx])
            pr = est.predict_proba(Xte)
        elif name in ("lda", "gnb"):  # equal class priors = class-balanced decision rule
            est.set_params(priors=np.full(len(present), 1.0 / len(present)))
            est.fit(Xtr, y)
            pr = est.predict_proba(Xte)
        else:
            est.fit(Xtr, y)
            pr = est.predict_proba(Xte)
    P = np.full((len(test_df), 4), 0.0)
    P[:, present] = pr
    P = np.clip(P, 1e-6, 1)
    return P / P.sum(1, keepdims=True)


def powder_level_probs(level, test_df, P):
    if level == "powder":
        out = test_df[["powder", "target_4class"]].rename(columns={"target_4class": "y_true"}).copy()
        out[M.PCOLS] = P
        return out
    d = test_df[["powder", "target_4class"]].rename(columns={"target_4class": "y_true"}).copy()
    d[M.PCOLS] = P
    return M.aggregate_powder(d, "mean_prob")


def subsample_crops(df, n_per_powder, seed):
    return (df.groupby("powder", group_keys=False)
              .apply(lambda g: g.sample(n=min(n_per_powder, len(g)), random_state=seed), include_groups=True)
              .reset_index(drop=True))


def run_fold(name, level, fold, data, y_of, cfg, seed):
    tr_p = fold["train"] + fold["val"]  # tabular models: inner CV over all outer-training powders
    tr = data[data.powder.isin(tr_p)]
    te = data[data.powder.isin(fold["test"])]
    if level == "crop":
        tr = subsample_crops(tr, cfg["tabular"]["crops_per_powder_train"], seed * 100 + fold["fold"])
    grid = GRIDS[name]
    best_hp, scores = grid[0], []
    if len(grid) > 1:
        icv = inner_cv(tr_p, y_of, cfg["splits"]["inner_cv_folds"], seed * 100 + fold["fold"])
        for hp in grid:
            f1s, lls = [], []
            for itr, iva in icv:
                a, b = tr[tr.powder.isin(itr)], tr[tr.powder.isin(iva)]
                pw = powder_level_probs(level, b, fit_predict(name, hp, level, a, b, seed))
                P = pw[M.PCOLS].to_numpy()
                f1s.append(M.macro_f1_fn(pw.y_true.to_numpy(), P))
                lls.append(-np.mean(np.log(np.clip(P[np.arange(len(P)), pw.y_true.to_numpy()], 1e-7, 1))))
            scores.append((np.mean(f1s), -np.mean(lls)))
        best_hp = grid[max(range(len(grid)), key=lambda i: scores[i])]
    P = fit_predict(name, best_hp, level, tr, te, seed * 1000 + fold["fold"])
    out = te[["powder", "target_4class"]].rename(columns={"target_4class": "y_true"}).copy()
    out.insert(1, "crop_id", te["crop_id"].to_numpy() if level == "crop" else -1)
    out[M.PCOLS] = P
    out.insert(0, "fold", fold["fold"])
    hp_row = {"fold": fold["fold"], "hparams": str(best_hp),
              "inner_macro_f1": max(scores)[0] if scores else np.nan}
    return out, hp_row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--schemes", nargs="+", default=["sgkf", "lopo"])
    ap.add_argument("--levels", nargs="+", default=["powder", "crop"])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--n-jobs", type=int, default=10)
    a = ap.parse_args()
    cfg = common.load_config(a.config)
    log = common.get_logger(cfg, "tabular_baselines")
    labels = common.load_labels(cfg)
    y_of = dict(zip(labels.powder, labels.target_4class))
    cdir = common.cache_dir(cfg)
    data = {"powder": pd.read_csv(cdir / "powder_features.csv"), "crop": pd.read_csv(cdir / "crop_features.csv")}
    for scheme, level, name in itertools.product(a.schemes, a.levels, a.models):
        seeds = cfg["splits"]["sgkf_seeds"] if scheme == "sgkf" else [0]
        mdir = common.out_dir(cfg, "runs", scheme, f"tab_{level}_{name}")
        for seed in seeds:
            fp = mdir / f"preds_seed{seed}.csv"
            if fp.exists():
                continue
            t0 = time.time()
            common.set_seed(cfg["seed"] + seed)
            folds = make_splits(labels, scheme, seed, cfg["splits"]["sgkf_folds"], cfg["splits"]["inner_val_frac"])
            res = Parallel(n_jobs=a.n_jobs)(delayed(run_fold)(name, level, fo, data[level], y_of, cfg, seed)
                                            for fo in folds)
            preds = pd.concat([r[0] for r in res], ignore_index=True)
            preds.insert(0, "seed", seed)
            preds.insert(0, "model", f"tab_{level}_{name}")
            preds.insert(0, "scheme", scheme)
            preds.to_csv(fp, index=False)
            pd.DataFrame([r[1] for r in res]).to_csv(mdir / f"hparams_seed{seed}.csv", index=False)
            pw = preds if level == "powder" else M.aggregate_powder(preds, "mean_prob")
            mf1 = M.macro_f1_fn(pw.y_true.to_numpy(), pw[M.PCOLS].to_numpy())
            log.info("%s %-6s %-18s seed %d: powder macro-F1 %.3f (%.0f s)", scheme, level, name, seed, mf1,
                     time.time() - t0)


if __name__ == "__main__":
    main()
