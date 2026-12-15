"""Verification checks that must pass (writes logs/checks_report.json + tables/unit_checks.csv).

1 no powder in both train and test (splits + every saved fold)   2 scalers fit on training rows only
3 feature NaN handling                                             4 D4 invariance of the features
5 overfit-one-batch (CNN)                                          6 label shuffle -> chance-level performance
Usage: python src/checks.py [--skip-gpu]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import common
import metrics as M
from features import FEATURE_NAMES
from preprocess import FeaturePreprocessor
from splits import assert_disjoint, make_splits


def check_splits(cfg, labels):
    n = 0
    for s in cfg["splits"]["sgkf_seeds"]:
        for fo in make_splits(labels, "sgkf", s, cfg["splits"]["sgkf_folds"], cfg["splits"]["inner_val_frac"]):
            assert_disjoint(fo)
            n += 1
    for fo in make_splits(labels, "lopo", 0, inner_val_frac=cfg["splits"]["inner_val_frac"]):
        assert_disjoint(fo)
        n += 1
    # saved deep folds: test powders of preds.csv must not be in the stored train/val lists
    n_saved = 0
    for meta in Path(cfg["paths"]["out_root"], "runs").glob("*/*/seed*_fold*/meta.json"):
        m = json.load(open(meta))
        fo = m["fold"]
        assert_disjoint(fo)
        pr = pd.read_csv(meta.parent / "preds.csv", usecols=["powder"])
        assert set(pr.powder) == set(fo["test"]), meta
        n_saved += 1
    # saved tabular predictions: regenerate folds, test powders must match
    for fp in Path(cfg["paths"]["out_root"], "runs").glob("*/tab_*/preds_seed*.csv"):
        d = pd.read_csv(fp, usecols=["scheme", "seed", "fold", "powder"])
        sc, sd = d.scheme.iloc[0], int(d.seed.iloc[0])
        folds = make_splits(labels, sc, sd, cfg["splits"]["sgkf_folds"], cfg["splits"]["inner_val_frac"])
        for f, g in d.groupby("fold"):
            assert set(g.powder) == set(folds[f]["test"]), fp
        n_saved += 1
    return True, f"{n} generated folds disjoint; {n_saved} saved prediction sets consistent with their folds"


def check_scaler(cfg, labels):
    feats = pd.read_csv(common.cache_dir(cfg) / "crop_features.csv")
    fo = make_splits(labels, "sgkf", 0, cfg["splits"]["sgkf_folds"])[0]
    tr = feats[feats.powder.isin(fo["train"])]
    te = feats[feats.powder.isin(fo["test"])]
    pp = FeaturePreprocessor(FEATURE_NAMES, ["granulometric_r50_px", "branch_density_per1000skel"], 1.0, ["circ_med"])
    pp.fit(tr)
    before = (pp.mean_.copy(), pp.std_.copy(), pp.median_.copy())
    Zte = pp.transform(te)
    ok = all((a == b).all() for a, b in zip(before, (pp.mean_, pp.std_, pp.median_)))  # transform does not refit
    Ztr = pp.transform(tr)
    ok &= np.allclose(Ztr[:, :5].mean(0), 0, atol=1e-5) and np.allclose(Ztr[:, :5].std(0), 1, atol=1e-3)
    ok &= not np.allclose(Zte[:, :5].mean(0), 0, atol=1e-3)  # test not re-centred -> test stats unused
    ok &= pp.n_fit_ == len(tr)
    # every saved deep preprocessor was fit on exactly the crops of its training powders
    import joblib
    n_chk = 0
    for meta in list(Path(cfg["paths"]["out_root"], "runs").glob("*/*/seed*_fold*/meta.json"))[:200]:
        ppf = meta.parent / "preprocessor.joblib"
        if not ppf.exists():
            continue
        m = json.load(open(meta))
        stride = m["spec"]["stride"] or common.default_stride(cfg)
        if stride != common.default_stride(cfg):
            continue
        p2 = joblib.load(ppf)
        ok &= p2.n_fit_ == int(feats.powder.isin(m["fold"]["train"]).sum())
        n_chk += 1
    return bool(ok), f"train-only fit verified on a fold; {n_chk} saved fold preprocessors have n_fit == #train-powder crops"


def check_nan(cfg):
    feats = pd.read_csv(common.cache_dir(cfg) / "crop_features.csv")
    pp = FeaturePreprocessor(FEATURE_NAMES, ["granulometric_r50_px", "branch_density_per1000skel"], 1.0, ["circ_med"])
    Z = pp.fit_transform(feats)
    ind = Z[:, -1]
    ok = np.isfinite(Z).all() and np.array_equal(ind.astype(bool), feats.circ_med.isna().to_numpy())
    imputed = Z[feats.circ_med.isna().to_numpy(), FEATURE_NAMES.index("circ_med")]
    med_z = (feats.circ_med.median() - pp.mean_["circ_med"]) / pp.std_["circ_med"]
    ok &= np.allclose(imputed, med_z, atol=1e-5)
    return bool(ok), (f"{int(ind.sum())} NaN circ_med ({ind.mean():.1%}) -> indicator + train median; output finite; "
                      f"log1p chosen for {pp.log_cols_}")


def check_d4(cfg):
    t = pd.read_csv(common.out_dir(cfg, "tables") / "feature_d4_invariance.csv")
    t5 = t[t.feature.isin(FEATURE_NAMES)]
    mx = float(t5.max_abs_dev.max())
    raw = t[t.feature == "branch_density_raw_no_d4avg"]
    msg = f"max |dev| over 5 features = {mx:.2e}"
    if len(raw):
        msg += f"; raw (non-averaged) branch density max rel dev = {float(raw.max_rel_dev.iloc[0]):.1%}"
    return mx < 1e-6, msg


def check_overfit_one_batch(cfg, labels):
    import torch
    import train_deep as T
    torch.backends.cudnn.benchmark = False
    common.set_seed(0)
    store = T.CropStore(cfg, common.default_stride(cfg))
    rng = np.random.default_rng(0)
    # 8 crops per class (32); 4 per class (16) when the config needs micro-batches (large crops, 8 GB GPU)
    per_cls = 4 if cfg["deep"].get("micro_batch_size") else 8
    ids = np.concatenate([rng.choice(np.where(store.index.target_4class == c)[0], per_cls, replace=False)
                          for c in range(4)])
    spec = T.get_spec("mm_resnet18")
    X_tab, _ = T.tab_matrix(store, labels.powder.tolist(), spec)
    dev = torch.device("cuda")
    model = T.FlowNet(spec, X_tab.shape[1]).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    y = torch.from_numpy(store.index.target_4class.to_numpy()[ids]).long().to(dev)
    img, tab = T.to_input(store, ids, X_tab, dev, True)
    for it in range(150):
        model.train()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(img, tab)
        loss = torch.nn.functional.cross_entropy(out.float(), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        acc = (model(img, tab).argmax(1) == y).float().mean().item()
    return acc == 1.0 and loss.item() < 0.05, f"{len(ids)}-crop batch, 150 steps: final loss {loss.item():.4f}, acc {acc:.3f}"


def check_label_shuffle(cfg, labels):
    """Tabular (powder-level logistic regression and random forest, LOPO) with permuted labels, 20 permutations;
    plus deep shuffled-label runs if present (runs/sgkf/*__shuffle)."""
    import tabular_baselines as TB
    pf = pd.read_csv(common.cache_dir(cfg) / "powder_features.csv")
    res = {}
    for name, hp in [("logreg", {"C": 1.0}), ("rf", {"max_depth": None, "min_samples_leaf": 1})]:
        f1s = []
        for k in range(20):
            rng = np.random.default_rng(1000 + k)
            d = pf.copy()
            d["target_4class"] = rng.permutation(d.target_4class.to_numpy())
            P = np.zeros((len(d), 4))
            for i in range(len(d)):
                tr, te = d.drop(index=i), d.iloc[[i]]
                P[i] = TB.fit_predict(name, hp, "powder", tr, te, k)[0]
            f1s.append(M.macro_f1_fn(d.target_4class.to_numpy(), P))
        res[name] = (float(np.mean(f1s)), float(np.std(f1s)))
    deep = {}
    for d in Path(cfg["paths"]["out_root"], "runs", "sgkf").glob("*__shuffle"):
        ps = [pd.read_csv(f) for f in d.glob("seed*_fold*/preds.csv")]
        if ps:
            pw = M.aggregate_powder(pd.concat(ps))
            deep[d.name] = float(M.macro_f1_fn(pw.y_true.to_numpy(), pw[M.PCOLS].to_numpy()))
    ok = all(m < 0.40 for m, _ in res.values()) and all(v < 0.40 for v in deep.values())
    msg = "; ".join(f"{k}: macro-F1 {m:.3f}+/-{s:.3f}" for k, (m, s) in res.items())
    msg += "; deep: " + (", ".join(f"{k} {v:.3f}" for k, v in deep.items()) if deep else "not run yet")
    return ok, msg + " (chance ~0.25)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--skip-gpu", action="store_true")
    a = ap.parse_args()
    cfg = common.load_config(a.config)
    log = common.get_logger(cfg, "checks")
    labels = common.load_labels(cfg)
    checks = [("no_powder_in_train_and_test", lambda: check_splits(cfg, labels)),
              ("scaler_fit_on_train_only", lambda: check_scaler(cfg, labels)),
              ("feature_nan_handling", lambda: check_nan(cfg)),
              ("d4_feature_invariance", lambda: check_d4(cfg)),
              ("label_shuffle_chance_level", lambda: check_label_shuffle(cfg, labels))]
    if not a.skip_gpu:
        checks.insert(4, ("overfit_one_batch_cnn", lambda: check_overfit_one_batch(cfg, labels)))
    rows = []
    for name, fn in checks:
        try:
            ok, msg = fn()
        except AssertionError as e:
            ok, msg = False, f"assertion failed: {e}"
        rows.append({"check": name, "passed": bool(ok), "detail": msg})
        log.info("%-30s %s  %s", name, "PASS" if ok else "FAIL", msg)
    pd.DataFrame(rows).to_csv(common.out_dir(cfg, "tables") / "unit_checks.csv", index=False)
    with open(common.out_dir(cfg, "logs") / "checks_report.json", "w") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
