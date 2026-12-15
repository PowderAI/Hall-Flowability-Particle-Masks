"""Powder-grouped splits. make_splits() is the ONLY place outer/inner splits are created."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def _inner_val(train_powders: list[str], y_of: dict, frac: float, seed: int) -> list[str]:
    """Class-stratified ~frac of the training powders, at least one powder per class present (if that class has >= 2)."""
    rng = np.random.default_rng(seed)
    val = []
    by_cls = {}
    for p in train_powders:
        by_cls.setdefault(y_of[p], []).append(p)
    for c in sorted(by_cls):
        ps = sorted(by_cls[c])
        if len(ps) < 2:
            continue
        k = max(1, int(round(frac * len(ps))))
        val += list(rng.choice(ps, size=k, replace=False))
    return sorted(val)


def make_splits(labels: pd.DataFrame, scheme: str, seed: int = 0, n_folds: int = 5,
                inner_val_frac: float = 0.15) -> list[dict]:
    """Return a list of folds: {scheme, seed, fold, train, val, test} (lists of powder names).

    scheme 'lopo': leave-one-powder-out (one fold per powder, seed only drives the inner-val draw).
    scheme 'sgkf': StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed), stratified on class.
    'train' excludes the inner-validation powders; 'val' is used for early stopping only.
    """
    powders = labels["powder"].tolist()
    y = labels["target_4class"].to_numpy()
    y_of = dict(zip(powders, y))
    folds = []
    if scheme == "lopo":
        outer = [([q for q in powders if q != p], [p]) for p in powders]
    elif scheme == "sgkf":
        sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        outer = [([powders[i] for i in tr], [powders[i] for i in te])
                 for tr, te in sgkf.split(np.zeros(len(powders)), y, groups=powders)]
    else:
        raise ValueError(scheme)
    for f, (tr, te) in enumerate(outer):
        val = _inner_val(tr, y_of, inner_val_frac, seed * 1000 + f)
        train = sorted(set(tr) - set(val))
        fold = {"scheme": scheme, "seed": seed, "fold": f, "train": train, "val": val, "test": sorted(te)}
        assert_disjoint(fold)
        assert set(train) | set(val) | set(te) == set(powders)
        folds.append(fold)
    tested = sorted(p for fo in folds for p in fo["test"])
    assert tested == sorted(powders), "every powder must be tested exactly once per seed"
    return folds


def assert_disjoint(fold: dict) -> None:
    tr, va, te = set(fold["train"]), set(fold["val"]), set(fold["test"])
    assert not (tr & va), f"train/val overlap {tr & va}"
    assert not (tr & te), f"train/test overlap {tr & te}"
    assert not (va & te), f"val/test overlap {va & te}"


def inner_cv(train_powders: list[str], y_of: dict, n_splits: int, seed: int):
    """Inner StratifiedGroupKFold over training powders (for tabular hyper-parameter grids)."""
    ps = np.array(sorted(train_powders))
    yy = np.array([y_of[p] for p in ps])
    k = min(n_splits, int(np.bincount(yy, minlength=4)[np.bincount(yy, minlength=4) > 0].min()))
    k = max(2, k)
    sg = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    return [(list(ps[a]), list(ps[b])) for a, b in sg.split(np.zeros(len(ps)), yy, groups=ps)]


def fold_composition(folds: list[dict], labels: pd.DataFrame) -> pd.DataFrame:
    y_of = dict(zip(labels.powder, labels.target_4class))
    rows = []
    for fo in folds:
        for part in ("train", "val", "test"):
            cnt = np.bincount([y_of[p] for p in fo[part]], minlength=4)
            rows.append({"scheme": fo["scheme"], "seed": fo["seed"], "fold": fo["fold"], "part": part,
                         "n": len(fo[part]), **{f"n_class{c}": int(cnt[c]) for c in range(4)},
                         "powders": ";".join(fo[part]) if part != "train" else ""})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import argparse
    import common
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    cfg = common.load_config(ap.parse_args().config)
    labels = common.load_labels(cfg)
    allf = make_splits(labels, "lopo", 0, inner_val_frac=cfg["splits"]["inner_val_frac"])
    for s in cfg["splits"]["sgkf_seeds"]:
        allf += make_splits(labels, "sgkf", s, cfg["splits"]["sgkf_folds"], cfg["splits"]["inner_val_frac"])
    comp = fold_composition(allf, labels)
    comp.to_csv(common.out_dir(cfg, "tables") / "A4_fold_composition.csv", index=False)
    t = comp[(comp.scheme == "sgkf") & (comp.part == "test")]
    print(t[["seed", "fold", "n", "n_class0", "n_class1", "n_class2", "n_class3"]].to_string(index=False))
    v = comp[comp.part == "val"]
    print("inner-val size: min %d max %d" % (v.n.min(), v.n.max()))
