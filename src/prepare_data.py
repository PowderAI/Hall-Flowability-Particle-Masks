"""Phase A1-A3: audit, crop extraction (uint8 memmap), per-crop features, powder-level features, D4 invariance.

Usage:  python src/prepare_data.py [--stride 200] [--force]
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image

import common
import features as F

_CROPS = None
_FEAT_KW = None


def _grid(h: int, w: int, size: int, stride: int):
    ys = list(range(0, h - size + 1, stride))
    xs = list(range(0, w - size + 1, stride))
    return [(y, x) for y in ys for x in xs]


def audit(cfg, labels, masks, extra, log):
    tab = labels[["powder", "target_4class", "class_name", "ord_rank", "flow_raw", "flow_rate_s"]].copy()
    tab = tab.merge(masks.groupby("powder").size().rename("n_masks").reset_index(), on="powder")
    tab.to_csv(common.out_dir(cfg, "tables") / "A1_powder_audit.csv", index=False)
    by_cls = tab.groupby(["target_4class", "class_name"]).agg(n_powders=("powder", "size"), n_masks=("n_masks", "sum"),
                                                             flow_min_s=("flow_rate_s", "min"),
                                                             flow_max_s=("flow_rate_s", "max")).reset_index()
    by_cls.to_csv(common.out_dir(cfg, "tables") / "A1_class_audit.csv", index=False)
    log.info("A1 audit: %d powders, %d masks; mask folders not in labels (ignored): %s",
             len(tab), int(tab.n_masks.sum()), extra)
    log.info("A1 per class:\n%s", by_cls.to_string(index=False))
    # quick shape/dtype check of every mask header + a sample of value sets
    bad = []
    for p in masks["path"]:
        with Image.open(p) as im:
            if im.size != (2048, 1532) or im.mode not in ("L", "1", "P"):
                bad.append((p, im.size, im.mode))
    if bad:
        raise common.DataAssumptionError(f"{len(bad)} masks with unexpected size/mode, e.g. {bad[:3]}")
    return tab


def extract_crops(cfg, labels, masks, log):
    size, stride = int(cfg["crops"]["size"]), int(cfg["crops"]["stride"])
    lo, hi = cfg["crops"]["min_coverage"], cfg["crops"]["max_coverage"]
    lab = labels.set_index("powder")
    keep, rows, n_drop_lo, n_drop_hi = [], [], 0, 0
    for _, r in masks.iterrows():
        a = np.array(Image.open(r.path))
        if a.dtype != np.uint8 or not set(np.unique(a)).issubset({0, 255}):
            raise common.DataAssumptionError(f"mask not binary uint8 0/255: {r.path}")
        for (y, x) in _grid(*a.shape, size, stride):
            c = a[y:y + size, x:x + size]
            cov = float((c > 0).mean())
            if cov < lo:
                n_drop_lo += 1
                continue
            if cov > hi:
                n_drop_hi += 1
                continue
            keep.append(c.copy())
            rows.append({"powder": r.powder, "image": r.image, "y": y, "x": x,
                         "target_4class": int(lab.loc[r.powder, "target_4class"]),
                         "ord_rank": int(lab.loc[r.powder, "ord_rank"])})
    idx = pd.DataFrame(rows)
    idx.insert(0, "crop_id", np.arange(len(idx)))
    cdir = common.cache_dir(cfg)
    mm = np.lib.format.open_memmap(cdir / "crops.npy", mode="w+", dtype=np.uint8, shape=(len(keep), size, size))
    for i, c in enumerate(keep):
        mm[i] = c
    mm.flush()
    del mm
    idx.to_csv(cdir / "crop_index.csv", index=False)
    stats = {"stride": stride, "n_crops_kept": len(idx), "n_dropped_low_cov": n_drop_lo,
             "n_dropped_high_cov": n_drop_hi, "grid_per_image": len(_grid(1532, 2048, size, stride))}
    with open(cdir / "crop_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    log.info("A2 crops: %s", stats)
    return idx


def _init_worker(path, kw):
    global _CROPS, _FEAT_KW
    _CROPS = np.load(path, mmap_mode="r")
    _FEAT_KW = kw


def _feat_chunk(ids):
    return [dict(crop_id=int(i), **F.crop_features(np.asarray(_CROPS[i]), **_FEAT_KW)) for i in ids]


def compute_features(cfg, idx, log):
    cdir = common.cache_dir(cfg)
    kw = dict(radii=tuple(cfg["features"]["granulometry_radii"]), min_area=cfg["features"]["circ_min_area_px"],
              min_particles=cfg["features"]["circ_min_particles"])
    ids = idx["crop_id"].to_numpy()
    chunks = np.array_split(ids, max(1, len(ids) // 50))
    t0 = time.time()
    out = []
    with Pool(cfg["features"]["n_workers"], initializer=_init_worker, initargs=(str(cdir / "crops.npy"), kw)) as pool:
        for i, res in enumerate(pool.imap(_feat_chunk, chunks)):
            out += res
            if i % 40 == 0:
                log.info("  features %d/%d crops (%.0f s)", len(out), len(ids), time.time() - t0)
    feats = pd.DataFrame(out).sort_values("crop_id")
    feats = idx.merge(feats, on="crop_id")
    feats.to_csv(cdir / "crop_features.csv", index=False)
    log.info("A3 features done in %.0f s; NaN fraction per feature:\n%s", time.time() - t0,
             feats[F.FEATURE_NAMES].isna().mean().round(4).to_string())
    return feats


def powder_features(cfg, feats, log):
    g = feats.groupby("powder")
    pf = pd.concat([g[F.FEATURE_NAMES].mean().add_suffix("_mean"), g[F.FEATURE_NAMES].std().add_suffix("_std")], axis=1)
    pf["n_crops"] = g.size()
    pf["circ_med_nan_frac"] = g["circ_med"].apply(lambda s: s.isna().mean())
    first = g[["target_4class", "ord_rank"]].first()
    pf = first.join(pf).reset_index()
    pf.to_csv(common.cache_dir(cfg) / "powder_features.csv", index=False)
    log.info("A3 powder-level features: %d powders x %d columns", *pf.shape)
    return pf


def invariance_check(cfg, idx, log):
    cdir = common.cache_dir(cfg)
    crops = np.load(cdir / "crops.npy", mmap_mode="r")
    rng = np.random.default_rng(cfg["seed"])
    sel = rng.choice(len(idx), size=min(cfg["features"]["invariance_n_crops"], len(idx)), replace=False)
    kw = dict(radii=tuple(cfg["features"]["granulometry_radii"]), min_area=cfg["features"]["circ_min_area_px"],
              min_particles=cfg["features"]["circ_min_particles"])
    rows = []
    for i in sel:
        c = np.asarray(crops[i])
        ref = F.crop_features(c, **kw)
        ref["branch_density_raw_no_d4avg"] = F.branch_density(c > 0, d4_average=False)
        for k, fl in F.D4[1:]:
            ct = F.d4_transform(c, k, fl)
            t = F.crop_features(ct, **kw)
            t["branch_density_raw_no_d4avg"] = F.branch_density(ct > 0, d4_average=False)
            for n in F.FEATURE_NAMES + ["branch_density_raw_no_d4avg"]:
                a, b = ref[n], t[n]
                nan_mismatch = np.isnan(a) != np.isnan(b)
                d = 0.0 if (np.isnan(a) and np.isnan(b)) else (np.inf if nan_mismatch else abs(a - b))
                rows.append({"crop_id": int(i), "k_rot90": k, "flip": fl, "feature": n, "ref": a, "abs_dev": d,
                             "rel_dev": d / (abs(a) + 1e-12) if np.isfinite(d) else np.inf})
    df = pd.DataFrame(rows)
    df.to_csv(common.out_dir(cfg, "logs") / "feature_d4_invariance_raw.csv", index=False)
    summ = df.groupby("feature").agg(max_abs_dev=("abs_dev", "max"), max_rel_dev=("rel_dev", "max"),
                                     mean_abs_dev=("abs_dev", "mean"),
                                     frac_nonzero=("abs_dev", lambda s: float((s > 1e-9).mean()))).reset_index()
    summ.to_csv(common.out_dir(cfg, "tables") / "feature_d4_invariance.csv", index=False)
    log.info("A3 D4 invariance on %d crops x 7 transforms:\n%s", len(sel), summ.to_string(index=False))
    return summ


def audit_figure(cfg, tab):
    import matplotlib.pyplot as plt
    import figstyle as S
    S.setup()
    fig, axs = plt.subplots(1, 2, figsize=(S.DOUBLE, 55 * S.MM), gridspec_kw={"width_ratios": [1, 2]})
    cnt = tab.groupby("target_4class").size()
    ax = axs[0]
    for j, c in enumerate(S.CLASS_ORDER):
        ax.bar(j, cnt[c], color=S.CLASS_COLORS[c])
        ax.text(j, cnt[c] + 0.3, str(cnt[c]), ha="center", fontsize=6)
    ax.set_xticks(range(4), [S.CLASS_SHORT[c] for c in S.CLASS_ORDER])
    ax.set_ylabel("Number of powders")
    S.panel_label(ax, "a")
    ax = axs[1]
    t = tab[tab.flow_rate_s.notna()].sort_values("flow_rate_s").reset_index(drop=True)
    ax.scatter(range(len(t)), t.flow_rate_s, c=[S.CLASS_COLORS[c] for c in t.target_4class], s=12, zorder=3)
    ax.set_yscale("log")
    for b in cfg["data"]["flow_boundaries_s"]:
        ax.axhline(b, color="0.5", ls="--", lw=0.6)
    ax.set_xticks(range(len(t)), t.powder, rotation=70, ha="right", fontsize=5)
    ax.set_ylabel("Hall flow time (s)")
    S.panel_label(ax, "b", x=-0.09)
    S.save(fig, common.out_dir(cfg, "figures"), "A1_audit")
    tab.to_csv(common.out_dir(cfg, "figures", "data") / "A1_audit.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--stride", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-invariance", action="store_true")
    a = ap.parse_args()
    cfg = common.load_config(a.config)
    if a.stride:
        cfg["crops"]["stride"] = a.stride
    log = common.get_logger(cfg, "prepare_data")
    common.write_versions(cfg)
    labels = common.load_labels(cfg)
    masks, extra = common.list_masks(cfg, labels)
    tab = audit(cfg, labels, masks, extra, log)
    if int(cfg["crops"]["stride"]) == int(cfg["crops"]["size"]):
        audit_figure(cfg, tab)
    cdir = common.cache_dir(cfg)
    if a.force or not (cdir / "crop_index.csv").exists():
        idx = extract_crops(cfg, labels, masks, log)
    else:
        idx = pd.read_csv(cdir / "crop_index.csv")
        log.info("A2 crops cached: %d", len(idx))
    if a.force or not (cdir / "crop_features.csv").exists():
        feats = compute_features(cfg, idx, log)
    else:
        feats = pd.read_csv(cdir / "crop_features.csv")
        log.info("A3 features cached")
    powder_features(cfg, feats, log)
    pc = feats.groupby("target_4class").agg(n_crops=("crop_id", "size")).reset_index()
    log.info("crops per class:\n%s", pc.to_string(index=False))
    if not a.skip_invariance and int(cfg["crops"]["stride"]) == int(cfg["crops"]["size"]):
        invariance_check(cfg, idx, log)


if __name__ == "__main__":
    main()
