"""Phase C explainability + MIL: permutation importance (multimodal), SHAP (XGBoost, powder level), Grad-CAM (ResNet18),
UMAP/t-SNE of out-of-fold crop embeddings, attention-based MIL on frozen CNN embeddings.

Usage: python src/explain.py [--steps perm shap gradcam umap mil]
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import ast  # noqa: E402
import json  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import common  # noqa: E402
import metrics as M  # noqa: E402
import train_deep as T  # noqa: E402
from features import FEATURE_NAMES  # noqa: E402
from splits import make_splits  # noqa: E402


def fold_dirs(cfg, scheme, model):
    return sorted((Path(cfg["paths"]["out_root"]) / "runs" / scheme / model).glob("seed*_fold*"))


@torch.no_grad()
def embed_all(model, store, ids, X_tab, cfg, device, parts="both"):
    """Return image embedding and tabular embedding separately (no head)."""
    model.eval()
    zi, zt = [], []
    bs = int(cfg["deep"].get("eval_batch_size", 128))  # large crops: smaller inference batch (8 GB GPU)
    for i in range(0, len(ids), bs):
        b = ids[i:i + bs]
        img, tab = T.to_input(store, b, X_tab, device, True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if model.backbone is not None:
                zi.append(model.backbone(img).float().cpu())
            if model.tab is not None:
                zt.append(model.tab(tab).float().cpu())
    return (torch.cat(zi) if zi else None), (torch.cat(zt) if zt else None)


# ----------------------------------------------------------------------------- permutation importance
def permutation_importance(cfg, log, model_name="mm_resnet18", n_rep=10):
    device = torch.device("cuda")
    store = T.CropStore(cfg, common.default_stride(cfg))
    rows = []
    for fdir in fold_dirs(cfg, "sgkf", model_name):
        model, ck, pp = T.load_model(fdir, device)
        fold = ck["fold"]
        X_tab = pp.transform(store.index)
        names = pp.out_names
        test_ids = np.concatenate([store.by_powder[p] for p in fold["test"]])
        zi, _ = embed_all(model, store, test_ids, X_tab, cfg, device)
        Xt = X_tab[test_ids]
        y = store.index.target_4class.to_numpy()[test_ids]
        pw_of = store.index.powder.to_numpy()[test_ids]

        def score(Xp):
            with torch.no_grad():
                t = model.tab(torch.from_numpy(Xp).to(device)).float()
                z = torch.cat([zi.to(device), t], 1)
                P = T.logits_to_class_probs(model.head_forward(z), ck["spec"]["ordinal"]).cpu().numpy()
            d = pd.DataFrame({"powder": pw_of, "y_true": y})
            d[M.PCOLS] = P
            pw = M.aggregate_powder(d)
            Pp, yp = pw[M.PCOLS].to_numpy(), pw.y_true.to_numpy()
            return (M.macro_f1_fn(yp, Pp), -np.log(np.clip(Pp[np.arange(len(yp)), yp], 1e-7, 1)).mean(),
                    -np.log(np.clip(P[np.arange(len(y)), y], 1e-7, 1)).mean())

        base = score(Xt)
        rng = np.random.default_rng(int(fold["seed"]) * 100 + int(fold["fold"]))
        for f in FEATURE_NAMES:
            cols = [i for i, n in enumerate(names) if n == f or n == f"{f}_missing"]  # permute value + indicator jointly
            for r in range(n_rep):
                Xp = Xt.copy()
                perm = rng.permutation(len(Xp))
                Xp[:, cols] = Xt[perm][:, cols]
                s = score(Xp)
                rows.append({"seed": fold["seed"], "fold": fold["fold"], "feature": f, "rep": r,
                             "drop_powder_macro_f1": base[0] - s[0], "increase_powder_logloss": s[1] - base[1],
                             "increase_crop_logloss": s[2] - base[2]})
        log.info("perm importance %s done", fdir.name)
    df = pd.DataFrame(rows)
    df.to_csv(common.out_dir(cfg, "logs") / "permutation_importance_raw.csv", index=False)
    g = df.groupby(["seed", "fold", "feature"]).mean(numeric_only=True).reset_index()
    s = g.groupby("feature").agg(drop_powder_macro_f1_mean=("drop_powder_macro_f1", "mean"),
                                 drop_powder_macro_f1_sd=("drop_powder_macro_f1", "std"),
                                 increase_crop_logloss_mean=("increase_crop_logloss", "mean"),
                                 increase_crop_logloss_sd=("increase_crop_logloss", "std"),
                                 increase_powder_logloss_mean=("increase_powder_logloss", "mean"),
                                 n_folds=("fold", "size")).reset_index()
    s.to_csv(common.out_dir(cfg, "tables") / "permutation_importance_multimodal.csv", index=False)
    s.to_csv(common.out_dir(cfg, "figures", "data") / "fig10_permutation_importance.csv", index=False)
    log.info("permutation importance:\n%s", s.to_string(index=False))


# ----------------------------------------------------------------------------- SHAP
def shap_xgb(cfg, log):
    import shap
    import tabular_baselines as TB
    from preprocess import FeaturePreprocessor
    pf = pd.read_csv(common.cache_dir(cfg) / "powder_features.csv")
    hp_files = sorted((Path(cfg["paths"]["out_root"]) / "runs" / "sgkf" / "tab_powder_xgb").glob("hparams_seed*.csv"))
    hps = Counter(h for f in hp_files for h in pd.read_csv(f).hparams)
    hp = ast.literal_eval(hps.most_common(1)[0][0]) if hps else {"max_depth": 2, "n_estimators": 100}
    cols = TB.feature_columns("powder")
    pp = FeaturePreprocessor(cols, ["granulometric_r50_px", "branch_density_per1000skel"], 1.0, TB.nan_columns("powder"))
    X = pp.fit_transform(pf)
    y = pf.target_4class.to_numpy()
    est = TB.make_estimator("xgb", hp, 0)
    est.fit(X, y, sample_weight=TB.class_balanced_weights(y))
    try:
        sv = shap.TreeExplainer(est).shap_values(X)  # (n, f, classes) or list
        sv = np.stack(sv, -1) if isinstance(sv, list) else np.asarray(sv)
        engine = f"shap {shap.__version__} TreeExplainer"
    except ValueError:
        # shap's XGBoost loader cannot parse the vector base_score of xgboost >= 3: use XGBoost's own TreeSHAP
        # implementation (same exact path-dependent TreeSHAP algorithm, Lundberg et al. 2020)
        import xgboost as xgb
        contrib = est.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)  # (n, classes, f+1)
        sv = np.transpose(contrib[:, :, :-1], (0, 2, 1))
        engine = f"xgboost {xgb.__version__} native TreeSHAP (pred_contribs)"
    log.info("SHAP engine: %s", engine)
    names = pp.out_names
    rows = []
    for j, n in enumerate(names):
        r = {"feature": n, "mean_abs_shap_all": float(np.abs(sv[:, j, :]).mean())}
        for c in range(4):
            r[f"mean_abs_shap_c{c}"] = float(np.abs(sv[:, j, c]).mean())
        rows.append(r)
    S = pd.DataFrame(rows).sort_values("mean_abs_shap_all", ascending=False)
    S["hparams"] = str(hp)
    S["engine"] = engine
    S["note"] = f"XGBoost refit on all {len(pf)} powders with the modal inner-CV hyper-parameters (descriptive only)"
    S.to_csv(common.out_dir(cfg, "tables") / "shap_xgb_powder.csv", index=False)
    S.to_csv(common.out_dir(cfg, "figures", "data") / "fig10_shap_xgb.csv", index=False)
    long = []
    for i, p in enumerate(pf.powder):
        for j, n in enumerate(names):
            long.append({"powder": p, "true_class": int(y[i]), "feature": n, "value_z": float(X[i, j]),
                         **{f"shap_c{c}": float(sv[i, j, c]) for c in range(4)}})
    pd.DataFrame(long).to_csv(common.out_dir(cfg, "figures", "data") / "fig10_shap_values_long.csv", index=False)
    log.info("SHAP (XGBoost, hp %s):\n%s", hp, S[["feature", "mean_abs_shap_all"]].to_string(index=False))


# ----------------------------------------------------------------------------- Grad-CAM
def gradcam(cfg, log, model_name="resnet18_img", per_cell=2):
    device = torch.device("cuda")
    store = T.CropStore(cfg, common.default_stride(cfg))
    cand = []
    for fdir in [d for d in fold_dirs(cfg, "sgkf", model_name) if d.name.startswith("seed0_")]:
        pr = pd.read_csv(fdir / "preds.csv")
        pr["pred"] = pr[M.PCOLS].to_numpy().argmax(1)
        pr["conf"] = pr[M.PCOLS].to_numpy().max(1)
        pr["fdir"] = str(fdir)
        cand.append(pr)
    if not cand:
        log.info("no %s runs for Grad-CAM", model_name)
        return
    C = pd.concat(cand)
    sel = []
    rng = np.random.default_rng(0)
    for c in range(4):
        for correct in (True, False):
            sub = C[(C.y_true == c) & ((C.pred == c) == correct)]
            # one crop per powder where possible, most confident first
            sub = sub.sort_values("conf", ascending=False).drop_duplicates("powder")
            sel.append(sub.head(per_cell).assign(correct=correct))
    S = pd.concat(sel)
    maps, meta = [], []
    for fdir, g in S.groupby("fdir"):
        model, ck, pp = T.load_model(Path(fdir), device)
        X_tab = pp.transform(store.index)
        acts, grads = {}, {}
        layer = model.backbone.layer4
        h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
        h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
        for _, r in g.iterrows():
            ids = np.array([int(r.crop_id)])
            img, tab = T.to_input(store, ids, X_tab, device, False)
            img.requires_grad_(True)
            model.zero_grad()
            out = model(img.float(), tab)
            out[0, int(r.pred)].backward()
            a, gr = acts["a"].detach()[0], grads["g"].detach()[0]
            w = gr.mean((1, 2), keepdim=True)
            cam = torch.relu((w * a).sum(0))
            cam = torch.nn.functional.interpolate(cam[None, None], size=img.shape[-2:], mode="bilinear",
                                                  align_corners=False)[0, 0]
            cam = (cam / (cam.max() + 1e-8)).cpu().numpy().astype(np.float16)
            maps.append(cam)
            meta.append({"crop_id": int(r.crop_id), "powder": r.powder, "true_class": int(r.y_true),
                         "pred_class": int(r.pred), "conf": float(r.conf), "correct": bool(r.correct),
                         "run": Path(fdir).name})
        h1.remove()
        h2.remove()
    meta = pd.DataFrame(meta)
    np.savez_compressed(common.out_dir(cfg, "figures", "data") / "fig11_gradcam_maps.npz",
                        cams=np.stack(maps), crop_id=meta.crop_id.to_numpy())
    meta.to_csv(common.out_dir(cfg, "figures", "data") / "fig11_gradcam_meta.csv", index=False)
    log.info("Grad-CAM: %d crops", len(meta))


# ----------------------------------------------------------------------------- UMAP / t-SNE
def embeddings_2d(cfg, log, models=("mm_resnet18", "resnet18_img")):
    import umap
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler
    idx = pd.read_csv(common.cache_dir(cfg) / "crop_index.csv")
    out = []
    for m in models:
        fs = [d / "test_embeddings.npz" for d in fold_dirs(cfg, "sgkf", m) if d.name.startswith("seed0_")]
        fs = [f for f in fs if f.exists()]
        if len(fs) < cfg["splits"]["sgkf_folds"]:
            continue
        cid = np.concatenate([np.load(f)["crop_id"] for f in fs])
        E = np.concatenate([np.load(f)["emb"].astype(np.float32) for f in fs])
        E = StandardScaler().fit_transform(E)
        rng = np.random.default_rng(0)
        sub = rng.choice(len(cid), size=min(4000, len(cid)), replace=False)
        U = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=0).fit_transform(E)
        Ts = TSNE(n_components=2, perplexity=40, random_state=0, init="pca").fit_transform(E[sub])
        d = idx.set_index("crop_id").loc[cid].reset_index()[["crop_id", "powder", "target_4class"]]
        d["model"], d["umap1"], d["umap2"] = m, U[:, 0], U[:, 1]
        d["tsne1"], d["tsne2"] = np.nan, np.nan
        d.loc[sub, "tsne1"], d.loc[sub, "tsne2"] = Ts[:, 0], Ts[:, 1]
        out.append(d)
        log.info("UMAP/t-SNE %s: %d crops", m, len(d))
    if out:
        pd.concat(out).to_csv(common.out_dir(cfg, "figures", "data") / "fig12_embeddings_2d.csv", index=False)


# ----------------------------------------------------------------------------- attention MIL
class AttnMIL(nn.Module):
    """Gated attention MIL pooling (Ilse et al., 2018)."""

    def __init__(self, d_in, d_hid=128, d_att=64):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(), nn.Dropout(0.25))
        self.att_v = nn.Linear(d_hid, d_att)
        self.att_u = nn.Linear(d_hid, d_att)
        self.att_w = nn.Linear(d_att, 1)
        self.cls = nn.Linear(d_hid, 4)

    def forward(self, x):  # x: (n_inst, d_in)
        h = self.proj(x)
        a = self.att_w(torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h)))
        a = torch.softmax(a, 0)
        return self.cls((a * h).sum(0, keepdim=True)), a


def mil(cfg, log, cnn_model="mm_resnet18", bag_sample=64, iters=600):
    device = torch.device("cuda")
    store = T.CropStore(cfg, common.default_stride(cfg))
    labels = common.load_labels(cfg)
    y_of = dict(zip(labels.powder, labels.target_4class))
    out_name = f"mil_{cnn_model}"
    for fdir in fold_dirs(cfg, "sgkf", cnn_model):
        odir = common.out_dir(cfg, "runs", "sgkf", out_name, fdir.name)
        if (odir / "preds.csv").exists():
            continue
        model, ck, pp = T.load_model(fdir, device)
        fold = ck["fold"]
        X_tab = pp.transform(store.index)
        used = fold["train"] + fold["val"] + fold["test"]
        ids = np.concatenate([store.by_powder[p] for p in used])
        zi, zt = embed_all(model, store, ids, X_tab, cfg, device)
        Z = torch.cat([z for z in (zi, zt) if z is not None], 1)
        mu, sd = Z.mean(0), Z.std(0) + 1e-6  # (unsupervised) standardisation of embeddings
        pos = {cid: i for i, cid in enumerate(ids)}
        bags = {p: ((Z[[pos[c] for c in store.by_powder[p]]] - mu) / sd).to(device) for p in used}
        seed = cfg["seed"] + 1000 * fold["seed"] + fold["fold"]
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = AttnMIL(Z.shape[1]).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-2)
        cnt = np.bincount([y_of[p] for p in fold["train"]], minlength=4).astype(float)
        w = torch.tensor(np.where(cnt > 0, cnt.sum() / (4 * np.maximum(cnt, 1)), 0), dtype=torch.float32, device=device)
        best, best_state, hist = (-1, -np.inf), None, []
        for it in range(iters):
            net.train()
            p = fold["train"][rng.integers(len(fold["train"]))]
            b = bags[p]
            sub = torch.from_numpy(rng.choice(len(b), size=min(bag_sample, len(b)), replace=False)).to(device)
            logit, _ = net(b[sub])
            loss = nn.functional.cross_entropy(logit, torch.tensor([y_of[p]], device=device), weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if (it + 1) % 25 == 0:
                net.eval()
                with torch.no_grad():
                    Pv = np.vstack([torch.softmax(net(bags[q])[0], 1).cpu().numpy() for q in fold["val"]])
                yv = np.array([y_of[q] for q in fold["val"]])
                sc = (M.macro_f1_fn(yv, Pv), -np.log(np.clip(Pv[np.arange(len(yv)), yv], 1e-7, 1)).mean())
                hist.append({"iter": it + 1, "val_macro_f1": sc[0], "val_loss": -sc[1]})
                if sc > best:
                    best, best_state = sc, {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict(best_state)
        net.eval()
        rows, att = [], []
        with torch.no_grad():
            for q in fold["test"]:
                lg, a = net(bags[q])
                P = torch.softmax(lg, 1).cpu().numpy()[0]
                rows.append({"scheme": "sgkf", "model": out_name, "seed": fold["seed"], "fold": fold["fold"],
                             "powder": q, "crop_id": -1, "y_true": y_of[q], **dict(zip(M.PCOLS, P))})
                att.append(pd.DataFrame({"powder": q, "crop_id": store.by_powder[q], "attention": a.cpu().numpy()[:, 0]}))
        pd.DataFrame(hist).to_csv(odir / "history.csv", index=False)
        pd.concat(att).to_csv(odir / "test_attention.csv", index=False)
        pd.DataFrame(rows).to_csv(odir / "preds.csv", index=False)
        log.info("MIL %s %s done (best val macro-F1 %.3f)", out_name, fdir.name, best[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--steps", nargs="+", default=["shap", "perm", "gradcam", "umap", "mil"])
    a = ap.parse_args()
    cfg = common.load_config(a.config)
    log = common.get_logger(cfg, "explain")
    torch.backends.cudnn.benchmark = False
    common.set_seed(cfg["seed"])
    if "shap" in a.steps:
        shap_xgb(cfg, log)
    if "perm" in a.steps:
        permutation_importance(cfg, log)
    if "gradcam" in a.steps:
        gradcam(cfg, log)
    if "umap" in a.steps:
        embeddings_2d(cfg, log)
    if "mil" in a.steps:
        mil(cfg, log, "mm_resnet18")
        mil(cfg, log, "resnet18_img")


if __name__ == "__main__":
    main()
