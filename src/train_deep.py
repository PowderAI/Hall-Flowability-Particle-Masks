"""Phase B/C: deep models on square mask crops (size from config) (+ 5 crop features). Resumable, deterministic, one fold at a time.

Model names: <base>[__<mod>[__<mod>...]]
  base: resnet18_img | scratch_img | mm_resnet18 | mm_scratch | mm_resnet18_gated | mm_resnet18_moddrop |
        tab_mlp | mm_resnet18_coral
  mods: noaug | nopre | drop-<feature> | stride200 | shuffle (label-shuffle sanity check)
Usage:
  python src/train_deep.py --models mm_resnet18 resnet18_img --scheme sgkf --seeds 0 1 2 3 4
  python src/train_deep.py --models mm_resnet18 --scheme lopo --seeds 0
  python src/train_deep.py --models mm_resnet18 --scheme sgkf --seeds 0 --max-folds 1 --epochs 2   # timing
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as Fnn  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

import common  # noqa: E402
import metrics as M  # noqa: E402
from features import FEATURE_NAMES  # noqa: E402
from preprocess import FeaturePreprocessor  # noqa: E402
from splits import make_splits  # noqa: E402

ORD_RANK_T = torch.tensor([3, 0, 1, 2])          # class id -> ordinal rank
RANK_TO_CLASS = torch.tensor([1, 2, 3, 0])       # ordinal rank -> class id

BASES = {
    "resnet18_img": dict(backbone="resnet18", use_img=True, use_tab=False),
    "scratch_img": dict(backbone="smallcnn", use_img=True, use_tab=False),
    "mm_resnet18": dict(backbone="resnet18", use_img=True, use_tab=True),
    "mm_scratch": dict(backbone="smallcnn", use_img=True, use_tab=True),
    "mm_resnet18_gated": dict(backbone="resnet18", use_img=True, use_tab=True, fusion="gated"),
    "mm_resnet18_moddrop": dict(backbone="resnet18", use_img=True, use_tab=True, modality_dropout=0.3),
    "tab_mlp": dict(backbone=None, use_img=False, use_tab=True),
    "mm_resnet18_coral": dict(backbone="resnet18", use_img=True, use_tab=True, ordinal=True),
}


def get_spec(name: str) -> dict:
    parts = name.split("__")
    spec = dict(fusion="concat", modality_dropout=0.0, ordinal=False, pretrained=True, aug=True,
                drop_features=[], stride=None, shuffle_labels=False)  # stride None = config default
    spec.update(BASES[parts[0]])
    if spec["backbone"] == "smallcnn":
        spec["pretrained"] = False
    for m in parts[1:]:
        if m == "noaug":
            spec["aug"] = False
        elif m == "nopre":
            spec["pretrained"] = False
        elif m.startswith("drop-"):
            f = m[5:]
            assert f in FEATURE_NAMES, f
            spec["drop_features"].append(f)
        elif m.startswith("stride"):
            spec["stride"] = int(m[6:])
        elif m == "shuffle":
            spec["shuffle_labels"] = True
        else:
            raise ValueError(f"unknown modifier {m}")
    spec["name"] = name
    return spec


# ----------------------------------------------------------------------------- networks
class SmallCNN(nn.Module):
    def __init__(self, width=(16, 32, 64, 128, 256)):
        super().__init__()
        layers, c_in = [], 1
        for i, c in enumerate(width):
            layers += [nn.Conv2d(c_in, c, 3, stride=2 if i else 2, padding=1, bias=False), nn.BatchNorm2d(c),
                       nn.ReLU(inplace=True), nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c),
                       nn.ReLU(inplace=True)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = width[-1]

    def forward(self, x):
        return self.pool(self.features(x)).flatten(1)


def make_resnet18(pretrained: bool):
    import torchvision
    w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = torchvision.models.resnet18(weights=w)
    old = net.conv1
    net.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
    with torch.no_grad():
        net.conv1.weight.copy_(old.weight.sum(1, keepdim=True))  # sum RGB filters -> 1 channel
    net.fc = nn.Identity()
    net.out_dim = 512
    return net


class FlowNet(nn.Module):
    def __init__(self, spec: dict, n_tab: int):
        super().__init__()
        self.spec = spec
        d = 0
        self.backbone = None
        if spec["use_img"]:
            self.backbone = make_resnet18(spec["pretrained"]) if spec["backbone"] == "resnet18" else SmallCNN()
            d += self.backbone.out_dim
        self.tab = None
        if spec["use_tab"]:
            self.tab = nn.Sequential(nn.Linear(n_tab, 32), nn.ReLU(inplace=True), nn.Linear(32, 32), nn.ReLU(inplace=True))
            d += 32
        self.gate = nn.Sequential(nn.Linear(d, d), nn.Sigmoid()) if spec["fusion"] == "gated" else None
        self.drop = nn.Dropout(0.2)
        if spec["ordinal"]:  # CORAL: shared weight vector, K-1 ordered biases
            self.head = nn.Linear(d, 1, bias=False)
            self.coral_bias = nn.Parameter(torch.tensor([1.0, 0.0, -1.0]))
        else:
            self.head = nn.Linear(d, 4)

    def embed(self, img, tab):
        zs = []
        if self.backbone is not None:
            zs.append(self.backbone(img).float())
        if self.tab is not None:
            t = self.tab(tab)
            if self.training and self.spec["modality_dropout"] > 0:
                keep = (torch.rand(t.shape[0], 1, device=t.device) > self.spec["modality_dropout"]).float()
                t = t * keep
            zs.append(t.float())
        return torch.cat(zs, 1)

    def head_forward(self, z):
        if self.gate is not None:
            z = z * self.gate(z)
        out = self.head(self.drop(z))
        if self.spec["ordinal"]:
            out = out + self.coral_bias
        return out

    def forward(self, img, tab):
        return self.head_forward(self.embed(img, tab))


def logits_to_class_probs(out: torch.Tensor, ordinal: bool) -> torch.Tensor:
    """Return (B,4) probabilities in CLASS-ID order (0 No flow, 1 Fast, 2 Moderate, 3 Slow)."""
    if not ordinal:
        return torch.softmax(out.float(), 1)
    s = torch.sigmoid(out.float())                      # P(rank > k), k = 0..2
    s = torch.cummin(s, dim=1).values                    # enforce monotonicity
    pr = torch.stack([1 - s[:, 0], s[:, 0] - s[:, 1], s[:, 1] - s[:, 2], s[:, 2]], 1).clamp_min(1e-6)
    pr = pr / pr.sum(1, keepdim=True)                    # rank order
    return pr[:, ORD_RANK_T.to(out.device)]              # class c <- rank ORD_RANK[c]


def loss_fn(out, y, class_w, spec, label_smoothing):
    if not spec["ordinal"]:
        return Fnn.cross_entropy(out.float(), y, weight=class_w, label_smoothing=label_smoothing)
    r = ORD_RANK_T.to(y.device)[y]
    tgt = (r[:, None] > torch.arange(3, device=y.device)[None]).float()
    l = Fnn.binary_cross_entropy_with_logits(out.float(), tgt, reduction="none").sum(1)
    w = class_w[y]
    return (l * w).sum() / w.sum()


def d4_augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Random element of the dihedral group D4 per sample (rot90 k in 0..3, optional horizontal flip)."""
    b = x.shape[0]
    g = torch.randint(0, 8, (b,), generator=gen).to(x.device)
    out = torch.empty_like(x)
    for e in range(8):
        m = g == e
        if m.any():
            t = torch.rot90(x[m], e % 4, dims=(2, 3))
            out[m] = torch.flip(t, dims=(3,)) if e >= 4 else t
    return out


# ----------------------------------------------------------------------------- data
class CropStore:
    def __init__(self, cfg, stride: int):
        c = dict(cfg)
        c["crops"] = dict(cfg["crops"], stride=stride)
        cdir = common.cache_dir(c)
        self.index = pd.read_csv(cdir / "crop_features.csv")
        t0 = time.time()
        self.crops = torch.from_numpy(np.load(cdir / "crops.npy"))  # uint8 (N,size,size) in RAM
        self.load_s = time.time() - t0
        self.by_powder = {p: g.crop_id.to_numpy() for p, g in self.index.groupby("powder")}
        assert (self.index.crop_id.to_numpy() == np.arange(len(self.index))).all()


def tab_matrix(store: CropStore, train_powders, spec) -> tuple[np.ndarray, FeaturePreprocessor]:
    cols = [f for f in FEATURE_NAMES if f not in spec["drop_features"]]
    pp = FeaturePreprocessor(cols, ["granulometric_r50_px", "branch_density_per1000skel"], 1.0,
                             ["circ_med"] if "circ_med" in cols else [])
    pp.fit(store.index[store.index.powder.isin(train_powders)])
    return pp.transform(store.index), pp


def to_input(store, ids, X_tab, device, channels_last):
    img = store.crops[ids].to(device, non_blocking=True).unsqueeze(1).float().div_(255.0)
    if channels_last:
        img = img.contiguous(memory_format=torch.channels_last)
    tab = torch.from_numpy(X_tab[ids]).to(device, non_blocking=True)
    return img, tab


@torch.no_grad()
def predict(model, store, ids, X_tab, spec, cfg, device, want_emb=False):
    model.eval()
    probs, embs, logits = [], [], []
    bs = cfg["deep"]["eval_batch_size"]
    for i in range(0, len(ids), bs):
        b = ids[i:i + bs]
        img, tab = to_input(store, b, X_tab, device, cfg["deep"]["channels_last"])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["deep"]["amp"]):
            z = model.embed(img, tab)
            out = model.head_forward(z)
        probs.append(logits_to_class_probs(out, spec["ordinal"]).cpu())
        logits.append(out.float().cpu())
        if want_emb:
            embs.append(z.float().cpu())
    P = torch.cat(probs).numpy()
    E = torch.cat(embs).numpy() if want_emb else None
    return P, E, torch.cat(logits).numpy()


def param_groups(model, spec, cfg):
    lr_h, lr_b, wd = cfg["deep"]["lr_head"], cfg["deep"]["lr_backbone"], cfg["deep"]["weight_decay"]
    lr_bb = lr_b if spec["pretrained"] and spec["backbone"] == "resnet18" else lr_h
    groups = {"bb_decay": [], "bb_no": [], "h_decay": [], "h_no": []}
    for n, p in model.named_parameters():
        is_bb = n.startswith("backbone.")
        no_decay = p.ndim <= 1 or n.endswith(".bias") or n == "coral_bias"
        groups[("bb_" if is_bb else "h_") + ("no" if no_decay else "decay")].append(p)
    return [
        {"params": groups["bb_decay"], "lr": lr_bb, "weight_decay": wd},
        {"params": groups["bb_no"], "lr": lr_bb, "weight_decay": 0.0},
        {"params": groups["h_decay"], "lr": lr_h, "weight_decay": wd},
        {"params": groups["h_no"], "lr": lr_h, "weight_decay": 0.0},
    ]


def train_fold(spec, fold, store, labels, cfg, device, log, fdir: Path, epochs=None, want_emb=False):
    seed = cfg["seed"] + 1000 * fold["seed"] + fold["fold"]
    common.set_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    y_of = dict(zip(labels.powder, labels.target_4class))
    if spec["shuffle_labels"]:  # sanity check: permute powder labels among TRAINING powders only
        tr_all = fold["train"] + fold["val"]
        perm = rng.permutation([y_of[p] for p in tr_all])
        y_of = {**y_of, **dict(zip(tr_all, perm))}
    X_tab, pp = tab_matrix(store, fold["train"], spec)
    n_tab = X_tab.shape[1]
    y_crop = store.index.powder.map(y_of).to_numpy()
    y_t = torch.from_numpy(y_crop).long()

    model = FlowNet(spec, n_tab).to(device)
    if cfg["deep"]["channels_last"]:
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(param_groups(model, spec, cfg))
    E = epochs or cfg["deep"]["epochs"]
    cpp, bs = cfg["deep"]["crops_per_powder_epoch"], cfg["deep"]["batch_size"]
    micro_bs = int(cfg["deep"].get("micro_batch_size") or bs)
    n_per_epoch = cpp * len(fold["train"])
    steps_per_epoch = int(np.ceil(n_per_epoch / bs))
    total, warm = E * steps_per_epoch, cfg["deep"]["warmup_epochs"] * steps_per_epoch
    base_lrs = [g["lr"] for g in opt.param_groups]
    # class-balanced weights from per-epoch sample counts (each powder contributes cpp crops)
    cls_cnt = np.bincount([y_of[p] for p in fold["train"]], minlength=4).astype(float) * cpp
    class_w = torch.tensor(np.where(cls_cnt > 0, cls_cnt.sum() / (4 * np.maximum(cls_cnt, 1)), 0.0),
                           dtype=torch.float32, device=device)
    val_ids = np.concatenate([store.by_powder[p] for p in fold["val"]])
    test_ids = np.concatenate([store.by_powder[p] for p in fold["test"]])

    hist, best, best_state, bad, step = [], (-1, -np.inf), None, 0, 0
    for ep in range(E):
        t0 = time.time()
        model.train()
        ids = np.concatenate([rng.choice(store.by_powder[p], size=cpp, replace=len(store.by_powder[p]) < cpp)
                              for p in fold["train"]])
        ids = ids[rng.permutation(len(ids))]
        tl, tc, tn = 0.0, 0, 0
        for i in range(0, len(ids), bs):
            b = ids[i:i + bs]
            img, tab = to_input(store, b, X_tab, device, cfg["deep"]["channels_last"])
            if spec["aug"] and spec["use_img"]:
                img = d4_augment(img, gen)
            y = y_t[b].to(device)
            lr_f = (step + 1) / warm if step < warm else 0.5 * (1 + np.cos(np.pi * (step - warm) / max(1, total - warm)))
            for g, bl in zip(opt.param_groups, base_lrs):
                g["lr"] = bl * lr_f
            # gradient accumulation: the optimiser step always sees the full batch of `bs` crops; the forward /
            # backward pass is split into micro-batches of <= micro_bs crops when the GPU cannot hold `bs` at once
            # (large crops). BatchNorm statistics are then computed per micro-batch.
            opt.zero_grad(set_to_none=True)
            loss_sum, n_correct = 0.0, 0
            for j in range(0, len(b), micro_bs):
                sl = slice(j, j + micro_bs)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["deep"]["amp"]):
                    out = model(img[sl], tab[sl])
                loss = loss_fn(out, y[sl], class_w, spec, cfg["deep"]["label_smoothing"])
                (loss * (out.shape[0] / len(b))).backward()
                loss_sum += loss.item() * out.shape[0]
                n_correct += (logits_to_class_probs(out.detach(), spec["ordinal"]).argmax(1) == y[sl]).sum().item()
            opt.step()
            step += 1
            tl += loss_sum
            tc += n_correct
            tn += len(b)
        t_train = time.time() - t0
        Pv, _, _ = predict(model, store, val_ids, X_tab, spec, cfg, device)
        yv = y_crop[val_ids]
        v_loss = float(-np.log(np.clip(Pv[np.arange(len(yv)), yv], 1e-7, 1)).mean())
        v_f1 = f1_score(yv, Pv.argmax(1), average="macro", labels=[0, 1, 2, 3], zero_division=0)
        dv = pd.DataFrame({"powder": store.index.powder.to_numpy()[val_ids], "y_true": yv})
        dv[M.PCOLS] = Pv
        pw = M.aggregate_powder(dv)
        v_pf1 = M.macro_f1_fn(pw.y_true.to_numpy(), pw[M.PCOLS].to_numpy())
        hist.append({"epoch": ep + 1, "train_loss": tl / tn, "train_acc": tc / tn, "val_loss": v_loss,
                     "val_crop_macro_f1": v_f1, "val_powder_macro_f1": v_pf1, "lr_head": opt.param_groups[2]["lr"],
                     "sec_train": t_train, "sec_total": time.time() - t0})
        score = (v_f1, -v_loss)
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_ep = ep + 1
        else:
            bad += 1
        log.info("  ep %2d  loss %.3f acc %.3f | val loss %.3f cropF1 %.3f powderF1 %.3f | %.1fs",
                 ep + 1, tl / tn, tc / tn, v_loss, v_f1, v_pf1, time.time() - t0)
        if bad >= cfg["deep"]["patience"]:
            break
    model.load_state_dict(best_state)
    Pt, Et, Lt = predict(model, store, test_ids, X_tab, spec, cfg, device, want_emb=want_emb)
    idx = store.index.iloc[test_ids]
    preds = pd.DataFrame({"scheme": fold["scheme"], "model": spec["name"], "seed": fold["seed"], "fold": fold["fold"],
                          "powder": idx.powder.to_numpy(), "crop_id": idx.crop_id.to_numpy(),
                          "y_true": idx.target_4class.to_numpy()})
    preds[M.PCOLS] = Pt
    for k in range(Lt.shape[1]):
        preds[f"logit{k}"] = Lt[:, k]
    fdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(hist).to_csv(fdir / "history.csv", index=False)
    if want_emb:
        np.savez_compressed(fdir / "test_embeddings.npz", crop_id=idx.crop_id.to_numpy(), emb=Et.astype(np.float16))
    if cfg["deep"]["save_checkpoints"]:
        torch.save({"state_dict": {k: v.half() if v.is_floating_point() else v for k, v in best_state.items()},
                    "spec": spec, "n_tab": n_tab, "fold": fold, "best_epoch": best_ep}, fdir / "ckpt.pt")
        joblib.dump(pp, fdir / "preprocessor.joblib")
    with open(fdir / "meta.json", "w") as f:
        json.dump({"spec": spec, "fold": fold, "best_epoch": best_ep, "best_val_crop_f1": best[0],
                   "epochs_run": len(hist), "n_tab": n_tab, "log1p_cols": pp.log_cols_,
                   "sec_per_epoch": float(np.mean([h["sec_total"] for h in hist])), "run_id": common.run_id()},
                  f, indent=2)
    preds.to_csv(fdir / "preds.csv", index=False)  # written last = fold finished marker
    return preds, hist


def load_model(fdir: Path, device):
    ck = torch.load(fdir / "ckpt.pt", map_location="cpu", weights_only=False)
    model = FlowNet(ck["spec"], ck["n_tab"])
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()})
    model = model.to(device).eval()
    return model, ck, joblib.load(fdir / "preprocessor.joblib")


def run(models, scheme, seeds, cfg, max_folds=None, epochs=None, folds_only=None):
    log = common.get_logger(cfg, "train_deep")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    labels = common.load_labels(cfg)
    stores = {}
    for name in models:
        spec = get_spec(name)
        st = spec["stride"] or common.default_stride(cfg)
        if st not in stores:
            stores[st] = CropStore(cfg, st)
            log.info("loaded crop store size %d stride %d: %d crops (%.1f s)", common.crop_size(cfg), st,
                     len(stores[st].index), stores[st].load_s)
        store = stores[st]
        for seed in seeds:
            folds = make_splits(labels, scheme, seed, cfg["splits"]["sgkf_folds"], cfg["splits"]["inner_val_frac"])
            if folds_only is not None:
                folds = [f for f in folds if f["fold"] in folds_only]
            for fold in folds[:max_folds]:
                fdir = common.out_dir(cfg, "runs", scheme, name) / f"seed{seed}_fold{fold['fold']:02d}"
                if (fdir / "preds.csv").exists():
                    continue
                t0 = time.time()
                log.info("%s | %s seed %d fold %d | train %d val %d test %d powders", name, scheme, seed,
                         fold["fold"], len(fold["train"]), len(fold["val"]), len(fold["test"]))
                want_emb = cfg["deep"]["embed_seed0"] and seed == 0 and spec["use_img"]
                preds, hist = train_fold(spec, fold, store, labels, cfg, device, log, fdir, epochs, want_emb)
                pw = M.aggregate_powder(preds)
                acc = (pw[M.PCOLS].to_numpy().argmax(1) == pw.y_true.to_numpy()).mean()
                log.info("%s | %s seed %d fold %d done: %d epochs, powder acc %.3f, %.0f s", name, scheme, seed,
                         fold["fold"], len(hist), acc, time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--scheme", default="sgkf", choices=["sgkf", "lopo"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--folds", nargs="+", type=int, default=None)
    ap.add_argument("--max-folds", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--crops-per-powder", type=int, default=None)
    a = ap.parse_args()
    cfg = common.load_config(a.config)
    if a.crops_per_powder:
        cfg["deep"]["crops_per_powder_epoch"] = a.crops_per_powder
    seeds = a.seeds if a.seeds is not None else (cfg["splits"]["sgkf_seeds"] if a.scheme == "sgkf" else [0])
    common.write_versions(cfg)
    run(a.models, a.scheme, seeds, cfg, a.max_folds, a.epochs, a.folds)


if __name__ == "__main__":
    main()
