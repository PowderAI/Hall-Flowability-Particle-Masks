"""Shared utilities: config, paths, seeding, logging, label loading and data verification."""
from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import platform
import random
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
CLASS_IDS = [0, 1, 2, 3]


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "crop400.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # relative paths in the config are resolved against the repository root
    cfg["paths"] = {k: str(ROOT / v) for k, v in cfg["paths"].items()}
    cfg["data"]["ord_rank"] = {int(k): int(v) for k, v in cfg["data"]["ord_rank"].items()}
    cfg["data"]["class_names"] = {int(k): v for k, v in cfg["data"]["class_names"].items()}
    cfg["data"]["class_counts_expected"] = {int(k): int(v) for k, v in cfg["data"]["class_counts_expected"].items()}
    return cfg


def out_dir(cfg: dict, *parts: str) -> Path:
    p = Path(cfg["paths"]["out_root"]).joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def cache_dir(cfg: dict) -> Path:
    """Crop cache; stride != crop size goes to a sub-folder so the default cache is never overwritten."""
    stride = int(cfg["crops"]["stride"])
    return out_dir(cfg, "cache") if stride == int(cfg["crops"]["size"]) else out_dir(cfg, "cache", f"stride{stride}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_logger(cfg: dict, name: str) -> logging.Logger:
    log = logging.getLogger(name)
    if log.handlers:
        return log
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(out_dir(cfg, "logs") / f"{name}.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(fh)
    log.addHandler(sh)
    return log


def n_powders(cfg: dict) -> int:
    return int(cfg["data"]["n_powders_expected"])


def crop_size(cfg: dict) -> int:
    return int(cfg["crops"]["size"])


def default_stride(cfg: dict) -> int:
    return int(cfg["crops"]["stride"])


def run_id() -> str:
    return _dt.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


def library_versions() -> dict:
    mods = ["numpy", "pandas", "scipy", "sklearn", "skimage", "cv2", "PIL", "xgboost", "shap", "umap",
            "matplotlib", "seaborn", "statsmodels", "yaml", "torch", "torchvision"]
    v = {"python": platform.python_version(), "platform": platform.platform()}
    for m in mods:
        try:
            mod = __import__(m)
            v[m] = getattr(mod, "__version__", "?")
        except Exception:  # noqa: BLE001
            v[m] = "not installed"
    try:
        import torch
        v["cuda"] = torch.version.cuda
        v["cudnn"] = torch.backends.cudnn.version()
        v["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    except Exception:  # noqa: BLE001
        pass
    return v


def write_versions(cfg: dict) -> None:
    with open(out_dir(cfg, "logs") / "library_versions.json", "w", encoding="utf-8") as f:
        json.dump(library_versions(), f, indent=2)


class DataAssumptionError(RuntimeError):
    pass


def load_labels(cfg: dict) -> pd.DataFrame:
    """Read labels, drop pandas-index column, add ord_rank, verify the stated assumptions."""
    df = pd.read_csv(cfg["paths"]["labels_csv"])
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    need = ["powder", "flow_raw", "flow_rate_s", "target_4class", "class_name"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise DataAssumptionError(f"labels CSV missing columns {miss}")
    if "excluded" in df.columns:  # optional column
        excl = df["excluded"].astype(str).str.lower().isin(["true", "1"])
        df = df[~excl].copy()
    df = df[~df["powder"].isin(cfg["data"]["excluded_powders"])].copy()
    df["target_4class"] = df["target_4class"].astype(int)
    df["ord_rank"] = df["target_4class"].map(cfg["data"]["ord_rank"]).astype(int)
    if len(df) != cfg["data"]["n_powders_expected"]:
        raise DataAssumptionError(f"expected {cfg['data']['n_powders_expected']} powders, got {len(df)}")
    counts = df["target_4class"].value_counts().to_dict()
    if counts != cfg["data"]["class_counts_expected"]:
        raise DataAssumptionError(f"class counts {counts} != expected {cfg['data']['class_counts_expected']}")
    if df["powder"].duplicated().any():
        raise DataAssumptionError("duplicate powder names in labels")
    nf = df[df["target_4class"] == 0]
    if nf["flow_rate_s"].notna().any():
        raise DataAssumptionError("No-flow powders must have NaN flow_rate_s")
    return df.sort_values(["target_4class", "flow_rate_s", "powder"]).reset_index(drop=True)


def list_masks(cfg: dict, labels: pd.DataFrame) -> pd.DataFrame:
    root = Path(cfg["paths"]["mask_root"])
    rows = []
    for p in labels["powder"]:
        d = root / p
        if not d.is_dir():
            raise DataAssumptionError(f"mask folder missing for powder {p}: {d}")
        files = sorted(d.glob("*_mask.png"))
        if not files:
            raise DataAssumptionError(f"no masks for powder {p}")
        rows += [{"powder": p, "image": f.name[: -len("_mask.png")], "path": str(f)} for f in files]
    extra = sorted({d.name for d in root.iterdir() if d.is_dir()} - set(labels["powder"]))
    return pd.DataFrame(rows), extra
