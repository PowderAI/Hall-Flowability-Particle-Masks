"""Five morphology features of a binary crop (255/True = particle). Exact definitions in methods_draft.md."""
from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import measure
from skimage.morphology import skeletonize

FEATURE_NAMES = ["coverage", "largest_component_frac", "granulometric_r50_px",
                 "branch_density_per1000skel", "circ_med"]
DEFAULT_RADII = (1, 2, 3, 5, 8, 12, 18, 26, 36, 50, 70, 100)
_EIGHT = np.ones((3, 3), dtype=np.uint8)


@lru_cache(maxsize=None)
def ellipse_kernel(r: int) -> np.ndarray:
    """cv2 elliptical structuring element of size (2r+1)^2, symmetrised (k & k.T & flips) so the
    opening is exactly equivariant under the D4 group (cv2 rasterisation is not perfectly symmetric)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    k = k & k.T & k[::-1, :] & k[:, ::-1]
    return np.ascontiguousarray(k)


def coverage(m: np.ndarray) -> float:
    return float(m.mean())


def largest_component_frac(m: np.ndarray) -> float:
    lab, n = ndi.label(m, structure=_EIGHT)
    if n == 0:
        return float("nan")
    areas = np.bincount(lab.ravel())[1:]
    return float(areas.max() / areas.sum())


def granulometric_r50(m: np.ndarray, radii=DEFAULT_RADII) -> float:
    """Radius at which the area remaining after an elliptical opening first drops to <= 50 %.
    Linear interpolation between consecutive radii (r=0 -> fraction 1). Censored at max(radii)."""
    a0 = float(m.sum())
    if a0 == 0:
        return float("nan")
    u8 = m.astype(np.uint8)
    prev_r, prev_f = 0.0, 1.0
    for r in radii:
        # cv2 default border: the crop edge neither erodes nor dilates (particles cut by the edge are not penalised)
        op = cv2.morphologyEx(u8, cv2.MORPH_OPEN, ellipse_kernel(int(r)))
        f = float(op.sum()) / a0
        if f <= 0.5:
            if prev_f == f:
                return float(r)
            return float(prev_r + (prev_f - 0.5) / (prev_f - f) * (r - prev_r))
        prev_r, prev_f = float(r), f
    return float(radii[-1])


def _branch_density_raw(m: np.ndarray) -> float:
    sk = skeletonize(m.astype(bool))
    n_sk = int(sk.sum())
    if n_sk == 0:
        return float("nan")
    nb = cv2.filter2D(sk.astype(np.uint8), -1, _EIGHT.astype(np.float32),
                      borderType=cv2.BORDER_CONSTANT) - sk.astype(np.uint8)
    n_branch = int(((nb >= 3) & sk).sum())
    return float(n_branch / (n_sk / 1000.0))


def branch_density(m: np.ndarray, d4_average: bool = True) -> float:
    """skimage skeletonize (Zhang-Suen type thinning) is orientation-biased, so the raw value changes by up to
    ~20 % under rot90/flips. d4_average=True returns the mean over the 8 D4 transforms (exactly invariant)."""
    if not d4_average:
        return _branch_density_raw(m)
    return float(np.mean([_branch_density_raw(d4_transform(m, k, f)) for k, f in D4]))


def circ_med(m: np.ndarray, min_area: int = 30, min_particles: int = 5) -> float:
    lab = measure.label(m, connectivity=2)
    if lab.max() == 0:
        return float("nan")
    areas = np.bincount(lab.ravel())
    areas[0] = 0
    largest = int(areas.argmax())
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    vals = []
    for rp in measure.regionprops(lab):
        if rp.label == largest or rp.label in border or rp.area < min_area:
            continue
        p = rp.perimeter
        if p <= 0:
            continue
        vals.append(min(4.0 * math.pi * rp.area / (p * p), 1.0))
    if len(vals) < min_particles:
        return float("nan")
    return float(np.median(vals))


def crop_features(crop: np.ndarray, radii=DEFAULT_RADII, min_area: int = 30, min_particles: int = 5,
                  d4_average: bool = True) -> dict:
    m = crop > 0
    return {
        "coverage": coverage(m),
        "largest_component_frac": largest_component_frac(m),
        "granulometric_r50_px": granulometric_r50(m, radii),
        "branch_density_per1000skel": branch_density(m, d4_average),
        "circ_med": circ_med(m, min_area, min_particles),
    }


D4 = [(k, f) for f in (False, True) for k in range(4)]


def d4_transform(a: np.ndarray, k: int, flip: bool) -> np.ndarray:
    b = np.rot90(a, k)
    return np.ascontiguousarray(b[:, ::-1] if flip else b)
