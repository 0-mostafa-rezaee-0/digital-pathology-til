"""From a tissue map and cell centers to a stromal TIL score.

All maps are on the 1 um/px grid. Cell centers are (x, y) in the same units, with pixel centers at +0.5.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage as ndi

from .config import EPITHELIUM, STROMA, TIL_RADIUS_UM


@dataclass
class Score:
    coverage: float  # % of the scored stroma covered by TIL footprints. The headline number.
    density: float  # TILs per mm2 of scored stroma
    share: float  # % of the cells in the scored stroma that are TILs
    stroma_mm2: float
    n_til: int
    n_other: int

    def as_dict(self):
        return asdict(self)


def _index(points, shape):
    p = np.floor(np.asarray(points, float).reshape(-1, 2)).astype(int)
    return np.clip(p[:, 1], 0, shape[0] - 1), np.clip(p[:, 0], 0, shape[1] - 1)


def stroma_region(tissue, roi=None, margin_um=None):
    """The stroma that counts. `roi`: boolean mask of the chosen region.
    `margin_um`: keep only stroma this close to tumor (None keeps all stroma in the region)."""
    s = tissue == STROMA
    if margin_um is not None:
        epi = tissue == EPITHELIUM
        s = s & (ndi.distance_transform_edt(~epi) <= margin_um) if epi.any() else np.zeros_like(s)
    return s & roi if roi is not None else s


def footprint(points, shape, radius_um=TIL_RADIUS_UM):
    """Pixels whose center lies within `radius_um` of a TIL center. Overlaps count once."""
    if len(points) == 0:
        return np.zeros(shape, bool)
    # exact distances: only pixels in a small window around each center are touched
    out = np.zeros(shape, bool)
    r = int(np.ceil(radius_um)) + 1
    for x, y in np.asarray(points, float)[:, :2]:
        x0, x1 = max(int(x) - r, 0), min(int(x) + r + 1, shape[1])
        y0, y1 = max(int(y) - r, 0), min(int(y) + r + 1, shape[0])
        yy, xx = np.ogrid[y0:y1, x0:x1]
        out[y0:y1, x0:x1] |= (xx + 0.5 - x) ** 2 + (yy + 0.5 - y) ** 2 <= radius_um**2
    return out


def stromal_score(tissue, tils, others=(), roi=None, margin_um=None, radius_um=TIL_RADIUS_UM) -> Score:
    region = stroma_region(tissue, roi, margin_um)
    area = int(region.sum())
    tils, others = np.asarray(tils, float).reshape(-1, np.shape(tils)[1] if len(tils) else 2), np.asarray(others, float)
    n = int(region[_index(tils[:, :2], region.shape)].sum()) if len(tils) else 0
    m = int(region[_index(others[:, :2], region.shape)].sum()) if len(others) else 0
    if area == 0:
        nan = float("nan")
        return Score(nan, nan, nan, 0.0, 0, 0)
    # A cell belongs to the stroma if its center does; its footprint is then clipped to the stroma.
    inside = tils[region[_index(tils[:, :2], region.shape)]] if len(tils) else tils
    cover = (footprint(inside, region.shape, radius_um) & region).sum() / area
    return Score(100 * float(cover), n / (area / 1e6), 100 * n / (n + m) if n + m else float("nan"), area / 1e6, n, m)


def grid_scores(tissue, tils, box_um=100, min_stroma=0.15, radius_um=TIL_RADIUS_UM):
    """Coverage and stroma area in every box of a grid: the input to the sampling range and the region map."""
    region = tissue == STROMA
    if len(tils):
        t = np.asarray(tils, float)
        t = t[region[_index(t[:, :2], region.shape)]]
        cov = footprint(t, region.shape, radius_um) & region
    else:
        cov = np.zeros_like(region)
    b = int(box_um)
    H, W = region.shape
    ny, nx = -(-H // b), -(-W // b)
    pad = lambda a: np.pad(a, ((0, ny * b - H), (0, nx * b - W))).reshape(ny, b, nx, b).sum((1, 3))
    a, c = pad(region.astype(np.int64)), pad(cov.astype(np.int64))
    with np.errstate(invalid="ignore", divide="ignore"):
        pct = np.where(a >= min_stroma * b * b, 100 * c / a, np.nan)
    return pct, a, c


def region_sweep(tissue, tils, side_um, step_um=25, min_stroma=0.10, radius_um=TIL_RADIUS_UM):
    """The score a reader would get from one square window, for every place the window could go."""
    region = tissue == STROMA
    if len(tils):
        t = np.asarray(tils, float)
        t = t[region[_index(t[:, :2], region.shape)]]
        cov = footprint(t, region.shape, radius_um) & region
    else:
        cov = np.zeros_like(region)
    I = lambda a: np.pad(np.cumsum(np.cumsum(a.astype(np.int64), 0), 1), ((1, 0), (1, 0)))
    A, C = I(region), I(cov)
    s = int(min(side_um, *region.shape))
    ys, xs = np.arange(0, region.shape[0] - s + 1, step_um), np.arange(0, region.shape[1] - s + 1, step_um)
    box = lambda Q: Q[ys + s][:, xs + s] - Q[ys][:, xs + s] - Q[ys + s][:, xs] + Q[ys][:, xs]
    a, c = box(A), box(C)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(a >= min_stroma * s * s, 100 * c / a, np.nan)
