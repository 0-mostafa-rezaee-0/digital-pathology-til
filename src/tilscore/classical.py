"""The simple baseline: no learning, only stain separation, size, shape and crowding rules.

Every number below was chosen on the tuning patients by scripts/04_export_and_tune.py and then frozen in models/settings.json.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.color import rgb2hed
from skimage.feature import peak_local_max
from skimage.filters import gaussian, threshold_otsu
from skimage.measure import label, regionprops
from skimage.segmentation import watershed

from .config import EPITHELIUM, MPP, OTHER, STROMA

DEFAULTS = dict(max_area=55.0, min_solidity=0.85, max_eccentricity=0.80, dark_q=0.5, crowd_sigma=14.0, crowd_t=0.22)


def nuclei(rgb):
    """Segment nuclei at 0.5 um/px. Returns (label image, hematoxylin channel)."""
    h = gaussian(rgb2hed(rgb)[..., 0], 1.0)
    t = threshold_otsu(h)
    m = ndi.binary_opening(h > t, iterations=1)
    d = gaussian(ndi.distance_transform_edt(m), 1.0)
    p = peak_local_max(d, min_distance=5, labels=label(m), exclude_border=False)
    mk = np.zeros(m.shape, int)
    mk[tuple(p.T)] = np.arange(1, len(p) + 1)
    return watershed(-d, mk, mask=m), h


def features(rgb):
    """The slow part: segment and measure. Independent of the settings, so tuning can reuse it."""
    lab, h = nuclei(rgb)
    pr = [r for r in regionprops(lab, intensity_image=h) if 8 <= r.area * MPP**2 <= 250]
    m = np.array([(r.area * MPP**2, r.solidity, r.eccentricity, r.intensity_mean, r.centroid[1] / 2 + 0.25, r.centroid[0] / 2 + 0.25, r.label) for r in pr]).reshape(-1, 7)
    grey = gaussian(rgb.astype(float).mean(2), 4.0)[::2, ::2]
    return dict(labels=lab.astype("int32"), measures=m, grey=grey.astype("float32"))


def is_til(f, k):
    m = f["measures"]
    if not len(m):
        return np.zeros(0, bool)
    return (m[:, 0] <= k["max_area"]) & (m[:, 1] >= k["min_solidity"]) & (m[:, 2] <= k["max_eccentricity"]) & (m[:, 3] >= np.quantile(m[:, 3], k["dark_q"]))


def crowding(f, til, sigma):
    """Local share of the area taken by nuclei that are not lymphocyte-like. High inside tumor nests."""
    big = np.zeros(f["labels"].max() + 1, bool)
    big[f["measures"][~til, 6].astype(int)] = True
    return gaussian(big[f["labels"]].astype(float), sigma / MPP)[::2, ::2]


def tissue_map(crowd, grey, crowd_t):
    t = np.where(crowd > crowd_t, EPITHELIUM, STROMA).astype("uint8")
    t[grey > 225] = OTHER  # glass and fat are bright
    return t


def analyse(rgb, **settings):
    """Returns (tissue map at 1 um/px, TIL centers, other centers), the same shapes as the network gives."""
    k = {**DEFAULTS, **settings}
    f = features(rgb)
    til = is_til(f, k)
    xy = f["measures"][:, 4:6]
    return tissue_map(crowding(f, til, k["crowd_sigma"]), f["grey"], k["crowd_t"]), xy[til], xy[~til]
