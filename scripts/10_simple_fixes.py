"""Two cheap repairs, tried AFTER the external result was known. Neither is in the shipped program.

1. Bright pixels are glass or fat, never stroma (the rule the simple baseline already used, same number).
2. Only stroma close to tumor counts.

    python scripts/10_simple_fixes.py --cache data/cache
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import spearmanr
from skimage.filters import gaussian

from tilscore.config import IGNORE, OTHER
from tilscore.metrics import icc21
from tilscore.score import stromal_score

ap = argparse.ArgumentParser()
ap.add_argument("--cache", type=Path, default=Path("data/cache"))
ap.add_argument("--tiger", type=Path, default=Path("data/tiger/roi-level-annotations/tissue-cells"))
ap.add_argument("--pred", type=Path, default=Path("runs/predictions.pkl"))
a = ap.parse_args()
img, units = np.load(a.cache / "img.npy", mmap_mode="r"), {}
for t in pickle.load(open(a.pred, "rb")):
    if t["set"] == "calib":
        continue
    h, w = t["net"][0].shape
    im = np.asarray(img[t["tile"]] if t["set"] == "test" else Image.open(a.tiger / "images" / t["id"]).convert("RGB"))[: 2 * h, : 2 * w]
    t["bright"] = gaussian(im.astype(float).mean(2), 4.0)[::2, ::2] > 225
    units.setdefault((t["set"], t["unit"]), []).append(t)


def total(tiles, pick, margin=None):
    c = m = 0
    for t in tiles:
        tissue, til = pick(t)
        s = stromal_score(np.where(t["ref"][0] == IGNORE, OTHER, tissue), til, margin_um=margin)
        if s.stroma_mm2:
            c, m = c + s.coverage * s.stroma_mm2, m + s.stroma_mm2
    return c / m if m else 0.0


out = {}
for name in ("test", "tiger"):
    keys = [k for k in units if k[0] == name]
    ref = np.array([total(units[k], lambda t: t["ref"][:2]) for k in keys])
    for label, bright, margin in (("as shipped", 0, None), ("bright pixels out", 1, None), ("and stroma within 30 um of tumor", 1, 30), ("and stroma within 100 um of tumor", 1, 100)):
        p = np.array([total(units[k], lambda t: (np.where(t["bright"], OTHER, t["net"][0]) if bright else t["net"][0], t["net"][1]), margin) for k in keys])
        out.setdefault(name, {})[label] = dict(mae=round(float(np.abs(p - ref).mean()), 2), spearman=round(float(spearmanr(p, ref)[0]), 3), icc=round(float(icc21(p, ref)), 3))
Path("results/simple_fixes.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
