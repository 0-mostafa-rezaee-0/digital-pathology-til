"""Find each human-labeled NuCLS field inside the PanopTILs tiles, and measure the tiles' real pixel size.

NuCLS fields are stored at 0.2 um/px. If a tile really had the 0.25 um/px it claims, a field would have to be shrunk
by 0.8 to match it. The best match is at 0.667 instead, which means 0.300 um/px. Two more checks follow: a wide search, and TIGER patches. See results/pixel_size.json.

    python scripts/02_register_nucls.py --nucls data/nucls --cache data/cache
"""

import argparse
import collections
import csv
import io
import json
import pickle
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import polars as pl
from PIL import Image

from tilscore.config import MPP, PANOPTILS_TRUE_MPP

NUCLS_MPP, MIN_CORR = 0.2, 0.80
WIDE = None  # set by wide_check
SLIDE_TO_TILE = 0.823  # tile pixels (1024 grid) per slide pixel, only used to know where to look


def one(cache, r):
    left, top, bottom, right = map(int, re.search(r"left-(\d+)_top-(\d+)_bottom-(\d+)_right-(\d+)", r["fov_id"]).groups())
    meta = pickle.load(open(cache / "meta.pkl", "rb"))[0] if not hasattr(one, "meta") else one.meta
    one.meta = meta
    img = np.load(cache / "img.npy", mmap_mode="r")
    side, f = img.shape[1], img.shape[1] / 1024
    field, best = np.asarray(Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")), None
    cv2.setNumThreads(1)
    for k, m in enumerate(meta):
        if m["patient"] != r["tcga_patient"]:
            continue
        x, y = (((v - o) * SLIDE_TO_TILE - p) * f for v, o, p in zip((left, top), m["roi"], m["pos"]))
        w, h = (right - left) * SLIDE_TO_TILE * f, (bottom - top) * SLIDE_TO_TILE * f
        if x < -72 or y < -72 or x + w > side + 72 or y + h > side + 72:
            continue
        for s in np.arange(0.380, 0.421, 0.004) if WIDE is None else WIDE:
            q = cv2.resize(field, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            _, v, _, p = cv2.minMaxLoc(cv2.matchTemplate(img[k], q, cv2.TM_CCOEFF_NORMED))
            if best is None or v > best["corr"]:
                best = dict(corr=v, scale=s, tile=k, xy=p, hw=q.shape[:2])
    if best is None or best["corr"] < MIN_CORR:
        return None
    s, (x0, y0), (h, w) = best["scale"], best["xy"], best["hw"]
    rows = csv.DictReader(io.StringIO(r["annotations_csv"]))
    best["nuc"] = [(c["raw_classification"], x0 + s * (int(c["xmin"]) + int(c["xmax"])) / 2, y0 + s * (int(c["ymin"]) + int(c["ymax"])) / 2) for c in rows]
    best.update(rect=[x0, y0, x0 + w, y0 + h], fov=r["fov_id"], patient=r["tcga_patient"], base=NUCLS_MPP * field.shape[1] / (right - left))
    return best


def wide_check(a, df, rows=40):
    """Could the claimed 0.25 um/px be right after all? Search a wide range of sizes on a random sample."""
    global WIDE
    pick = np.random.default_rng(0).permutation(df.height)
    WIDE, best = np.arange(0.32, 0.561, 0.02), []
    for i in pick:
        o = one(a.cache, df.row(int(i), named=True))
        # Fields of hospital S3 were stored unscaled, at the slide's own pixel size (their "base" comes out as exactly 0.2).
        # They are not at 0.2 um/px, so they cannot serve as a ruler.
        if o and o["base"] > 0.21:
            best.append(NUCLS_MPP / o["scale"] * PANOPTILS_TRUE_MPP / MPP)
        if len(best) == rows:
            break
    WIDE = None
    return dict(fields=len(best), searched_um_per_px=[round(NUCLS_MPP / s * PANOPTILS_TRUE_MPP / MPP, 3) for s in (0.56, 0.32)], best_um_per_px_min=round(float(min(best)), 3), best_um_per_px_max=round(float(max(best)), 3))


def tiger_check(a, patients=25):
    """A third collection stores patches of the same slides at 0.5 um/px. At what size do they fit our 0.5 um/px tiles?"""
    meta, img, seen = pickle.load(open(a.cache / "meta.pkl", "rb"))[0], np.load(a.cache / "img.npy", mmap_mode="r"), {}
    files = sorted(a.tiger.glob("images/TCGA*"))
    for f in np.random.default_rng(3).permutation(files):
        p = f.name[:12]
        x0, y0, x1, y1 = map(int, re.search(r"\[(\d+), (\d+), (\d+), (\d+)\]", f.name).groups())
        if p in seen or min(x1 - x0, y1 - y0) < 90 or len(seen) == patients:
            continue
        side, u = img.shape[1], img.shape[1] / 1024
        for k, m in enumerate(meta):
            if m["patient"] != p:
                continue
            x, y = (((2 * v - o) * SLIDE_TO_TILE - q) * u for v, o, q in zip((x0, y0), m["roi"], m["pos"]))
            if -10 < x < side - (x1 - x0) + 10 and -10 < y < side - (y1 - y0) + 10:
                t = np.asarray(Image.open(f).convert("RGB"))
                seen[p] = max((cv2.minMaxLoc(cv2.matchTemplate(img[k], cv2.resize(t, None, fx=s, fy=s), cv2.TM_CCOEFF_NORMED))[1], s) for s in np.arange(0.8, 1.25, 0.02))
                break
    good = [s for v, s in seen.values() if v >= MIN_CORR]
    return dict(patients_tried=len(seen), matched=len(good), best_scale_median=round(float(np.median(good)), 2), best_scale_min=round(float(min(good)), 2), best_scale_max=round(float(max(good)), 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nucls", type=Path, default=Path("data/nucls"))
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--tiger", type=Path, default=Path("data/tiger/roi-level-annotations/tissue-cells"))
    a = ap.parse_args()
    df = pl.concat([pl.read_parquet(f, columns=["fov_id", "image", "tcga_patient", "annotations_csv"]) for f in sorted(a.nucls.glob("*.parquet"))])
    with ProcessPoolExecutor() as ex:
        found = [o for o in ex.map(partial(one, a.cache), df.iter_rows(named=True), chunksize=16) if o]
    per, base = collections.defaultdict(list), collections.defaultdict(list)
    for o in found:
        # tiles were resampled assuming PANOPTILS_TRUE_MPP; undo that to get the size of an original tile pixel
        per[o["patient"]].append(PANOPTILS_TRUE_MPP / MPP * NUCLS_MPP / o["scale"])
        base[o["patient"]].append(o["base"])
    size = np.array([np.median(v) for v in per.values()])
    out = dict(fields_total=df.height, fields_placed=len(found), patients=len(per), claimed_um_per_px=0.25, measured_um_per_px={k: round(float(np.quantile(size, q)), 4) for k, q in (("p10", 0.1), ("median", 0.5), ("p90", 0.9))}, slide_um_per_px_implied_median=round(float(np.median([np.median(v) for v in base.values()])), 4), density_error_if_ignored=round(float((np.median(size) / 0.25) ** 2), 3))
    out["wide_search"] = wide_check(a, df)
    if a.tiger.exists():
        out["tiger_patches"] = tiger_check(a)
    print(out)
    Path("results").mkdir(exist_ok=True)
    Path("results/pixel_size.json").write_text(json.dumps(out, indent=1))
    human = {}
    for o in found:
        human.setdefault(o["tile"], []).append(dict(rect=o["rect"], nuc=o["nuc"], fov=o["fov"]))
    meta, nuc, _ = pickle.load(open(a.cache / "meta.pkl", "rb"))
    pickle.dump((meta, nuc, human), open(a.cache / "meta.pkl", "wb"))


if __name__ == "__main__":
    main()
