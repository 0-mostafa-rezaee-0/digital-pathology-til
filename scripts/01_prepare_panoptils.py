"""Turn the PanopTILs parquet files into arrays at a true 0.5 um/px, and split patients by hospital.

The files state 0.25 um per pixel. scripts/02 measures 0.300, so a 1024 px tile becomes 614 px here.

    python scripts/01_prepare_panoptils.py --raw data/panoptils --cache data/cache
"""

import argparse
import io
import json
import pickle
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image
from scipy import ndimage as ndi

from tilscore.config import MPP, PANOPTILS_TRUE_MPP

SIDE = round(1024 * PANOPTILS_TRUE_MPP / MPP)  # 614
F = SIDE / 1024
NEAREST = np.minimum(((np.arange(SIDE) + 0.5) / F).astype(int), 1023)
SEED = 20261230


def png(b):
    return np.array(Image.open(io.BytesIO(b)))


def one(r):
    im = Image.open(io.BytesIO(r["image"])).convert("RGB").resize((SIDE, SIDE), Image.BILINEAR, reducing_gap=3)
    sem = png(r["sem"])[np.ix_(NEAREST, NEAREST)].astype("uint8")
    inst, typ, rows = png(r["inst"]).astype(int), png(r["type"]), []
    for k, sl in enumerate(ndi.find_objects(inst), 1):
        if sl is None:
            continue
        m = inst[sl] == k
        y, x = np.nonzero(m)
        kind = np.bincount(typ[sl][m], minlength=7).argmax()
        rows.append(((x.mean() + sl[1].start + 0.5) * F, (y.mean() + sl[0].start + 0.5) * F, kind, m.sum() * PANOPTILS_TRUE_MPP**2))
    g = [int(v) for v in re.search(r"DX\d_xmin(\d+)_ymin(\d+)_MPP-0.2500_xmin-(\d+)_ymin-(\d+)", r["id"]).groups()]
    meta = dict(id=r["id"], patient=r["patient"], hospital=r["hospital"], roi=g[:2], pos=g[2:])
    return meta, np.asarray(im), sem, np.array(rows, "float32").reshape(-1, 4)


def split(meta):
    """Whole hospitals go to the test set until it holds at least 30 patients. The rest is split by patient."""
    rng, by = np.random.default_rng(SEED), {}
    for m in meta:
        by.setdefault(m["hospital"], set()).add(m["patient"])
    test, hospitals = set(), []
    for h in rng.permutation(sorted(by)):
        if len(test) >= 30:
            break
        hospitals.append(str(h))
        test |= by[h]
    rest = [str(p) for p in rng.permutation(sorted({m["patient"] for m in meta} - test))]
    return dict(seed=SEED, test_hospitals=hospitals, test=sorted(test), calib=sorted(rest[:20]), tune=sorted(rest[20:32]), train=sorted(rest[32:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/panoptils"))
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    meta, img, sem, nuc = [], [], [], []
    for part in ("test", "val", "train"):  # their split names; we make our own split below
        df = pl.read_parquet(a.raw / f"{part}.parquet", columns=["id", "image", "inst", "type", "sem", "patient", "hospital"])
        with ProcessPoolExecutor() as ex:
            for m, i, s, n in ex.map(one, df.iter_rows(named=True), chunksize=8):
                meta.append(m), img.append(i), sem.append(s), nuc.append(n)
    s = split(meta)
    for m in meta:
        m["split"] = next(k for k in ("test", "calib", "tune", "train") if m["patient"] in s[k])
    np.save(a.cache / "img.npy", np.stack(img))
    np.save(a.cache / "sem.npy", np.stack(sem))
    pickle.dump((meta, nuc, {}), open(a.cache / "meta.pkl", "wb"))
    Path("models/split.json").write_text(json.dumps(s, indent=1))
    print({k: (len(s[k]), sum(m["split"] == k for m in meta)) for k in ("train", "tune", "calib", "test")}, s["test_hospitals"])


if __name__ == "__main__":
    main()
