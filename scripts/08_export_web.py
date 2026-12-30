"""Write the web demo's data: six regions from hospitals the network never saw, plus numbers and a JS/Python parity file.

The six were picked by the density of TILs in the LABELS, low to very high, before any prediction existed.
"""

import argparse
import json
import pickle
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from tilscore.config import IGNORE, OTHER
from tilscore.infer import Predictor, peaks
from tilscore.reference import panoptils_tile
from tilscore.score import region_sweep, stromal_score

# patient: (tiles wide, tiles high, first column, first row, plain title)
CASES = {
    "TCGA-A2-A0CM": (4, 3, 0, 0, "Few immune cells"),
    "TCGA-A2-A0T2": (4, 3, 0, 0, "Scattered immune cells"),
    "TCGA-EW-A1P4": (4, 3, 0, 0, "Moderate, uneven"),
    "TCGA-EW-A1OW": (4, 3, 1, 2, "Moderate, clustered"),
    "TCGA-A2-A3XS": (4, 3, 0, 0, "Many immune cells"),
    "TCGA-C8-A12V": (4, 3, 0, 0, "Very many immune cells"),
}
pack = lambda p, prob: [[round(float(v[0]), 1), round(float(v[1]), 1)] + ([round(float(v[2]), 2)] if prob else []) for v in p]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    a = ap.parse_args()
    out = Path("web/public/data")
    st = json.loads(Path("models/settings.json").read_text())
    img, sem = np.load(a.cache / "img.npy", mmap_mode="r"), np.load(a.cache / "sem.npy", mmap_mode="r")
    meta, nuc, human = pickle.load(open(a.cache / "meta.pkl", "rb"))
    run, side, listing, parity = Predictor.from_onnx("models/tilnet.onnx"), img.shape[1], [], []
    at = {(m["patient"], m["pos"][0] // 1024, m["pos"][1] // 1024): i for i, m in enumerate(meta) if m["split"] == "test"}
    for n, (p, (w, h, cx, cy, title)) in enumerate(CASES.items(), 1):
        rgb = np.zeros((h * side, w * side, 3), "uint8")
        ref_t, til, oth, s = np.zeros((h * side // 2, w * side // 2), "uint8"), [], [], side // 2
        for x in range(w):
            for y in range(h):
                i = at[(p, cx + x, cy + y)]
                rgb[y * side : (y + 1) * side, x * side : (x + 1) * side] = img[i]
                t, l, o = panoptils_tile(sem[i], nuc[i], human.get(i, []))
                ref_t[y * s : (y + 1) * s, x * s : (x + 1) * s] = np.where(t == IGNORE, OTHER, t)
                til.append(l + [x * s, y * s]), oth.append(o + [x * s, y * s])
        tissue, heat = run(rgb)
        tissue = tissue.argmax(0).astype("uint8")
        net = dict(tils=peaks(heat[0], 0.1), others=peaks(heat[1], st["other_threshold"]))
        name = f"case{n}"
        Image.fromarray(rgb).save(out / f"{name}.jpg", quality=86)
        Image.fromarray(tissue * 100).save(out / f"{name}_computer.png", optimize=True)
        Image.fromarray(ref_t * 100).save(out / f"{name}_labels.png", optimize=True)
        (out / f"{name}.json").write_text(json.dumps(dict(computer=dict(tils=pack(net["tils"], True), others=pack(net["others"], False)), labels=dict(tils=pack(np.concatenate(til), False), others=pack(np.concatenate(oth), False))), separators=(",", ":")))
        listing.append(dict(id=name, patient=p, title=title, w=tissue.shape[1], h=tissue.shape[0]))
        for source, T, L, O in (("computer", tissue, np.array([c for c in pack(net["tils"], True) if c[2] >= st["til_threshold"]]).reshape(-1, 3), np.array(pack(net["others"], False)).reshape(-1, 2)), ("labels", ref_t, np.array(pack(np.concatenate(til), False)), np.array(pack(np.concatenate(oth), False)))):
            for margin in (None, 30):
                q = stromal_score(T, L, O, margin_um=margin)
                roi = np.zeros(T.shape, bool)
                roi[100:300, 250:450] = True
                r = stromal_score(T, L, O, roi=roi, margin_um=margin)
                parity.append(dict(case=name, source=source, margin=margin, whole=[q.coverage, q.density, q.share, q.stroma_mm2], window=dict(x0=250, y0=100, x1=450, y1=300, stroma_mm2=r.stroma_mm2, density=r.density if r.stroma_mm2 else None)))
            v = region_sweep(T, L, 200)
            parity[-2]["sweep200"] = [float(np.nanquantile(v, k)) for k in (0.05, 0.5, 0.95)] + [int(np.isfinite(v).sum())]
    ev, rd = json.loads(Path("results/evaluation.json").read_text()), json.loads(Path("results/readers.json").read_text())
    conf = json.loads(Path("models/conformal.json").read_text())
    brief = {k: dict(scored=v["scored"], images=v["images"], mm2=v["reference_stroma_mm2"], score=v["score"], tissue=v["tissue"], til=v["til_detection"]) for k, v in ev["sets"].items() if k != "calib"}
    if "after_local_training" not in ev:
        raise SystemExit("Run scripts/09_adapt.py and then 06_evaluate.py first: the page shows that result too.")
    brief["adapted"] = ev["after_local_training"]["tiger"]["score"][0]
    (out / "cases.json").write_text(json.dumps(dict(cases=listing, settings=st, conformal=conf, evaluation=brief, readers=rd), indent=1))
    Path("web/test/parity.json").write_text(json.dumps(parity, indent=1))
    for f in ("tilnet.onnx",):
        shutil.copyfile(Path("models") / f, Path("web/public/model") / f)
    print("web data written", [c["id"] for c in listing])


if __name__ == "__main__":
    main()
