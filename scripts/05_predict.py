"""Run the frozen network and the frozen baseline once over the calibration, test and external images."""

import argparse
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from tilscore import classical
from tilscore.infer import Predictor, peaks
from tilscore.reference import panoptils_tile, tiger_roi, tiger_slide

SET = json.loads(Path("models/settings.json").read_text())


def base(rgb):
    return classical.analyse(rgb, **SET["classical"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--tiger", type=Path, default=Path("data/tiger/roi-level-annotations/tissue-cells"))
    ap.add_argument("--out", type=Path, default=Path("runs/predictions.pkl"))
    a = ap.parse_args()
    run = Predictor.from_onnx("models/tilnet.onnx")
    img = np.load(a.cache / "img.npy", mmap_mode="r")
    sem = np.load(a.cache / "sem.npy", mmap_mode="r")
    meta, nuc, human = pickle.load(open(a.cache / "meta.pkl", "rb"))
    jobs = []
    for i, m in enumerate(meta):
        if m["split"] in ("calib", "test"):
            t, til, oth = panoptils_tile(sem[i], nuc[i], human.get(i, []))
            jobs.append((dict(set=m["split"], unit=m["patient"], tile=i, id=m["id"], hospital=m["hospital"], pos=m["pos"], fields=human.get(i, []), machine=(None, panoptils_tile(sem[i], nuc[i])[1])), np.asarray(img[i]), (t, til, oth)))
    coco = json.loads((a.tiger / "tiger-coco.json").read_text())
    boxes = {}
    for b in coco["annotations"]:
        boxes.setdefault(b["image_id"], []).append(b["bbox"])
    for im in coco["images"]:
        if "TCGA" in im["file_name"]:
            continue
        f = a.tiger / im["file_name"]
        rgb = np.asarray(Image.open(f).convert("RGB"))
        mask = np.asarray(Image.open(str(f).replace("/images/", "/masks/")))
        h, w = (s // 2 * 2 for s in mask.shape)
        s = tiger_slide(im["file_name"])
        t, til = tiger_roi(mask[:h, :w], boxes.get(im["id"], []))
        jobs.append((dict(set="tiger", unit=s, id=f.name, hospital="RUMC" if s.startswith("TC_") else "JB", fields=[]), rgb[:h, :w], (t, til, np.zeros((0, 2)))))
    print(len(jobs), "images")
    out = []
    with ProcessPoolExecutor(3) as ex:
        for (info, rgb, ref), b in zip(jobs, ex.map(base, [j[1] for j in jobs], chunksize=4)):
            tissue, heat = run(rgb)
            info.update(
                ref=ref,
                net=(tissue.argmax(0).astype("uint8"), peaks(heat[0], SET["til_threshold"]), peaks(heat[1], SET["other_threshold"])),
                low=peaks(heat[0], 0.1),
                base=b,
            )
            out.append(info)
            if len(out) % 100 == 0:
                print(len(out), flush=True)
    a.out.parent.mkdir(exist_ok=True)
    pickle.dump(out, open(a.out, "wb"))


if __name__ == "__main__":
    main()
