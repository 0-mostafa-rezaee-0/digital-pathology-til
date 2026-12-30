"""What if the network could learn from a few local slides first? A separate experiment, not the shipped network.

The 44 European slides are split in two halves, each with half of each laboratory. The network is trained a little further on one
half (mixed with its old training tiles) and tested on the other half, then the other way round. So every slide is scored by a
network that never saw it. Settings were fixed before the first run and the score rule and threshold stay as they were.

    python scripts/09_adapt.py --ckpt runs/seed0/ema.pt
"""

import argparse
import importlib.util
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from tilscore.infer import Predictor, peaks
from tilscore.model import TilNet
from tilscore.reference import TIGER_LUT, tiger_slide

spec = importlib.util.spec_from_file_location("train", Path(__file__).with_name("03_train.py"))
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)


class TigerCrops(Dataset):
    """Random pieces of the European regions. Their labels name TILs only, so the other-cell map is not trained here."""

    def __init__(self, items, per_epoch):
        self.items, self.n = items, per_epoch

    def __len__(self):
        return self.n

    def __getitem__(self, k):
        im, sem, cells = self.items[torch.randint(0, len(self.items), (1,)).item()]
        ok = (sem != 255).astype("float32")
        return (*T.make_sample(im, sem, ok, 0 * ok, cells, 512, True, 340), -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--tiger", type=Path, default=Path("data/tiger/roi-level-annotations/tissue-cells"))
    ap.add_argument("--ckpt", type=Path, default=Path("runs/seed0/ema.pt"))
    ap.add_argument("--pred", type=Path, default=Path("runs/predictions.pkl"))
    ap.add_argument("--out", type=Path, default=Path("runs/predictions_adapted.pkl"))
    a = ap.parse_args()
    coco = json.loads((a.tiger / "tiger-coco.json").read_text())
    boxes, items = {}, {}
    for b in coco["annotations"]:
        boxes.setdefault(b["image_id"], []).append(b["bbox"])
    for im in coco["images"]:
        if "TCGA" in im["file_name"]:
            continue
        f = a.tiger / im["file_name"]
        b = np.array(boxes.get(im["id"], []), float).reshape(-1, 4)
        cells = np.c_[b[:, :2] + b[:, 2:] / 2, np.ones(len(b))].astype("float32")
        mask = TIGER_LUT[np.asarray(Image.open(str(f).replace("/images/", "/masks/")))]
        items.setdefault(tiger_slide(im["file_name"]), []).append((np.asarray(Image.open(f).convert("RGB")), mask, cells))
    rng, half = np.random.default_rng(20261230), {}
    for lab in (True, False):
        s = rng.permutation(sorted(k for k in items if k.startswith("TC_") == lab))
        half.update({k: i % 2 for i, k in enumerate(s)})
    old = pickle.load(open(a.pred, "rb"))
    st = json.loads(Path("models/settings.json").read_text())
    out = [t for t in old if t["set"] == "tiger"]
    check = [t for t in old if t["set"] == "test"]
    img = np.load(a.cache / "img.npy", mmap_mode="r")
    tcga, extra = T.Tiles(a.cache, "train", True), []
    for fold in (0, 1):
        torch.manual_seed(fold)
        train = [x for k, v in items.items() if half[k] != fold for x in v]
        sub = torch.utils.data.Subset(tcga, torch.randperm(len(tcga))[:320].tolist())
        dl = DataLoader(ConcatDataset([TigerCrops(train, 320), sub]), 8, shuffle=True, num_workers=2, drop_last=True)
        net = TilNet(pretrained=False)
        net.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True))
        net = net.to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW([{"params": net.encoder.parameters(), "lr": 1e-4}, {"params": [p for n, p in net.named_parameters() if not n.startswith("encoder")], "lr": 4e-4}], weight_decay=0.02)
        steps = 6 * len(dl)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, [1e-4, 4e-4], total_steps=steps, pct_start=0.1)
        for ep in range(6):
            net.train()
            t0, parts = time.time(), []
            for x, sem, heat, W, _ in dl:
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    o = net(x.to(memory_format=torch.channels_last))
                loss, p = T.loss_fn(o, sem, heat, W)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step(), sched.step()
                parts.append(p)
            print(f"fold {fold} epoch {ep}", np.mean(parts, 0).round(3), round(time.time() - t0), "s", flush=True)
        net.eval()

        @torch.no_grad()
        def forward(x):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                return net(torch.from_numpy(x).to(memory_format=torch.channels_last)).float().numpy()

        run = Predictor(forward)

        def answer(rgb):
            tissue, heat = run(rgb)
            return tissue.argmax(0).astype("uint8"), peaks(heat[0], st["til_threshold"]), peaks(heat[1], st["other_threshold"])

        for t in out:
            if half[t["unit"]] == fold:
                h, w = t["ref"][0].shape
                t["net"] = answer(np.asarray(Image.open(a.tiger / "images" / t["id"]).convert("RGB"))[: 2 * h, : 2 * w])
                t["fold"] = fold
        if fold == 0:  # has it forgotten the American slides? one fold is enough to see
            for t in check:
                extra.append({**t, "net": answer(np.asarray(img[t["tile"]]))})
    pickle.dump(dict(tiger=out, test=extra), open(a.out, "wb"))


if __name__ == "__main__":
    main()
