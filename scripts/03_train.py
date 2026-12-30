"""Train TilNet on the CPU. Reads the cache written by scripts 01 and 02.

    python scripts/03_train.py --cache data/cache --epochs 36 --seed 0 --out runs/seed0
"""

import argparse
import json
import math
import pickle
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from tilscore.config import IGNORE, IMAGENET_MEAN, IMAGENET_STD, MATCH_UM, OUT_MPP
from tilscore.metrics import match_points
from tilscore.infer import peaks
from tilscore.model import TilNet

cv2.setNumThreads(1)
TISSUE_LUT = np.array([IGNORE, 0, 1, 0, 2, 2, 2], "uint8")  # PanopTILs tissue code -> our class
HUMAN_TIL = {"lymphocyte", "plasma_cell"}
RGB2HED = np.linalg.inv(np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]]))
HED2RGB = np.linalg.inv(RGB2HED)


def cell_table(nuclei, sem, human):
    """Rows x, y, kind (1 TIL, 0 other nucleus, -1 ignore), weight. Human-labeled fields replace machine labels."""
    rows = []
    for x, y, t, _ in nuclei:
        if any(r[0] <= x <= r[2] and r[1] <= y <= r[3] for r in (h["rect"] for h in human)):
            continue
        rows.append((x, y, {3: 1, 6: -1}.get(int(t), 0)))
    for h in human:
        for name, x, y in h["nuc"]:
            rows.append((x, y, 1 if name in HUMAN_TIL else (-1 if name == "unlabeled" else 0)))
    return np.array(rows, "float32").reshape(-1, 3)


class Tiles(Dataset):
    def __init__(self, cache, split, augment, crop=512):
        self.img = np.load(cache / "img.npy", mmap_mode="r")
        self.sem = np.load(cache / "sem.npy", mmap_mode="r")
        self.meta, self.nuc, self.human = pickle.load(open(cache / "meta.pkl", "rb"))
        self.idx = [i for i, m in enumerate(self.meta) if m["split"] == split]
        self.cells = {i: cell_table(self.nuc[i], self.sem[i], self.human.get(i, [])) for i in self.idx}
        self.augment, self.crop = augment, crop
        n = {}
        for i in self.idx:
            n[self.meta[i]["patient"]] = n.get(self.meta[i]["patient"], 0) + 1
        self.weights = [n[self.meta[i]["patient"]] ** -0.5 for i in self.idx]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        im, sem = np.asarray(self.img[i]), TISSUE_LUT[self.sem[i]]
        weight = np.zeros(sem.shape, "float32")
        weight[sem == 1], weight[sem == 0] = 1.0, 0.25  # TIL labels inside tumor nests are not trustworthy, see docs
        other_w = (sem < 2).astype("float32")
        for h in self.human.get(i, []):
            x0, y0, x1, y1 = (int(round(v)) for v in h["rect"])
            weight[max(y0, 0) : y1, max(x0, 0) : x1] = other_w[max(y0, 0) : y1, max(x0, 0) : x1] = 2.0
        return (*make_sample(im, sem, weight, other_w, self.cells[i], self.crop, self.augment, 50), i)


def make_sample(im, sem, weight, other_w, p, c, augment, shift):
    """Cut a c x c piece (rotated, scaled, flipped and recolored when training) and paint the targets."""
    rng = np.random.default_rng(torch.randint(0, 2**31, (1,)).item())
    H, W0 = sem.shape
    if augment:
        a, s = rng.uniform(0, 360), math.exp(rng.uniform(-0.16, 0.16))
        center = (W0 / 2 + rng.uniform(-shift, shift), H / 2 + rng.uniform(-shift, shift))
        M = cv2.getRotationMatrix2D(center, a, s)
        M[0, 2] += c / 2 - center[0]
        M[1, 2] += c / 2 - center[1]
        if rng.random() < 0.5:
            M = np.array([[-1, 0, c - 1.0], [0, 1, 0]]) @ np.vstack([M, [0, 0, 1]])
    else:
        M = np.array([[1, 0, (c - W0) / 2], [0, 1, (c - H) / 2]], "float64")
    im = cv2.warpAffine(im, M, (c, c), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    near = dict(flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    sem = cv2.warpAffine(sem, M, (c, c), borderValue=IGNORE, **near)[1::2, 1::2]
    weight = cv2.warpAffine(weight, M, (c, c), borderValue=0, **near)[1::2, 1::2]
    other_w = cv2.warpAffine(other_w, M, (c, c), borderValue=0, **near)[1::2, 1::2]
    x = im.astype("float32") / 255
    if augment:
        hed = -np.log(np.clip(x, 1 / 255, 1)) @ RGB2HED
        hed = hed * rng.uniform(0.65, 1.35, 3) + rng.uniform(-0.04, 0.04, 3)
        x = np.clip(np.exp(-hed @ HED2RGB), 0, 1).astype("float32")
        x = np.clip(x * rng.uniform(0.88, 1.08) + rng.uniform(-0.04, 0.04), 0, 1)
        x = np.clip(x * rng.uniform(0.94, 1.06, 3), 0, 1).astype("float32")
        if rng.random() < 0.3:
            x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 1.2))
    x = (x - np.array(IMAGENET_MEAN, "float32")) / np.array(IMAGENET_STD, "float32")
    h = c // 2
    heat, W = np.zeros((2, h, h), "float32"), np.stack([weight, other_w])
    if len(p):
        q = (np.c_[p[:, :2], np.ones(len(p))] @ M.T) / 2
        gx = np.arange(-6, 7)
        for (qx, qy), kind in zip(q, p[:, 2]):
            cx, cy = int(np.floor(qx)), int(np.floor(qy))
            if not (0 <= cx < h and 0 <= cy < h):
                continue
            x0, x1, y0, y1 = max(cx - 6, 0), min(cx + 7, h), max(cy - 6, 0), min(cy + 7, h)
            g = np.exp(-(gx[None] ** 2 + gx[:, None] ** 2) / 8.0)[y0 - cy + 6 : y1 - cy + 6, x0 - cx + 6 : x1 - cx + 6]
            if kind < 0:
                W[:, y0:y1, x0:x1] = 0
            else:
                ch = 0 if kind == 1 else 1
                heat[ch, y0:y1, x0:x1] = np.maximum(heat[ch, y0:y1, x0:x1], g)
    return torch.from_numpy(x.transpose(2, 0, 1).copy()), torch.from_numpy(sem.astype("int64")), torch.from_numpy(heat), torch.from_numpy(W.astype("float32"))


def loss_fn(out, sem, heat, W):
    out = out.float()
    ce = F.cross_entropy(out[:, :3], sem, ignore_index=IGNORE, weight=torch.tensor([1.0, 1.0, 2.0]))
    ok = (sem != IGNORE)[:, None]
    p = out[:, :3].softmax(1) * ok
    t = F.one_hot(sem.clamp(max=2), 3).permute(0, 3, 1, 2) * ok
    dice = 1 - ((2 * (p * t).sum((0, 2, 3)) + 1) / (p.sum((0, 2, 3)) + t.sum((0, 2, 3)) + 1)).mean()
    z = out[:, 3:]
    q = z.sigmoid().clamp(1e-5, 1 - 1e-5)
    pos = heat > 0.98
    focal = torch.where(pos, (1 - q) ** 2 * -q.log(), (1 - heat) ** 4 * q**2 * -(1 - q).log()) * W
    cells = (focal.sum((0, 2, 3)) / (pos * W).sum((0, 2, 3)).clamp(min=10)).sum()
    return ce + dice + 0.5 * cells, (ce.item(), dice.item(), cells.item())


@torch.no_grad()
def evaluate(model, loader, ds):
    """Quick look on the tuning patients: tissue Dice, and TIL F1 against human labels only."""
    model.eval()
    inter, tot = np.zeros(3), np.zeros(3)
    best = {}
    for x, sem, _, _, idx in loader:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = model(x.to(memory_format=torch.channels_last))
        out = out.float()
        pr = out[:, :3].argmax(1)
        ok = sem != IGNORE
        for k in range(3):
            inter[k] += ((pr == k) & (sem == k) & ok).sum().item()
            tot[k] += ((pr == k) & ok).sum().item() + ((sem == k) & ok).sum().item()
        prob = out[:, 3:].sigmoid().numpy()
        for b, i in enumerate(idx.tolist()):
            o = (ds.img.shape[1] - ds.crop) / 2
            pts = peaks(prob[b, 0], 0.1)
            for f in ds.human.get(i, []):
                r = (np.array(f["rect"]) - o) / 2
                t = np.array([[(x - o) / 2, (y - o) / 2] for n, x, y in f["nuc"] if n in HUMAN_TIL]).reshape(-1, 2)
                inside = lambda a: a[(a[:, 0] >= max(r[0], 0)) & (a[:, 0] < min(r[2], 256)) & (a[:, 1] >= max(r[1], 0)) & (a[:, 1] < min(r[3], 256))]
                t, d = inside(t), inside(pts)
                for th in (0.2, 0.3, 0.4, 0.5):
                    dd = d[d[:, 2] >= th]
                    tp = len(match_points(dd[:, :2], t, MATCH_UM / OUT_MPP)[0])
                    v = best.setdefault(th, [0, 0, 0])
                    v[0] += tp
                    v[1] += len(dd)
                    v[2] += len(t)
    f1 = {th: round(2 * v[0] / max(v[1] + v[2], 1), 3) for th, v in best.items()}
    return (2 * inter / np.maximum(tot, 1)).round(3).tolist(), f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--out", type=Path, default=Path("runs/seed0"))
    ap.add_argument("--epochs", type=int, default=36)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--init", type=Path, help="continue from these weights (used after an interruption)")
    ap.add_argument("--lr-scale", type=float, default=1.0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    tr, tu = Tiles(a.cache, "train", True), Tiles(a.cache, "tune", False)
    dl = DataLoader(tr, a.batch, sampler=WeightedRandomSampler(tr.weights, len(tr)), num_workers=a.workers, drop_last=True, persistent_workers=True)
    dt = DataLoader(tu, 8, num_workers=1)
    net = TilNet().to(memory_format=torch.channels_last)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True))
    ema = TilNet(pretrained=False)
    ema.load_state_dict(net.state_dict())
    enc = list(net.encoder.parameters())
    dec = [p for n, p in net.named_parameters() if not n.startswith("encoder")]
    opt = torch.optim.AdamW([{"params": enc, "lr": 3e-4 * a.lr_scale}, {"params": dec, "lr": 1.2e-3 * a.lr_scale}], weight_decay=0.02)
    steps = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / 150, 0.5 * (1 + math.cos(math.pi * min(s / steps, 1)))) + 1e-3)
    log, step = [], 0
    for ep in range(a.epochs):
        net.train()
        t0, parts = time.time(), []
        for x, sem, heat, W, _ in dl:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out = net(x.to(memory_format=torch.channels_last))
            loss, p = loss_fn(out, sem, heat, W)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            step += 1
            parts.append(p)
            d = min(0.998, (1 + step) / (10 + step))
            with torch.no_grad():
                for e, n in zip(ema.state_dict().values(), net.state_dict().values()):
                    e.lerp_(n, 1 - d) if e.dtype.is_floating_point else e.copy_(n)
        row = dict(epoch=ep, train=np.mean(parts, 0).round(4).tolist(), seconds=round(time.time() - t0))
        if ep % 3 == 2 or ep == a.epochs - 1:
            row["tune_dice"], row["tune_til_f1_human"] = evaluate(ema, dt, tu)
            torch.save(ema.state_dict(), a.out / "ema.pt")
        log.append(row)
        print(json.dumps(row), flush=True)
        (a.out / "log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
