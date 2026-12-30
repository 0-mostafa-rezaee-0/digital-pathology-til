"""Export the trained network to ONNX, then choose the few remaining settings on the 12 tuning patients.

Writes models/tilnet.onnx, models/settings.json. The test hospitals and TIGER are never opened here.
"""

import argparse
import itertools
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from tilscore import classical
from tilscore.config import MATCH_UM, STROMA
from tilscore.infer import Predictor, peaks
from tilscore.metrics import match_points
from tilscore.model import TilNet
from tilscore.reference import HUMAN_TIL, panoptils_tile
from tilscore.score import stromal_score


def export(ckpt, out):
    import onnx

    net = TilNet(pretrained=False)
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    net.eval()
    x = torch.randn(1, 3, 512, 512)
    torch.onnx.export(net, (x,), str(out), input_names=["rgb"], output_names=["maps"], opset_version=17, dynamo=False)
    m = onnx.load(str(out))
    # Store weights as 16-bit numbers and cast them back at load time: half the download, same arithmetic.
    from onnx import TensorProto, helper, numpy_helper

    casts = []
    for t in list(m.graph.initializer):
        if t.data_type == TensorProto.FLOAT and np.prod(t.dims) > 256:
            a = numpy_helper.to_array(t).astype("float16")
            m.graph.initializer.remove(t)
            m.graph.initializer.append(numpy_helper.from_array(a, t.name + "_f16"))
            casts.append(helper.make_node("Cast", [t.name + "_f16"], [t.name], to=TensorProto.FLOAT))
    for n in reversed(casts):
        m.graph.node.insert(0, n)
    onnx.checker.check_model(m)
    onnx.save(m, str(out))
    ref = net(x).detach().numpy()
    got = Predictor.from_onnx(out).run(x.numpy())
    print(f"exported {out.stat().st_size / 1e6:.1f} MB, largest difference from PyTorch {np.abs(ref - got).max():.4f}")


def human_counts(points, fields):
    """(matched, predicted, true) TILs inside the human-labeled fields of one tile, for points in output pixels."""
    tot = np.zeros(3)
    for f in fields:
        x0, y0, x1, y1 = np.array(f["rect"]) / 2
        ins = lambda a: a[(a[:, 0] >= x0) & (a[:, 0] < x1) & (a[:, 1] >= y0) & (a[:, 1] < y1)]
        t = ins(np.array([(x / 2, y / 2) for n, x, y in f["nuc"] if n in HUMAN_TIL], float).reshape(-1, 2))
        u = ins(np.array([(x / 2, y / 2) for n, x, y in f["nuc"] if n == "unlabeled"], float).reshape(-1, 2))
        d = ins(np.asarray(points, float).reshape(-1, np.shape(points)[-1] if len(points) else 2))[:, :2]
        pi, _ = match_points(d, t, MATCH_UM)
        rest = np.delete(d, pi, 0)
        skip = len(match_points(rest, u, MATCH_UM)[0])  # the annotator could not name this nucleus: do not judge
        tot += len(pi), len(d) - skip, len(t)
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("data/cache"))
    ap.add_argument("--ckpt", type=Path, default=Path("runs/seed0/ema.pt"))
    ap.add_argument("--models", type=Path, default=Path("models"))
    a = ap.parse_args()
    onnx_path = a.models / "tilnet.onnx"
    export(a.ckpt, onnx_path)
    img = np.load(a.cache / "img.npy", mmap_mode="r")
    sem = np.load(a.cache / "sem.npy", mmap_mode="r")
    meta, nuc, human = pickle.load(open(a.cache / "meta.pkl", "rb"))
    idx = [i for i, m in enumerate(meta) if m["split"] == "tune"]
    run = Predictor.from_onnx(onnx_path)
    maps = {i: run(np.asarray(img[i])) for i in idx}
    f1 = {}
    for t in np.arange(0.10, 0.62, 0.04):
        c = sum(human_counts(peaks(maps[i][1][0], t), human.get(i, [])) for i in idx)
        f1[round(float(t), 2)] = 2 * c[0] / (c[1] + c[2])
    til_t = max(f1, key=f1.get)
    print("TIL threshold", til_t, {k: round(v, 3) for k, v in f1.items()})
    other_f = {}
    for t in np.arange(0.14, 0.52, 0.06):
        tp = np.zeros(3)
        for i in idx:
            for f in human.get(i, []):
                x0, y0, x1, y1 = np.array(f["rect"]) / 2
                d = peaks(maps[i][1][1], t)[:, :2]
                d = d[(d[:, 0] >= x0) & (d[:, 0] < x1) & (d[:, 1] >= y0) & (d[:, 1] < y1)]
                q = np.array([(x / 2, y / 2) for n, x, y in f["nuc"] if n not in HUMAN_TIL | {"unlabeled"}], float).reshape(-1, 2)
                tp += len(match_points(d, q, 6.0)[0]), len(d), len(q)
        other_f[round(float(t), 2)] = 2 * tp[0] / (tp[1] + tp[2])
    oth_t = max(other_f, key=other_f.get)
    # Baseline: a small grid. Cells are judged on human-labeled fields, tissue on the hand-drawn map.
    sub = [i for i in idx if i in human]
    with ProcessPoolExecutor() as ex:
        feats = list(ex.map(classical.features, [np.asarray(img[i]) for i in sub], chunksize=2))
    best = (-1, None)
    for v, s, e, q in itertools.product((40.0, 55.0, 70.0), (0.8, 0.88), (0.75, 0.85), (0.3, 0.5, 0.65)):
        k = dict(max_area=v, min_solidity=s, max_eccentricity=e, dark_q=q)
        c = sum(human_counts(f["measures"][classical.is_til(f, k), 4:6], human[i]) for i, f in zip(sub, feats))
        score = 2 * c[0] / (c[1] + c[2])
        if score > best[0]:
            best = (score, k)
    tb, refs = (-1, None), [panoptils_tile(sem[i], nuc[i])[0] for i in sub]
    for s in (8.0, 14.0, 20.0):
        crowd = [classical.crowding(f, classical.is_til(f, best[1]), s) for f in feats]
        for t in (0.06, 0.10, 0.14, 0.18, 0.22, 0.28):
            n = np.zeros(2)
            for c, f, r in zip(crowd, feats, refs):
                m = classical.tissue_map(c, f["grey"], t) == STROMA
                n += 2 * (m & (r == STROMA)).sum(), (m & (r != 255)).sum() + (r == STROMA).sum()
            if n[0] / n[1] > tb[0]:
                tb = (n[0] / n[1], {**best[1], "crowd_sigma": s, "crowd_t": t})
    print("baseline cells F1", round(best[0], 3), "stroma Dice", round(tb[0], 3), tb[1])
    (a.models / "settings.json").write_text(json.dumps(dict(til_threshold=til_t, other_threshold=oth_t, classical=tb[1], chosen_on="12 tuning patients", tune_f1=dict(network_til=f1[til_t], network_other=other_f[oth_t], classical_til=best[0], classical_stroma_dice=tb[0])), indent=1))


if __name__ == "__main__":
    main()
