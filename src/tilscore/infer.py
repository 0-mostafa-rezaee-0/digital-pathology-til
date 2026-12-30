"""Run the exported network with onnxruntime and turn heatmaps into cell centers."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .config import IMAGENET_MEAN, IMAGENET_STD, MPP, NMS_UM, OUT_MPP, STRIDE


def peaks(heat, threshold, nms_um=NMS_UM):
    """Local maxima of a heatmap. Returns rows (x, y, probability) in output pixels, pixel centers at +0.5."""
    r = max(int(round(nms_um / OUT_MPP)), 1)
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    top = ndi.maximum_filter(heat, footprint=xx**2 + yy**2 <= r * r, mode="constant")
    y, x = np.nonzero((heat == top) & (heat >= threshold))
    return np.c_[x + 0.5, y + 0.5, heat[y, x]].astype("float32")


def resample(rgb, mpp):
    """Bring an RGB uint8 image from `mpp` to the working resolution."""
    if abs(mpp / MPP - 1) < 0.01:
        return rgb
    from PIL import Image

    h, w = rgb.shape[:2]
    size = (max(1, round(w * mpp / MPP)), max(1, round(h * mpp / MPP)))
    return np.asarray(Image.fromarray(rgb).resize(size, Image.BILINEAR, reducing_gap=3))


def normalise(rgb):
    x = rgb.astype("float32") / 255
    return ((x - np.array(IMAGENET_MEAN, "float32")) / np.array(IMAGENET_STD, "float32")).transpose(2, 0, 1)


class Predictor:
    """Tiled inference. `run` maps a (1, 3, H, W) float32 array to a (1, 5, H/2, W/2) array of logits."""

    def __init__(self, run, tile=512, overlap=96):
        self.run, self.tile, self.overlap = run, tile, overlap

    @classmethod
    def from_onnx(cls, path, **kw):
        import onnxruntime as ort

        s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        name = s.get_inputs()[0].name
        return cls(lambda x: s.run(None, {name: x})[0], **kw)

    def __call__(self, rgb):
        """RGB uint8 at 0.5 um/px -> (tissue probabilities 3 x h x w, heatmaps 2 x h x w) at 1 um/px."""
        H, W = rgb.shape[:2]
        t, step = self.tile, self.tile - self.overlap
        ph, pw = max(t - H, 0) + (H % 2), max(t - W, 0) + (W % 2)
        x = normalise(np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="reflect" if min(H, W) > max(ph, pw) else "edge"))
        h, w = x.shape[1:]
        ys = sorted({min(y, h - t) for y in range(0, h - t + step, step)}) if h > t else [0]
        xs = sorted({min(v, w - t) for v in range(0, w - t + step, step)}) if w > t else [0]
        acc, wt = np.zeros((5, h // 2, w // 2), "float32"), np.zeros((h // 2, w // 2), "float32")
        ramp = np.minimum(np.arange(t // 2) + 1, np.arange(t // 2)[::-1] + 1).clip(max=self.overlap // 4) / (self.overlap // 4)
        win = np.outer(ramp, ramp).astype("float32")
        for y in ys:
            for v in xs:
                y0, v0 = y - y % 2, v - v % 2
                o = self.run(x[None, :, y0 : y0 + t, v0 : v0 + t])[0].astype("float32")
                p = o.copy()
                e = np.exp(o[:3] - o[:3].max(0))
                p[:3] = e / e.sum(0)
                p[3:] = 1 / (1 + np.exp(-o[3:]))
                sl = np.s_[y0 // 2 : (y0 + t) // 2, v0 // 2 : (v0 + t) // 2]
                acc[(slice(None), *sl)] += p * win
                wt[sl] += win
        acc /= wt
        hh, ww = -(-H // STRIDE), -(-W // STRIDE)
        return acc[:3, :hh, :ww], acc[3:, :hh, :ww]
