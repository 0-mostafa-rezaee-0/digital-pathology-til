"""Score one H&E image: tilscore image.png --mpp 0.5"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .infer import Predictor, peaks, resample
from .score import stromal_score
from .uncertainty import Conformal, sampling_range

MODELS = Path(__file__).resolve().parents[2] / "models"


def score_image(rgb, mpp, models=MODELS, margin_um=None):
    settings = json.loads((models / "settings.json").read_text())
    rgb = resample(rgb, mpp)
    tissue, heat = Predictor.from_onnx(models / "tilnet.onnx")(rgb)
    tissue = tissue.argmax(0)
    tils, others = peaks(heat[0], settings["til_threshold"]), peaks(heat[1], settings["other_threshold"])
    s = stromal_score(tissue, tils, others, margin_um=margin_um)
    out = s.as_dict()
    out["range_if_other_stroma_had_been_sampled_90"] = sampling_range(tissue, tils)
    if np.isfinite(s.coverage):
        lo, hi = Conformal.load(models / "conformal.json").interval(s.coverage)
        out["range_against_reference_labels_90"] = [float(lo), float(hi)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image", type=Path)
    ap.add_argument("--mpp", type=float, required=True, help="micrometers per pixel of the image; there is no safe default")
    ap.add_argument("--margin-um", type=float, help="count only stroma within this distance of tumor")
    a = ap.parse_args()
    r = score_image(np.asarray(Image.open(a.image).convert("RGB")), a.mpp, margin_um=a.margin_um)
    print(json.dumps(r, indent=1))
    print("Research demo. Not for diagnosis or treatment decisions.")


if __name__ == "__main__":
    main()
