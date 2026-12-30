"""Reference answers built from the public labels, in the same form as the network's output."""

from __future__ import annotations

import re

import numpy as np

from .config import EPITHELIUM, IGNORE, OTHER, STROMA

HUMAN_TIL = {"lymphocyte", "plasma_cell"}
# PanopTILs refined tissue codes: 0 unlabeled, 1 tumor, 2 stroma, 3 epithelium, 4 debris, 5 blood, 6 other
PANOPTILS_LUT = np.array([IGNORE, EPITHELIUM, STROMA, EPITHELIUM, OTHER, OTHER, OTHER], "uint8")
# TIGER codes: 0 unlabeled, 1 invasive tumor, 2 tumor stroma, 3 in-situ tumor, 4 healthy glands, 5 necrosis,
# 6 inflamed stroma, 7 rest
TIGER_LUT = np.array([IGNORE, EPITHELIUM, STROMA, EPITHELIUM, EPITHELIUM, OTHER, STROMA, OTHER], "uint8")


def panoptils_tile(sem, nuclei, human=()):
    """(tissue at 1 um/px, TIL centers, other centers) in output pixels. Human-labeled fields win over machine labels."""
    tissue = PANOPTILS_LUT[np.asarray(sem)][1::2, 1::2]
    til, oth = [], []
    for x, y, t, _ in nuclei:
        if any(h["rect"][0] <= x <= h["rect"][2] and h["rect"][1] <= y <= h["rect"][3] for h in human):
            continue
        if int(t) == 3:
            til.append((x / 2, y / 2))
        elif int(t) != 6:
            oth.append((x / 2, y / 2))
    for h in human:
        for name, x, y in h["nuc"]:
            if name != "unlabeled":
                (til if name in HUMAN_TIL else oth).append((x / 2, y / 2))
    a = lambda v: np.array(v, float).reshape(-1, 2)
    return tissue, a(til), a(oth)


def tiger_slide(filename):
    """Slide name without the region coordinates."""
    return re.split(r"_\[", filename.split("/")[-1])[0]


def tiger_roi(mask, boxes):
    """Boxes are COCO x, y, width, height at 0.5 um/px."""
    b = np.array(boxes, float).reshape(-1, 4)
    return TIGER_LUT[np.asarray(mask)][: mask.shape[0] // 2 * 2 : 2, ::2], (b[:, :2] + b[:, 2:] / 2) / 2
