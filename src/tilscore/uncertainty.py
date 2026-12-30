"""Two separate ranges, because they answer two separate questions.

sampling_range: how much would the score move if we had looked at other, similar patches of stroma?
Conformal:      how far is the computer's score usually from the score computed from the reference labels?
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .score import grid_scores


def sampling_range(tissue, tils, box_um=100, level=0.90, reps=1000, seed=0):
    """Block bootstrap: resample boxes of stroma, not single cells, because TILs come in clusters."""
    _, a, c = grid_scores(tissue, tils, box_um)
    a, c = a[a > 0], c[a > 0]
    if len(a) < 5:
        return None  # too little stroma to say anything about spread
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(a), (reps, len(a)))
    v = 100 * c[i].sum(1) / a[i].sum(1)
    return float(np.quantile(v, (1 - level) / 2)), float(np.quantile(v, (1 + level) / 2))


def to_scale(x):
    """Square root of the percentage. Errors on this scale are about equally large for low and high scores."""
    return np.sqrt(np.clip(np.asarray(x, float), 0, 100))


@dataclass
class Conformal:
    """Split conformal interval on the square-root scale, calibrated on patients the model never saw."""

    half_width: float
    level: float
    n: int

    @classmethod
    def fit(cls, predicted, reference, level=0.90):
        r = np.sort(np.abs(to_scale(predicted) - to_scale(reference)))
        n = len(r)
        k = int(np.ceil((n + 1) * level))
        if k > n:
            raise ValueError(f"{n} calibration cases are too few for a {level:.0%} interval")
        return cls(float(r[k - 1]), level, n)

    def interval(self, predicted):
        z = to_scale(predicted)
        return np.clip(z - self.half_width, 0, 10) ** 2, np.clip(z + self.half_width, 0, 10) ** 2

    def save(self, path):
        path.write_text(json.dumps(self.__dict__, indent=1))

    @classmethod
    def load(cls, path):
        return cls(**json.loads(path.read_text()))
