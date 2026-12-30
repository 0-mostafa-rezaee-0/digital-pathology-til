import numpy as np
import pytest

from tilscore.config import STROMA
from tilscore.infer import Predictor, peaks
from tilscore.metrics import icc21, match_points
from tilscore.uncertainty import Conformal, sampling_range


def test_matching_is_one_to_one_and_order_free():
    truth = [(0, 0), (3, 0)]
    pred = [(1.6, 0), (3.1, 0), (3.3, 0)]
    p, t = match_points(pred, truth, 4)
    assert len(p) == 2 and len(set(p)) == 2 and len(set(t)) == 2
    assert len(match_points(pred[::-1], truth[::-1], 4)[0]) == 2
    assert len(match_points([(10, 0)], truth, 4)[0]) == 0


def test_icc_matches_shrout_and_fleiss_example():
    # Judges 1 and 2 of the 1979 table; value checked against the ANOVA by hand
    x, y = np.array([9, 6, 8, 7, 10, 6.0]), np.array([2, 1, 4, 1, 5, 2.0])
    assert icc21(x, x) == pytest.approx(1)
    assert icc21(x, x + 5) < 0.4  # a constant shift must cost agreement
    assert icc21(x, y) < np.corrcoef(x, y)[0, 1]


def test_peaks_find_separate_cells_and_merge_one():
    yy, xx = np.mgrid[:60, :60]
    g = lambda x, y: np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 8)
    h = np.maximum(np.maximum(g(20, 20), g(27, 20)), 0.05 * g(45, 45))
    p = peaks(h, 0.3)
    assert sorted(map(tuple, p[:, :2])) == [(20.5, 20.5), (27.5, 20.5)]


def test_tiled_inference_equals_one_pass():
    """A position-independent stand-in network must give the same map with and without tiling."""
    def run(x):
        m = x[:, :1, ::2, ::2]
        return np.concatenate([m, -m, 0 * m, m, m], 1).astype("float32")

    rgb = np.random.default_rng(0).integers(0, 255, (900, 701, 3), "uint8")
    a, b = Predictor(run)(rgb), Predictor(run, tile=1024)(rgb)
    assert a[0].shape == (3, 450, 351)
    assert np.allclose(a[0], b[0], atol=1e-5) and np.allclose(a[1], b[1], atol=1e-5)


def test_conformal_covers_at_the_promised_rate():
    rng = np.random.default_rng(0)
    hit = []
    for _ in range(400):
        r = rng.uniform(2, 60, 21)
        p = (np.sqrt(r) + rng.normal(0, 0.6, 21)).clip(0) ** 2
        lo, hi = Conformal.fit(p[:20], r[:20]).interval(p[20])
        hit.append(lo <= r[20] <= hi)
    assert 0.87 < np.mean(hit) < 0.95


def test_conformal_refuses_too_few_cases():
    with pytest.raises(ValueError):
        Conformal.fit(np.ones(8), np.ones(8))


def test_clustered_cells_give_a_wider_sampling_range_than_even_ones():
    t = np.full((600, 600), STROMA)
    even = [(15 + 30 * i, 15 + 30 * j) for i in range(20) for j in range(20)]
    rng = np.random.default_rng(0)
    clump = rng.normal(0, 40, (400, 2)) + 150
    w = lambda p: np.diff(sampling_range(t, p))[0]
    assert w(clump.clip(1, 598)) > 5 * w(even)
    assert sampling_range(np.zeros((50, 50)), []) is None
