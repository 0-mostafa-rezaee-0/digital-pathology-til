import numpy as np
import pytest

from tilscore.config import EPITHELIUM, OTHER, STROMA, TIL_AREA_UM2
from tilscore.score import footprint, grid_scores, region_sweep, stroma_region, stromal_score


def test_worked_example_from_the_lesson():
    # 200 x 100 um: left half tumor, right half stroma, 0.01 mm2 of stroma, 20 TILs well apart
    t = np.full((100, 200), STROMA)
    t[:, :100] = EPITHELIUM
    tils = [(110 + 18.23 * i, 12 + 25.31 * j) for i in range(5) for j in range(4)]
    s = stromal_score(t, tils)
    assert s.stroma_mm2 == pytest.approx(0.01)
    assert s.density == pytest.approx(2000)
    assert s.coverage == pytest.approx(100 * 20 * TIL_AREA_UM2 / 10000, rel=0.04)  # 12.8 %


def test_tils_inside_tumor_nests_do_not_count():
    t = np.full((100, 100), STROMA)
    t[:, :50] = EPITHELIUM
    s = stromal_score(t, [(20, 50), (25, 60), (80, 50)])
    assert s.n_til == 1


def test_overlapping_cells_are_not_counted_twice_in_coverage():
    t = np.full((50, 50), STROMA)
    a = stromal_score(t, [(25, 25)])
    b = stromal_score(t, [(25, 25), (25.2, 25.1)])
    assert b.coverage < 1.2 * a.coverage and b.density == 2 * a.density


def test_footprint_area_matches_the_published_64_um2():
    big = footprint([(20 + 40 * i + 0.13 * i, 20 + 40 * j + 0.29 * j) for i in range(8) for j in range(8)], (400, 400))
    assert big.sum() / 64 == pytest.approx(TIL_AREA_UM2, rel=0.03)


def test_no_stroma_gives_no_score_instead_of_zero():
    s = stromal_score(np.full((40, 40), EPITHELIUM), [(10, 10)])
    assert np.isnan(s.coverage) and s.stroma_mm2 == 0


def test_margin_keeps_only_stroma_near_tumor():
    t = np.full((100, 100), STROMA)
    t[:, :10] = EPITHELIUM
    assert stroma_region(t, margin_um=20).sum() == 20 * 100
    assert stroma_region(np.full((10, 10), STROMA), margin_um=20).sum() == 0


def test_glass_and_necrosis_are_outside_the_denominator():
    t = np.full((100, 100), STROMA)
    t[:50] = OTHER
    assert stromal_score(t, []).stroma_mm2 == pytest.approx(0.005)


def test_window_sweep_agrees_with_scoring_the_window_directly():
    rng = np.random.default_rng(0)
    t = np.full((300, 400), STROMA)
    t[50:150, 60:200] = EPITHELIUM
    p = rng.uniform(0, 1, (150, 2)) * [400, 300]
    m = region_sweep(t, p, 100, step_um=50)
    roi = np.zeros(t.shape, bool)
    roi[100:200, 150:250] = True
    cov = (footprint(p[t[p[:, 1].astype(int), p[:, 0].astype(int)] == STROMA], t.shape) & (t == STROMA) & roi).sum() / ((t == STROMA) & roi).sum()
    assert m[2, 3] == pytest.approx(100 * cov)


def test_grid_totals_add_up_to_the_whole():
    rng = np.random.default_rng(1)
    t = np.where(rng.random((250, 330)) < 0.7, STROMA, EPITHELIUM)
    p = rng.uniform(0, 1, (100, 2)) * [330, 250]
    _, a, c = grid_scores(t, p)
    assert 100 * c.sum() / a.sum() == pytest.approx(stromal_score(t, p).coverage)
