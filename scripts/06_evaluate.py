"""All reported numbers. Reads runs/predictions.pkl, writes results/*.json and results/patients.csv."""

import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from tilscore.config import EPITHELIUM, IGNORE, MATCH_UM, OTHER, STROMA, TIL_RADIUS_UM
from tilscore.metrics import bootstrap, icc21, match_points
from tilscore.reference import HUMAN_TIL
from tilscore.score import footprint, region_sweep, stromal_score
from tilscore.uncertainty import Conformal

MIN_STROMA_MM2 = 0.02
CI = lambda v: [round(float(x), 4) for x in v]


def valid(tissue, ref):
    """Score only where the annotators gave a tissue label."""
    return np.where(ref == IGNORE, OTHER, tissue)


def pooled(tiles, pick, radius=TIL_RADIUS_UM, whole=False):
    """Patient-level score: add up covered and total stroma over all tiles, then divide."""
    cov = area = n = m = 0
    for t in tiles:
        tissue, til, oth = pick(t)
        tissue = valid(tissue, t["ref"][0])
        if whole:
            tissue = np.where((tissue == STROMA) | (tissue == EPITHELIUM), STROMA, tissue)
        s = stromal_score(tissue, til, oth, radius_um=radius)
        if s.stroma_mm2 > 0:
            cov += s.coverage * s.stroma_mm2
            area += s.stroma_mm2
            n += s.n_til
            m += s.n_other
    if area < 1e-9:
        return dict(coverage=np.nan, density=np.nan, share=np.nan, mm2=0.0)
    return dict(coverage=cov / area, density=n / area, share=100 * n / (n + m) if n + m else np.nan, mm2=area)


METHODS = {
    "reference": lambda t: t["ref"],
    "network": lambda t: t["net"],
    "classical": lambda t: t["base"],
    "human_tissue_network_cells": lambda t: (t["ref"][0], t["net"][1], t["net"][2]),
    "network_tissue_reference_cells": lambda t: (t["net"][0], t["ref"][1], t["ref"][2]),
}


def agreement(p, r, name, conf=None):
    p, r = np.asarray(p, float), np.asarray(r, float)
    p = np.nan_to_num(p)  # a method that finds no stroma at all is scored as zero, not dropped
    n = len(r)
    mae = lambda i: np.abs(p[i] - r[i]).mean()
    rho = lambda i: spearmanr(p[i], r[i])[0] if np.ptp(p[i]) > 0 else np.nan
    out = dict(method=name, n=n, mae=round(mae(np.arange(n)), 2), mae_ci=CI(bootstrap(mae, n)), bias=round(float((p - r).mean()), 2))
    if np.ptp(p) > 0:
        out.update(spearman=round(rho(np.arange(n)), 3), spearman_ci=CI(bootstrap(rho, n)), icc=round(icc21(p, r), 3), icc_ci=CI(bootstrap(lambda i: icc21(p[i], r[i]), n)))
    if conf:
        lo, hi = conf.interval(p)
        ok = (r >= lo - 1e-9) & (r <= hi + 1e-9)
        out.update(range_level=conf.level, range_hit=int(ok.sum()), range_hit_rate=round(ok.mean(), 3), median_range_width=round(float(np.median(hi - lo)), 1))
    return out


def tissue_scores(units, which):
    """Dice per class, pooled over pixels, with a bootstrap over patients."""
    C = []
    for tiles in units.values():
        c = np.zeros((3, 3))
        for t in tiles:
            r = t["ref"][0]
            ok = r != IGNORE
            c += np.bincount(r[ok].astype(int) * 3 + t[which][0][ok], minlength=9).reshape(3, 3)
        C.append(c)
    C = np.array(C)
    d = lambda i, k: 2 * C[i, k, k].sum() / max(C[i, k].sum() + C[i, :, k].sum(), 1)
    all_ = np.arange(len(C))
    share = C.sum(0) / C.sum(0).sum(1, keepdims=True)
    names = ("epithelium", "stroma", "other")
    called = {r: {c: round(float(share[i, j]), 3) for j, c in enumerate(names)} for i, r in enumerate(names)}
    return dict(called=called) | {n: dict(dice=round(d(all_, k), 3), ci=CI(bootstrap(lambda i: d(i, k), len(C)))) for k, n in ((EPITHELIUM, "epithelium"), (STROMA, "stroma"), (OTHER, "other"))}


def cells_in(points, rect):
    p = np.asarray(points, float)
    p = p.reshape(-1, p.shape[-1] if len(p) else 2)
    return p[(p[:, 0] >= rect[0]) & (p[:, 0] < rect[2]) & (p[:, 1] >= rect[1]) & (p[:, 1] < rect[3])][:, :2]


def cell_scores(units, which, human_fields):
    rows, where = [], np.zeros((2, 2))
    for tiles in units.values():
        c = np.zeros(3)
        for t in tiles:
            if human_fields:
                jobs = []
                for f in t["fields"]:
                    r = np.array(f["rect"]) / 2
                    pt = lambda keep: np.array([(x / 2, y / 2) for n, x, y in f["nuc"] if keep(n)], float).reshape(-1, 2)
                    jobs.append((cells_in(t[which][1], r), cells_in(pt(lambda n: n in HUMAN_TIL), r), cells_in(pt(lambda n: n == "unlabeled"), r)))
            else:
                ok = t["ref"][0] != IGNORE
                p = np.asarray(t[which][1], float)
                p = p[:, :2] if len(p) else np.zeros((0, 2))
                iy, ix = np.clip(p[:, 1].astype(int), 0, ok.shape[0] - 1), np.clip(p[:, 0].astype(int), 0, ok.shape[1] - 1)
                jobs = [(p[ok[iy, ix]], t["ref"][1], np.zeros((0, 2)))]
            for d, g, u in jobs:
                pi, ti = match_points(d, g, MATCH_UM)
                rest = np.delete(d, pi, 0)
                c += len(pi), len(d) - len(match_points(rest, u, MATCH_UM)[0]), len(g)
                if len(g):
                    ts = t["ref"][0][np.clip(g[:, 1].astype(int), 0, t["ref"][0].shape[0] - 1), np.clip(g[:, 0].astype(int), 0, t["ref"][0].shape[1] - 1)]
                    hit = np.isin(np.arange(len(g)), ti)
                    for k, v in enumerate((STROMA, EPITHELIUM)):
                        where[k] += ((ts == v) & hit).sum(), (ts == v).sum()
        rows.append(c)
    R = np.array(rows)
    R = R[R[:, 1:].sum(1) > 0]
    f = lambda i: 2 * R[i, 0].sum() / max(R[i, 1:].sum(), 1)
    s = R.sum(0)
    return dict(units=len(R), true=int(s[2]), found=int(s[1]), matched=int(s[0]), f1=round(f(np.arange(len(R))), 3), f1_ci=CI(bootstrap(f, len(R))), precision=round(s[0] / max(s[1], 1), 3), recall=round(s[0] / s[2], 3), recall_in_stroma=round(where[0, 0] / max(where[0, 1], 1), 3), n_in_stroma=int(where[0, 1]), recall_in_tumor_nests=round(where[1, 0] / max(where[1, 1], 1), 3), n_in_tumor_nests=int(where[1, 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, default=Path("runs/predictions.pkl"))
    ap.add_argument("--adapted", type=Path, default=Path("runs/predictions_adapted.pkl"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()
    data = pickle.load(open(a.pred, "rb"))
    sets = {}
    for t in data:
        sets.setdefault(t["set"], {}).setdefault(t["unit"], []).append(t)
    rows, S = [], {}
    for name, units in sets.items():
        for u, tiles in units.items():
            r = dict(set=name, unit=u, hospital=tiles[0]["hospital"], tiles=len(tiles))
            for m, pick in METHODS.items():
                for k, v in pooled(tiles, pick).items():
                    r[f"{m}_{k}"] = round(float(v), 4)
            r["no_region_step_coverage"] = round(pooled(tiles, METHODS["network"], whole=True)["coverage"], 4)
            r["scored"] = r["reference_mm2"] >= MIN_STROMA_MM2
            rows.append(r)
        S[name] = [r for r in rows if r["set"] == name and r["scored"]]
    col = lambda rs, k: np.array([r[k] for r in rs], float)
    conf = {}
    for m in ("network", "classical"):
        conf[m] = Conformal.fit(np.nan_to_num(col(S["calib"], f"{m}_coverage")), col(S["calib"], "reference_coverage"))
    conf["network"].save(Path("models/conformal.json"))
    constant = float(np.median(col(S["calib"], "reference_coverage")))
    report = dict(min_stroma_mm2=MIN_STROMA_MM2, footprint_radius_um=round(TIL_RADIUS_UM, 3), conformal={k: v.__dict__ for k, v in conf.items()}, sets={})
    for name in ("calib", "test", "tiger"):
        rs, units = S[name], sets[name]
        ref = col(rs, "reference_coverage")
        g = [agreement(col(rs, f"{m}_coverage"), ref, m, conf.get(m)) for m in list(METHODS)[1:]]
        g.append(agreement(col(rs, "no_region_step_coverage"), ref, "no_region_step"))
        g.append(agreement(np.full(len(ref), constant), ref, "always_the_calibration_median"))
        g.append(agreement(np.full(len(ref), np.median(ref)), ref, "always_this_sets_own_median"))
        q = dict(units=len(units), images=sum(map(len, units.values())), scored=len(rs), reference_stroma_mm2=round(col(rs, "reference_mm2").sum(), 2), reference_coverage_quartiles=CI(np.percentile(ref, [0, 25, 50, 75, 100])), score=g)
        q["density_per_mm2"] = {m: agreement(col(rs, f"{m}_density"), col(rs, "reference_density"), m) for m in ("network", "classical")}
        if name == "test":
            q["share_of_stromal_cells"] = agreement(col(rs, "network_share"), col(rs, "reference_share"), "network")
        q["tissue"] = {m: tissue_scores(units, k) for m, k in (("network", "net"), ("classical", "base"))}
        q["til_detection"] = {m: cell_scores(units, k, name != "tiger") for m, k in (("network", "net"), ("classical", "base"))}
        if name != "tiger":  # how good are the machine-made labels that came with the data?
            q["til_detection"]["labels_that_came_with_the_data"] = cell_scores(units, "machine", True)
        if name == "tiger":
            q["by_lab"] = {h: agreement(col([r for r in rs if r["hospital"] == h], "network_coverage"), col([r for r in rs if r["hospital"] == h], "reference_coverage"), "network", conf["network"]) for h in ("RUMC", "JB")}
        report["sets"][name] = q
    if a.adapted.exists():
        ad = pickle.load(open(a.adapted, "rb"))
        res = {}
        for name in ("tiger", "test"):
            un = {}
            for t in ad[name]:
                un.setdefault(t["unit"], []).append(t)
            ids = [r["unit"] for r in S[name]]
            ref = col(S[name], "reference_coverage")
            sc = lambda m: [pooled(un[u], METHODS[m])["coverage"] for u in ids]
            res[name] = dict(score=[agreement(sc(m), ref, m) for m in ("network", "human_tissue_network_cells", "network_tissue_reference_cells")], tissue=tissue_scores(un, "net"), til_detection=cell_scores(un, "net", name != "tiger"))
        for r in S["tiger"]:
            r["adapted_network_coverage"] = round(pooled([t for t in ad["tiger"] if t["unit"] == r["unit"]], METHODS["network"])["coverage"], 4)
        report["after_local_training"] = res
    # How much does the choice of window move the score? Uses the reference labels, so no model error is mixed in.
    sweep = []
    for name in ("test", "tiger"):
        for r in S[name]:
            v = []
            for t in sets[name][r["unit"]]:
                x = region_sweep(valid(t["ref"][0], t["ref"][0]), t["ref"][1], 200)
                v.append(x[np.isfinite(x)])
            v = np.concatenate(v)
            if len(v) >= 20:
                sweep.append(dict(set=name, unit=r["unit"], all=r["reference_coverage"], p05=float(np.quantile(v, 0.05)), p50=float(np.median(v)), p95=float(np.quantile(v, 0.95)), max=float(v.max())))
    report["window_choice"] = dict(window_um=200, per_unit=[{k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()} for s in sweep])
    for name in ("test", "tiger"):
        w = np.array([[s["all"], s["p05"], s["p95"], s["max"]] for s in sweep if s["set"] == name])
        med = lambda v: round(float(np.median(v)), 1)
        report["window_choice"][name] = dict(units=len(w), median_whole=med(w[:, 0]), median_low_window=med(w[:, 1]), median_high_window=med(w[:, 2]), median_spread_points=med(w[:, 2] - w[:, 1]), median_hottest=med(w[:, 3]))
    # The footprint is a convention, not a measurement. Show what other choices would do.
    rad = {}
    for area in (32, 64, 128, 200):
        rr = (area / np.pi) ** 0.5
        rad[area] = {n: dict(median_reference=round(float(np.median([pooled(sets[n][r["unit"]], METHODS["reference"], rr)["coverage"] for r in S[n]])), 1), spearman_network=round(spearmanr([pooled(sets[n][r["unit"]], METHODS["network"], rr)["coverage"] for r in S[n]], [pooled(sets[n][r["unit"]], METHODS["reference"], rr)["coverage"] for r in S[n]])[0], 3)) for n in ("test", "tiger")}
    report["footprint_area_um2"] = rad
    a.out.mkdir(exist_ok=True)
    (a.out / "evaluation.json").write_text(json.dumps(report, indent=1, default=float))
    with open(a.out / "patients.csv", "w", newline="") as f:
        w = csv.DictWriter(f, [*rows[0].keys(), "adapted_network_coverage"])
        w.writeheader()
        w.writerows(rows)
    for n, q in report["sets"].items():
        print("\n==", n, q["units"], "units,", q["scored"], "scored; reference quartiles", q["reference_coverage_quartiles"])
        for g in q["score"]:
            print("  ", {k: v for k, v in g.items()})
        print("   tissue", q["tissue"])
        print("   cells", q["til_detection"])
    print("after local training", json.dumps(report.get("after_local_training"), default=float))
    print({k: v for k, v in report["window_choice"].items() if k != "per_unit"}, rad)


if __name__ == "__main__":
    main()
