"""How far apart are pathologists on the same small region? Public reads from the FDA-led HTT pilot study (CC0).

These are different slides from ours (the images need an account, so we did not use them). The numbers show how much
people differ. They are not a test of this software.

    git clone --depth 1 https://github.com/DIDSR/HTT data/HTT
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

d = pd.read_csv("data/HTT/inst/extdata/pilotHTT_RST.csv")
d = d[d.modalityID != "camic-expert"]  # keep independent reads only, leave the expert-panel session out
e = d[d.densityTILs.notna()].groupby(["caseID", "readerID"]).densityTILs.mean().reset_index()
rng, diff, level, first, second = np.random.default_rng(0), [], [], [], []
spread = []
for _, g in e.groupby("caseID"):
    v = g.densityTILs.to_numpy()
    if len(v) < 2:
        continue
    i, j = np.triu_indices(len(v), 1)
    diff.append(np.abs(v[i] - v[j]).mean())
    level.append(v.mean())
    a, b = rng.permutation(v)[:2]
    first.append(a), second.append(b)
    if len(v) >= 5:
        spread.append((v.mean(), v.max() - v.min()))
diff, level = np.array(diff), np.array(level)
s = np.array(spread)
bands = [(0, 5), (5, 10), (10, 20), (20, 40), (40, 101)]
agree = d.groupby("caseID").evaluable.mean()
out = dict(
    reads=int(d.densityTILs.notna().sum()), regions=int(d.caseID.nunique()), slides=int(d.WSI.nunique()), readers=int(d.readerID.nunique()),
    regions_with_two_or_more_readers=len(diff),
    mean_abs_difference_two_readers=round(float(diff.mean()), 1),
    by_mean_score=[dict(low=lo, high=min(hi, 100), regions=int(((level >= lo) & (level < hi)).sum()), mean_abs_difference=round(float(diff[(level >= lo) & (level < hi)].mean()), 1), median_lowest_to_highest=round(float(np.median(s[(s[:, 0] >= lo) & (s[:, 0] < hi), 1])), 1)) for lo, hi in bands],
    regions_where_readers_disagree_on_whether_it_can_be_scored=round(float(((agree > 0.1) & (agree < 0.9)).mean()), 3),
)
Path("results/readers.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
