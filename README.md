# TIL scoring: where you look changes the score

**Live demo:** https://digital-pathology-til.vercel.app

Scores **stromal tumor-infiltrating lymphocytes** (TILs, immune cells between the tumor nests) on ordinary H&E images of breast cancer, and shows
how much the answer depends on the region that is read. **Research demo. Not a medical device, not for diagnosis or treatment decisions.**

- **Learn it:** [docs/lesson.md](docs/lesson.md) tells the whole story without code or pictures. [docs/sources.md](docs/sources.md) has the links.
- **Try it:** `cd web && npm ci && npm start`, then open http://localhost:8080. To put it online, see [DEPLOY.md](DEPLOY.md).
- **Where it stands:** [STATUS.md](STATUS.md).

## What it does

1. A small network marks tumor, stroma and tissue to leave out, and finds the center of every TIL.
2. The score is the share of stromal area that TILs cover, following the
   [International TILs Working Group](https://pmc.ncbi.nlm.nih.gov/articles/PMC6267863). Each TIL gets 64 µm², the rule of the open TIGER baseline.
3. The page lets you move a window over the tissue, change the rules, compare with the reference labels, and run the network on your own image inside the browser.

## Results

Agreement is ICC(2,1) between the program's score and the score computed from the labels. Brackets hold 95% intervals.
In the first column people drew the tissue, but about 95% of the TIL labels behind the score were made by another model. In the second column people made both.

| | 35 patients, 3 held-out hospitals (TCGA) | 44 slides, Netherlands and Belgium (TIGER) |
| --- | --- | --- |
| **Network** | **0.83** (0.72 to 0.90) | **0.23** (-0.04 to 0.53) |
| Simple color-and-shape rules | 0.61 (0.36 to 0.76) | 0.03 (-0.16 to 0.29) |
| No stroma step: TILs over tumor and stroma | 0.89 (0.78 to 0.95) | 0.12 (-0.11 to 0.42) |
| A person draws the regions, the network finds the cells | 0.87 (0.79 to 0.92) | 0.66 (0.41 to 0.87) |
| The network draws the regions, the cells come from the labels | 0.99 (0.99 to 1.00) | 0.51 (0.34 to 0.64) |
| After learning from 22 local slides (not shipped; first column checked for one of two networks) | 0.87 (0.78 to 0.93) | 0.36 (0.06 to 0.65) |
| Stroma found, Dice | 0.93 | 0.52 |
| TILs found against people's labels, F1 | 0.71 on 2,415 cells | 0.42 on 10,236 cells |
| Average gap / bias, points | 5.6 / +5.5 | 2.5 / -1.2 |
| Average gap if you always say the middle value | 7.8 | 2.5 |

**In plain words:** it works on images like the ones it learned from and fails on slides from other laboratories. Both steps go wrong there. The
training images hold almost no fat, glass or normal tissue, so the network calls 92% of it stroma. It also finds the cells less well. Repairing either
step alone lifts the agreement to 0.51 or 0.66, and 44 slides cannot show which one matters more.

Two findings about the public data that others can use:

- **The PanopTILs refined files state 0.25 µm per pixel. The true size is 0.300.** Ignoring this makes densities 44% too high
  (`results/pixel_size.json`: 699 fields in 106 patients).
- Its cell labels, mostly made by a model, reach F1 0.65 against people in our test hospitals, and mark none of the 108 TILs that people found inside tumor nests.

How hard is the task for people? In public data from another study, two readers of the same region differ by 8.6 points on average (`results/readers.json`).

## Use it on an image

```bash
pip install -e .
tilscore my_image.png --mpp 0.25
```

`--mpp` is micrometers per pixel. There is no default on purpose: a wrong value makes the score wrong.

## Rebuild the numbers

```bash
pip install -e ".[train,test]" pandas
bash scripts/00_download.sh     # about 6 GB
# then the numbered scripts, in the order given in scripts/README.md
python -m pytest
```

## Folders

| Folder | What is in it |
| --- | --- |
| [src/tilscore](src/tilscore) | The Python package |
| [scripts](scripts) | From download to results, numbered |
| [models](models) | The network, its frozen settings and the patient split |
| [results](results) | Every reported number |
| [web](web) | The page |
| [tests](tests) | Python tests |
| [docs](docs) | Lesson and sources |

Data and licenses: [DATA_LICENSES.md](DATA_LICENSES.md). The shipped network started from ImageNet weights and was trained on CC0 data. TIGER (CC BY-NC 4.0) was used for testing and for side experiments.

## Part of a series

One of eight research demos on digital scores in cancer pathology. All of them are on [one page](https://digital-pathology-score.vercel.app).
