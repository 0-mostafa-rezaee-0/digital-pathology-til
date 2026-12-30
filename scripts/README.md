# scripts

Run them from the project folder in this order: 00, 01, 02, 03, 04, 05, 09, 06, 07, 10, 08.

| Script | What it does | Time on 4 CPU cores |
| --- | --- | --- |
| `00_download.sh` | Gets about 6 GB of public data | depends on the line |
| `01_prepare_panoptils.py` | Tiles at a true 0.5 µm per pixel, and the split by hospital | under 1 minute |
| `02_register_nucls.py` | Places the human-labeled fields in the tiles and measures the real pixel size | about 1 minute |
| `03_train.py` | Trains the network | 1 to 2 hours |
| `04_export_and_tune.py` | Exports it and picks thresholds on 12 tuning patients | about 3 minutes |
| `05_predict.py` | Runs the frozen program over calibration, test and external images | about 5 minutes |
| `06_evaluate.py` | Computes every reported number | about 1 minute |
| `07_reader_variation.py` | How far apart people are, from public reads | seconds |
| `08_export_web.py` | Writes the web page's data and the Python-to-page check file | under 1 minute |
| `09_adapt.py` | A side experiment: train a little on half of the European slides, test on the other half | about 25 minutes |
| `10_simple_fixes.py` | Two cheap repairs that did not help | about 1 minute |

Nothing in the shipped program was chosen on the test hospitals or on TIGER. Scripts 05 and 06 score them once with frozen settings. Scripts 09 and
10 came later, after that result was known: 09 trains and tests side networks on TIGER, and 10 tries two repairs on both sets. Neither changes what is shipped.

The training behind the shipped network was interrupted after 24 of 36 epochs, when the machine restarted. It was finished with
`03_train.py --init runs/seed0/ema.pt --epochs 7 --lr-scale 0.35 --seed 1 --out runs/seed0b`. Both logs are in `results/training_log.json`.
A single uninterrupted run should end close to the same place, but not on the same numbers.
