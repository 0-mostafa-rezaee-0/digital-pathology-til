# results

| File | What it holds |
| --- | --- |
| `evaluation.json` | Every number in the README and the lesson, with 95% intervals from resampling patients or slides |
| `patients.csv` | One row per patient or slide: the score from the labels, the network, the simple rules and the swap tests |
| `pixel_size.json` | The measured pixel size of the training images |
| `readers.json` | How far apart people are on the same region |
| `simple_fixes.json` | Two quick repairs, tried after the external result was known |
| `training_log.json` | Loss and tuning scores while the network learned |

Names in `patients.csv`: `coverage` is the TIL score in percent, `density` is TILs per mm², `share` is the percentage of stromal cells that are
TILs, and `mm2` is the stroma measured. `human_tissue_network_cells` uses the regions people drew and the network's cells.
`network_tissue_reference_cells` is the reverse. Slide-level numbers in the `tiger` rows are derived from TIGER data (CC BY-NC 4.0).
