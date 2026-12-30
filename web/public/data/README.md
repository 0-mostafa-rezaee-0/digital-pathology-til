# data

Six regions from hospitals that were held out of training (TCGA images through PanopTILs, CC0). They were picked by the density of
TILs in the labels, before the network had seen them.

For each `caseN`: the image at 0.5 µm per pixel, a tissue map from the computer and one from the labels (gray 0 tumor or gland,
100 stroma, 200 left out, 1 µm per pixel), and the cell centers in micrometers. `cases.json` holds the thresholds and the results shown on the page.
