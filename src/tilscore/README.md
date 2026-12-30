# tilscore

| File | Job |
| --- | --- |
| `score.py` | The rule itself: which stroma counts, how much of it TILs cover, and how the score moves with the window |
| `uncertainty.py` | Two ranges: other stroma (block bootstrap) and computer against labels (split conformal) |
| `infer.py` | Runs the exported network over an image of any size, and turns heatmaps into cell centers |
| `classical.py` | The simple rival: color separation, size and shape rules, no learning |
| `model.py` | The network, for training only |
| `reference.py` | Turns the public labels into the same form as the network's output |
| `metrics.py` | Cell matching, Dice, ICC, bootstrap over patients |
| `config.py` | Shared constants, with the reason for each |
| `cli.py` | `tilscore image.png --mpp 0.5` |

Scoring needs only NumPy, SciPy, Pillow, scikit-image and onnxruntime. PyTorch is needed only to train.
