# models

| File | What it is |
| --- | --- |
| `tilnet.onnx` | The trained network. Input: RGB at 0.5 µm per pixel. Output: a tissue map and two cell maps at 1 µm per pixel |
| `settings.json` | Thresholds, chosen on 12 tuning patients and then frozen |
| `conformal.json` | Width of the 90% range, set on 20 calibration patients |
| `split.json` | Which patient went where. The test set is three whole hospitals |

The same network file is copied to `web/public/model`, because Vercel only sees the `web` folder. A test checks that the copies match.
