# Data and licenses

No raw data is stored in this folder. `scripts/00_download.sh` fetches it from the public sources below.

| Source | What we used it for | License | Shipped here? |
| --- | --- | --- | --- |
| [PanopTILs, refined subset](https://huggingface.co/datasets/csmp-hub/panoptils_refined), built on [PanopTILs](https://sites.google.com/view/panoptils/) | Training, tuning, calibration and the held-out hospital test. 1,349 tiles, 150 patients. | CC0 1.0 | Six regions from held-out hospitals, in `web/public/data` |
| [NuCLS, corrected single-rater subset](https://huggingface.co/datasets/MedOtter/NuCLS) | Cell labels made or corrected by people | CC0 1.0 | No |
| [TIGER training set, region-level labels](https://doi.org/10.5281/zenodo.6014422) | External test: 44 slides from the Netherlands and Belgium. A side experiment also trained on half of them at a time; those networks are not shipped | CC BY-NC 4.0 (non-commercial) | No images. Only our summary numbers per slide |
| [HTT pilot study reads](https://github.com/DIDSR/HTT) | How far apart readers are | CC0 1.0 | Only summary numbers |
| [RegNetY-008 ImageNet weights](https://huggingface.co/timm/regnety_008.pycls_in1k) | Starting point of the network | MIT | Inside `models/tilnet.onnx`, after training |

The images come from The Cancer Genome Atlas, which publishes them without names. The patient codes are the public TCGA codes.

**Attribution for TIGER:** van Rijthoven M. and others, *Analysis of computational tumor-infiltrating lymphocytes in breast cancer
from the results of the TIGER challenge*, Nature Communications 2026, [doi 10.1038/s41467-026-72956-x](https://doi.org/10.1038/s41467-026-72956-x).

**Before any commercial use:** the TIGER license does not allow it, so the external test would have to be redone on other data.
The shipped network was not trained on TIGER.
