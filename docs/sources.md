# Sources

Numbers in brackets in the lesson point here. "Read" says how much of each source was read for this project (30 December 2026).

## The scoring method

1. Salgado R. and others. *The evaluation of tumor-infiltrating lymphocytes (TILs) in breast cancer: recommendations by an
   International TILs Working Group 2014.* Annals of Oncology, 2015.
   https://pmc.ncbi.nlm.nih.gov/articles/PMC6267863
   Supports: the definition of the score, what goes in and what stays out, "average, not hotspot", and why 100% still leaves gaps
   between cells. Read: the recommendations table.
2. Kos Z. and others. *Pitfalls in assessing stromal tumor infiltrating lymphocytes (sTILs) in breast cancer.* npj Breast Cancer, 2020.
   https://pmc.ncbi.nlm.nih.gov/articles/PMC7217863
   Supports: uneven spread of TILs as the greatest cause of disagreement, the third ring study (ICC 0.76), the other pitfalls, and the
   2019 St. Gallen experts' support for routine reporting in triple-negative disease. Read: introduction, methods, results in part.
3. Amgad M. and others. *Report on computational assessment of Tumor Infiltrating Lymphocytes from the International
   Immuno-Oncology Biomarker Working Group.* npj Breast Cancer, 2020. https://pmc.ncbi.nlm.nih.gov/articles/PMC7217824
   Supports: software should find the region first, then the cells, and leave out necrosis, normal tissue and in-situ disease. Read: in part.

## Why the score matters

4. Loi S. and others. *Tumor-Infiltrating Lymphocytes and Prognosis: A Pooled Individual Patient Analysis of Early-Stage
   Triple-Negative Breast Cancers.* Journal of Clinical Oncology, 2019. https://doi.org/10.1200/JCO.18.01010
   Supports: 2,148 patients from nine studies, average score 23%, and that the score adds independent information. Read: abstract.
5. Leon-Ferre R. and others. *Tumor-Infiltrating Lymphocytes in Triple-Negative Breast Cancer.* JAMA, 2024.
   https://doi.org/10.1001/jama.2024.3056
   Supports: 1,966 patients treated without chemotherapy, and the 94% against 78% comparison in stage I. Read: abstract.
6. *Tumor-Infiltrating Lymphocytes in Triple-Negative Breast Cancer: Prognostic Significance, Predictive Value, and Emerging
   Directions for Clinical Implementation.* Cancers, 2026. https://www.mdpi.com/2072-6694/18/10/1588
   Supports: cut-offs for choosing treatment are still an open question, and trials are testing them. Read: most of it.

## How much people disagree

7. Denkert C. and others. *Standardized evaluation of tumor-infiltrating lymphocytes in breast cancer: results of the ring studies.*
   Modern Pathology, 2016. https://doi.org/10.1038/modpathol.2016.109
   Supports: ICC 0.70 in the first ring study and 0.89 in the second, with reference pictures. Read: abstract.
8. High-Throughput Truthing (HTT) pilot study data, version 2.0.1. https://github.com/DIDSR/HTT
   Supports: our own calculation of how far two readers are apart. Read: the data and its manual.
9. Elfer K. and others. *Pilot study to evaluate tools to collect pathologist annotations for validating machine learning algorithms.*
   Journal of Medical Imaging, 2022. https://pmc.ncbi.nlm.nih.gov/articles/PMC9326105
   Supports: how the HTT reads were collected, and the groups 0 to 10, 11 to 40 and 41 to 100%. Read: in part.

## Software for TILs

10. Liu S., Amgad M. and others. *A panoptic segmentation dataset and deep-learning approach for explainable scoring of
    tumor-infiltrating lymphocytes.* npj Breast Cancer, 2024. https://pmc.ncbi.nlm.nih.gov/articles/PMC11213912
    Supports: the PanopTILs data, how its cell labels were extended by a model, three ways to turn counts into a score, and
    correlations of 0.58 to 0.61 with two pathologists. Read: in full.
11. van Rijthoven M. and others. *Analysis of computational tumor-infiltrating lymphocytes in breast cancer from the results of the
    TIGER challenge.* Nature Communications, 2026. https://doi.org/10.1038/s41467-026-72956-x
    Supports: nine open programs on 3,708 cancers, average correlation with pathologists 0.61 (range 0.26 to 0.85), and that the
    choice of region matters. Read: main text.
12. TIGER baseline program, file `tilscore.py`. https://github.com/DIAGNijmegen/pathology-tiger-baseline
    Supports: 8 x 8 µm, which is 64 µm², for each TIL. Read: the code of that rule.

## Data

13. PanopTILs refined, 1,349 tiles. https://huggingface.co/datasets/csmp-hub/panoptils_refined (CC0)
14. NuCLS, corrected single-rater subset. https://huggingface.co/datasets/MedOtter/NuCLS (CC0)
15. TIGER training set, region-level labels. https://doi.org/10.5281/zenodo.6014422 (CC BY-NC 4.0)

## Not checked

The current texts of the ESMO, NCCN and ASCO/CAP guidelines were not read. Anyone who quotes a clinical recommendation should look there.
