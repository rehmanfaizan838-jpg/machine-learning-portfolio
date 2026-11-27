# Prostate MRI: 3-class PI-RADS grouping (Practical 6)

Three-class PI-RADS grouping (1–2 / 3 / 4–5) on public PI-CAI prostate MRI, comparing hand-crafted features, frozen ImageNet features, and a small teacher–student distillation. An AIIMS external-test cell is in the notebook and was not run.

Notebook: [`Practical6_Prostate_MRI_PIRADS_Distillation.ipynb`](Practical6_Prostate_MRI_PIRADS_Distillation.ipynb) (executed). Scripts: [`run_picai.py`](run_picai.py), [`extract_early_fusion.py`](extract_early_fusion.py), [`picai_pipeline.py`](picai_pipeline.py). Metrics: [`results/p6_cv_results.csv`](results/p6_cv_results.csv), [`results/early_vs_late_table.csv`](results/early_vs_late_table.csv), [`results/extract_early.log`](results/extract_early.log), [`results/early_late_timing_box.json`](results/early_late_timing_box.json).

## Objective

Classify each exam into PI-RADS 1–2, PI-RADS 3, or PI-RADS 4–5 from T2W, ADC and high-b DWI, and test whether feature distillation from a teacher that also sees clinical values improves an image-only student.

## Dataset

- **Images used:** PI-CAI public training and development set, folds 0 and 1. [Zenodo 6624726](https://zenodo.org/records/6624726) (DOI [10.5281/zenodo.6624726](https://doi.org/10.5281/zenodo.6624726)), the record named in the notebook. Challenge page: [pi-cai.grand-challenge.org](https://pi-cai.grand-challenge.org/). Zenodo [6667655](https://zenodo.org/records/6667655) is the PI-CAI study protocol, not the image archive.
- **Labels:** [`picai_labels`](https://github.com/DIAGNijmegen/picai_labels) `marksheet.csv`, column `lesion_PIRADS`. Patient label = highest lesion PI-RADS, mapped 1–2 → 0, 3 → 1, 4–5 → 2. No reported lesion → 0.
- Printed cohort: **598 exams, 590 patients**. Class counts: PI-RADS 1–2 = 250, PI-RADS 3 = 56, PI-RADS 4–5 = 292.
- Images, feature arrays (`*.npz`), `final_student.pt` and `final_student_prep.pkl` are not in this repository.

The notebook's AIIMS section describes a separate external test. That test was not run. No AIIMS images were used.

## Method

- Preprocessing follows `picai_prep`: align ADC and high-b DWI to T2W, resample to 3 × 0.5 × 0.5 mm, centre-crop 20 × 256 × 256, z-score each sequence.
- A pretrained PI-CAI baseline U-Net (the same weights as Practical 7) localises a hotspot. On PI-CAI each case is scored only by the fold model that did not train on it.
- Deep features: ImageNet ResNet-18 on a 32 mm lesion crop and a central gland crop. Late fusion runs one pass per sequence (3,072-D). Early fusion stacks T2W, ADC and high-b DWI as the three channels of one pass (1,024-D).
- Eight hand-crafted values: U-Net max and top-100 mean, detection-map max, detection volume, candidate count, ADC at the hotspot, 10th-percentile central ADC, z-scored high-b DWI at the hotspot.
- Classifiers: logistic regression, and a small MLP teacher (image features plus PSA, PSA density, volume and age) distilled into an image-only student (KL to the teacher plus MSE on hidden features).
- Validation: 5-fold `StratifiedGroupKFold` by patient, three seeds (0, 1, 2). Scaler, PCA and teacher are fit inside the training fold only. Metrics below are mean ± standard deviation over those repeats, as printed and saved.

## Results

From the notebook printout and [`results/p6_cv_results.csv`](results/p6_cv_results.csv). The highest QWK in this table is logistic regression on the 8 hand-crafted features.

| Model | Acc | BalAcc | MacroF1 | QWK | AUC_ovr | Recall PI-RADS 1–2 | Recall PI-RADS 3 | Recall PI-RADS 4–5 |
|---|---|---|---|---|---|---|---|---|
| **LR hand-crafted (8)** | 0.613 ± 0.012 | **0.542 ± 0.024** | **0.526 ± 0.017** | **0.497 ± 0.007** | **0.726 ± 0.010** | 0.675 ± 0.017 | **0.339 ± 0.062** | 0.613 ± 0.007 |
| LR T2W only (deep) | 0.443 ± 0.004 | 0.384 ± 0.008 | 0.376 ± 0.005 | 0.187 ± 0.012 | 0.583 ± 0.004 | 0.376 ± 0.007 | 0.238 ± 0.021 | 0.539 ± 0.010 |
| LR ADC only (deep) | 0.459 ± 0.019 | 0.401 ± 0.012 | 0.394 ± 0.012 | 0.222 ± 0.016 | 0.577 ± 0.003 | 0.487 ± 0.029 | 0.238 ± 0.027 | 0.478 ± 0.020 |
| LR HBV only (deep) | 0.495 ± 0.015 | 0.446 ± 0.016 | 0.429 ± 0.014 | 0.275 ± 0.026 | 0.624 ± 0.021 | 0.476 ± 0.011 | 0.315 ± 0.021 | 0.546 ± 0.017 |
| LR all 3 sequences (deep) + hand-crafted | 0.593 ± 0.011 | 0.503 ± 0.022 | 0.497 ± 0.017 | 0.462 ± 0.018 | 0.700 ± 0.005 | 0.643 ± 0.012 | 0.250 ± 0.054 | 0.615 ± 0.004 |
| MLP teacher (image + clinical) | **0.656 ± 0.002** | 0.505 ± 0.008 | 0.501 ± 0.012 | 0.455 ± 0.003 | 0.696 ± 0.011 | 0.724 ± 0.007 | 0.083 ± 0.027 | 0.707 ± 0.009 |
| MLP student, no distillation | 0.635 ± 0.010 | 0.483 ± 0.003 | 0.477 ± 0.002 | 0.414 ± 0.027 | 0.669 ± 0.011 | 0.701 ± 0.027 | 0.060 ± 0.021 | 0.689 ± 0.013 |
| MLP student + feature distillation | 0.652 ± 0.005 | 0.491 ± 0.002 | 0.481 ± 0.006 | 0.446 ± 0.016 | 0.683 ± 0.007 | 0.731 ± 0.017 | 0.042 ± 0.021 | 0.701 ± 0.008 |

The teacher has the highest accuracy (0.656 ± 0.002) and a lower QWK (0.455 ± 0.003) than the 8-feature logistic regression. Distillation moves the image-only student from QWK 0.414 ± 0.027 and accuracy 0.635 ± 0.010 to QWK 0.446 ± 0.016 and accuracy 0.652 ± 0.005. PI-RADS 3 recall for the three MLPs is 0.083 ± 0.027, 0.060 ± 0.021 and 0.042 ± 0.021.

Printed csPCa rate by PI-RADS group (biopsy label, rounded in the notebook to 2 decimals): group 0 = 0.00, group 1 = 0.11, group 2 = 0.54. Missing clinical values: 200 (of 598 × 4).

Early vs late fusion, same 598 exams, from the notebook printout and [`results/early_vs_late_table.csv`](results/early_vs_late_table.csv):

| Fusion | QWK | Balanced acc | Macro-F1 | Macro AUROC | PI-RADS 3 recall | CNN passes | CNN ms/exam (this PC) | Deep dim |
|---|---|---|---|---|---|---|---|---|
| Late, deep only | 0.296 ± 0.013 | 0.440 ± 0.019 | 0.431 ± 0.013 | 0.634 ± 0.008 | 0.256 ± 0.057 | 6 | 56 | 3072 |
| Late + hand-crafted | 0.462 ± 0.018 | 0.503 ± 0.022 | 0.497 ± 0.017 | 0.700 ± 0.005 | 0.250 ± 0.054 | 6 | 56 | 3072 |
| Early, deep only | 0.198 ± 0.014 | 0.399 ± 0.013 | 0.389 ± 0.009 | 0.569 ± 0.009 | 0.256 ± 0.037 | 2 | 20 | 1024 |
| Early + hand-crafted | 0.454 ± 0.013 | 0.469 ± 0.011 | 0.471 ± 0.006 | 0.671 ± 0.004 | 0.196 ± 0.047 | 2 | 20 | 1024 |

Paired early − late differences printed in the notebook (15 seed–fold pairs; early better means the difference is positive):

| Comparison | Metric | Mean diff | SD | Early better in | Wilcoxon p | Bootstrap 95% CI | CI excludes 0 |
|---|---|---|---|---|---|---|---|
| Deep only | QWK | −0.0976 | 0.0841 | 2/15 | 0.001 | −0.194 to −0.017 | yes |
| Deep only | AUC | −0.0609 | 0.0297 | 0/15 | 0.000 | −0.107 to −0.018 | yes |
| + hand-crafted | QWK | −0.0069 | 0.0488 | 6/15 | 0.599 | −0.089 to +0.023 | no |
| + hand-crafted | AUC | −0.0254 | 0.0295 | 3/15 | 0.003 | −0.065 to +0.007 | no |

The notebook's timing cell printed 56 ms/exam (late) and 20 ms/exam (early), speed-up 2.84×. [`results/early_late_timing_box.json`](results/early_late_timing_box.json) records the machine that built the features: late 64 ms, early 20 ms, speedup 3.2. [`results/extract_early.log`](results/extract_early.log) records early features of shape (598, 1024) saved after 345 s, and a late-fusion recompute versus the cached features with max absolute difference 0.0038814544677734375.

## How to run

Open the executed notebook to read the tables and figures. Several cells load `results/picai_features.npz`, `results/picai_features_early.npz` and `results/thumbs.npz`. Those arrays are gitignored and are not in the repository, so Run All will stop without them.

To rebuild features, download PI-CAI folds 0 and 1, set `PICAI_DIR` to that folder (the default is `picai_data`), and run [`run_picai.py`](run_picai.py) and [`extract_early_fusion.py`](extract_early_fusion.py). That needs SimpleITK, `picai_prep`, `picai_baseline`, `report_guided_annotation` and the U-Net weights. Weights (`*.pt`) and arrays (`*.npz`) stay out of git.

Libraries for the notebook as written: Python, NumPy, pandas, scikit-learn, SciPy, matplotlib, seaborn, PyTorch, torchvision.

## Notes and limitations

- The AIIMS external test required by the assignment was not run, because that data was not available. Only public PI-CAI data was used. The notebook prints that the AIIMS folder was not found and that the external test was skipped.
- These PI-RADS labels are the convenience-sample scores shipped with `picai_labels`. The notebook quotes the dataset authors' warning that they should not be used to benchmark AI systems. This is a course exercise.
- 598 exams, folds 0 and 1 only, not the full PI-CAI training set. Features are frozen ImageNet 2D embeddings, not a 3D network trained on MRI. The hotspot is a U-Net maximum, not a radiologist contour.
- The teacher uses clinical values as privileged information. The notebook states that PICG2scoring was not run: no released weights, and it needs a GPU and a 7B-parameter model.
- The notebook's written Result section gives the distilled student as accuracy 0.653 ± 0.005 and QWK 0.448 ± 0.014. The printed table and [`results/p6_cv_results.csv`](results/p6_cv_results.csv) give 0.652 ± 0.005 and 0.446 ± 0.016. This README uses the printed table and the CSV.
- Not a diagnostic system.
