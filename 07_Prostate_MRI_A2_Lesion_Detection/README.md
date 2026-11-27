# Prostate MRI: lesion present or not (Practical 7)

Patient-level detection of a suspicious lesion on public PI-CAI prostate MRI, using the pretrained PI-CAI baseline U-Net without retraining. An AIIMS external-test cell is in the notebook and was not run.

Notebook: [`Practical7_Prostate_MRI_Lesion_Detection.ipynb`](Practical7_Prostate_MRI_Lesion_Detection.ipynb) (executed). Scripts: [`run_picai.py`](run_picai.py), [`picai_pipeline.py`](picai_pipeline.py). Metrics: [`results/threshold.json`](results/threshold.json), [`results/picai_eval_fold0.json`](results/picai_eval_fold0.json), [`results/picai_eval_fold1.json`](results/picai_eval_fold1.json), [`results/picai_eval_pooled.json`](results/picai_eval_pooled.json), [`results/picai_cases.csv`](results/picai_cases.csv), [`results/picai_slices.csv`](results/picai_slices.csv).

## Objective

Decide whether a lesion is present in one exam (T2W, high-b DWI, ADC), report a score, and evaluate that score on PI-CAI without using any external test set for training or for choosing the threshold.

## Dataset

- **Images used:** PI-CAI public training and development set, folds 0 and 1. [Zenodo 6624726](https://zenodo.org/records/6624726) (DOI [10.5281/zenodo.6624726](https://doi.org/10.5281/zenodo.6624726)), the record named in the notebook. Challenge page: [pi-cai.grand-challenge.org](https://pi-cai.grand-challenge.org/). Zenodo [6667655](https://zenodo.org/records/6667655) is the PI-CAI study protocol, not the image archive.
- **Labels:** [`picai_labels`](https://github.com/DIAGNijmegen/picai_labels). Main label (Rule A′ in the notebook): 1 if the highest lesion PI-RADS is ≥ 3, else 0. Secondary reference: `case_csPCa` (ISUP ≥ 2).
- Printed cohort: **598 exams** (fold 0: 300, fold 1: 298). PI-RADS ≥ 3: 348. PI-RADS 1–2: 250. csPCa-positive: 164. Printed PI-RADS counts: 1 = 49, 2 = 201, 3 = 56, 4 = 128, 5 = 164.
- Cross-check printed in the notebook: 0 exams with csPCa and PI-RADS 1–2; 0 csPCa-positive exams without expert delineation voxels; 0 delineation-positive exams with csPCa NO. Of the 348 PI-RADS ≥ 3 exams, 184 are csPCa-negative and 164 are csPCa-positive.
- Images and U-Net probability arrays (`*.npz`, `*.pt`) are not in this repository. Case-level scores are in [`results/picai_cases.csv`](results/picai_cases.csv).

The notebook's AIIMS section describes a separate external test. That test was not run. No AIIMS images were used.

## Method

- Model: the published semi-supervised PI-CAI U-Net (`unet_F0.pt` … `unet_F4.pt` from [picai_unet_semi_supervised_gc_algorithm](https://github.com/DIAGNijmegen/picai_unet_semi_supervised_gc_algorithm)). Weights are not in this repository.
- Each case is scored only by the fold model that held that fold out. Input preprocessing is the official `picai_prep` crop (20 × 256 × 256 at 3.0 × 0.5 × 0.5 mm) with per-channel z-score.
- Patient score = maximum of the detection map from `extract_lesion_candidates`.
- Thresholds for the fold tables are Youden's J on the other fold. The threshold saved for a future external test is Youden's J on all 598 out-of-fold PI-CAI scores.
- Official lesion-level metrics use `picai_eval` (version string `1.4.x` in the JSON): a candidate hits a lesion if IoU ≥ 0.1. PI-CAI score = (AUROC + AP) / 2.
- Slice task: among patients with an expert csPCa delineation, lesion slices versus gland slices. Slice score is the maximum likelihood in the slice, or inside the gland mask.

## Results

Patient-level numbers are the notebook table printed with 3 decimals. Counts and the threshold come from that print and from [`results/threshold.json`](results/threshold.json).

**Lesion present (PI-RADS ≥ 3), score = detection-map maximum:**

| Test fold | n | Positives | AUROC | 95% CI | Threshold from the other fold | Sens | Spec | PPV | NPV | TP | FP | TN | FN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 300 | 180 | 0.787 | 0.734–0.835 | 0.155 | 0.761 | 0.658 | 0.770 | 0.648 | 137 | 41 | 79 | 43 |
| 1 | 298 | 168 | 0.803 | 0.752–0.850 | 0.210 | 0.613 | 0.838 | 0.831 | 0.626 | 103 | 21 | 109 | 65 |
| Pooled | 598 | 348 | 0.795 | 0.758–0.828 | — | — | — | — | — | — | — | — | — |

**Same score against biopsy csPCa:**

| Test fold | n | Positives | AUROC | 95% CI | Threshold from the other fold | Sens | Spec | PPV | NPV | TP | FP | TN | FN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 300 | 87 | 0.812 | 0.754–0.866 | 0.190 | 0.839 | 0.559 | 0.437 | 0.895 | 73 | 94 | 119 | 14 |
| 1 | 298 | 77 | 0.850 | 0.800–0.894 | 0.357 | 0.649 | 0.855 | 0.610 | 0.875 | 50 | 32 | 189 | 27 |
| Pooled | 598 | 164 | 0.828 | 0.789–0.866 | — | — | — | — | — | — | — | — | — |

The notebook prints the threshold frozen on all 598 PI-CAI scores as **0.2909**. [`results/threshold.json`](results/threshold.json) stores `0.2908543348312378`.

**Official `picai_eval` against expert csPCa delineations** (notebook printout; the JSON holds the unrounded AUROC and AP):

| Split | Cases | csPCa lesions | AUROC | AP | PI-CAI score |
|---|---|---|---|---|---|
| Fold 0 | 300 | 91 | 0.8115 | 0.4689 | 0.6402 |
| Fold 1 | 298 | 83 | 0.8496 | 0.4878 | 0.6687 |
| Pooled | 598 | 174 | 0.8284 | 0.4733 | 0.6509 |

JSON values for the pooled file: AUROC 0.8284253119028886, AP 0.4733233990149014, `num_cases` 598, `num_lesions` 174. The notebook's written Result section rounds the pooled score to 0.651. The printed table, which this README uses, is 0.6509.

**Slice-level** (printed): 164 patients, 1,000 lesion slices and 1,447 normal slices. Whole-slice maximum AUROC 0.845 (95% CI 0.829–0.861). In-gland maximum AUROC 0.863 (95% CI 0.848–0.877). The notebook states that this CI is optimistic because slices from one patient are correlated.

## How to run

Open the executed notebook to read the tables. The patient-level metrics can be recomputed from [`results/picai_cases.csv`](results/picai_cases.csv). The thumbnail cell loads `results/thumbs.npz`, which is gitignored and is not in the repository.

[`run_picai.py`](run_picai.py) reads images from `PICAI_DIR` (default `picai_data`). Re-running the U-Net needs the PI-CAI fold archives, SimpleITK, `picai_prep`, `picai_baseline`, `report_guided_annotation` and the fold weights. Those weights are not committed.

Libraries for the notebook as written: Python, NumPy, pandas, scikit-learn, matplotlib, seaborn.

## Notes and limitations

- The AIIMS external test required by the assignment was not run, because that data was not available. Only public PI-CAI data was used. The notebook prints that the AIIMS folder was not found and that the external test was skipped. No sensitivity or specificity on AIIMS is reported.
- The 0.2909 threshold was fit on the same 598 PI-CAI scores. The notebook's confusion-matrix figure says so. Fold operating points use the other fold's threshold (0.155 and 0.210) and are not the same operating point.
- Evaluation is on folds 0 and 1 only (598 of the public training cases), in the 3 × 0.5 × 0.5 mm crop, not at the original resolution used in the official challenge.
- Each PI-CAI case is scored by one held-out fold model. The unrun AIIMS cell would ensemble all five models, so the notebook warns that the score distribution could shift relative to this threshold.
- The U-Net was trained for csPCa, not for PI-RADS ≥ 3. Pooled AUROC is 0.828 on csPCa and 0.795 on PI-RADS ≥ 3.
- Not a diagnostic system.
