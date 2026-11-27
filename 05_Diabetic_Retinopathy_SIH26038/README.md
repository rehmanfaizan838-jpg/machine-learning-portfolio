# Diabetic Retinopathy Severity Grading

Five-class ICDR grading (0–4) and referable-DR screening (grade ≥ 2) on APTOS 2019, with an external test on IDRiD, Grad-CAM explanations, and a short EfficientNet-B0 fine-tune. The write-up is framed around Smart India Hackathon 2026 problem statement 26038 (explainable DR screening), verified on [sih.gov.in/sih2026PS](https://www.sih.gov.in/sih2026PS) (checked 27 Nov 2026, HTTP 200).

Notebook: [`Practical5_Diabetic_Retinopathy_SIH26038.ipynb`](Practical5_Diabetic_Retinopathy_SIH26038.ipynb) (executed). Scripts: [`extract_features.py`](extract_features.py), [`finetune_effb0.py`](finetune_effb0.py). Metrics: [`results/extract.log`](results/extract.log), [`results/finetune.log`](results/finetune.log), [`results/finetune_effb0_fold1.json`](results/finetune_effb0_fold1.json).

## Objective

Grade diabetic retinopathy from 0 to 4, screen for referable disease (grade ≥ 2) against a fixed sensitivity and specificity target, and check whether a threshold chosen on APTOS still holds on IDRiD.

## Dataset

- **APTOS 2019 Blindness Detection** (development set). [Kaggle competition](https://www.kaggle.com/competitions/aptos2019-blindness-detection) (checked 27 Nov 2026, HTTP 200). The run used the public Hugging Face mirror [`bumbledeep/aptos`](https://huggingface.co/datasets/bumbledeep/aptos) (HTTP 200): all **3,662** labelled training images, resized to 224×224. Class counts: 0=1,805; 1=370; 2=999; 3=193; 4=295. Follow Kaggle's rules if you use the original files. The Kaggle release is the canonical source.
- **IDRiD, Disease Grading** (external test only; never used for training or for choosing the threshold). Porwal et al., *Data* 2018, 3(3):25, [doi:10.3390/data3030025](https://doi.org/10.3390/data3030025). Mirror used: [`amin-nejad/idrid-disease-grading`](https://huggingface.co/datasets/amin-nejad/idrid-disease-grading) (HTTP 200, CC-BY-4.0). **516** images (413+103), grades 0=168; 1=25; 2=168; 3=93; 4=62.
- Images are not in this repository. Counts above match [`results/extract.log`](results/extract.log).

Parts of the hackathon statement covered here: 0–4 grading, referable-DR sensitivity and specificity, Grad-CAM, and a calibration check. Image quality is inspected. There are no gradeability labels, so no gradeability accuracy is claimed. Lesion segmentation and a Simulink workflow were not implemented.

## Method

- Frozen ImageNet features: ResNet-50, DenseNet-121, EfficientNet-B0, with horizontal-flip test-time augmentation, then `StandardScaler` and logistic regression (`C=0.05`, `class_weight="balanced"`).
- 5-fold stratified CV on APTOS (image-level; no patient IDs are available). The ensemble is the mean of the three probability vectors.
- Referable-DR score = P(grade ≥ 2). The threshold is the first APTOS out-of-fold threshold at which sensitivity reaches 90%. That threshold is then frozen and applied to IDRiD.
- Fine-tune: EfficientNet-B0, last blocks unfrozen, 4 epochs, APTOS fold 1 only.
- Grad-CAM on frozen DenseNet-121 plus the logistic head.
- Metrics: quadratic weighted kappa (QWK), accuracy, macro one-vs-rest AUROC, per-class recall, referable AUROC / sensitivity / specificity, and expected calibration error (ECE).

## Results

All figures below are from the run printed in the notebook (25 Nov 2026), except the fine-tune QWK, accuracy and IDRiD QWK, which are also in [`results/finetune.log`](results/finetune.log) and [`results/finetune_effb0_fold1.json`](results/finetune_effb0_fold1.json).

**APTOS 2019, 5-fold out-of-fold (3,662 images):**

| Model | QWK | Acc | Macro AUROC | Rec0 | Rec1 | Rec2 | Rec3 | Rec4 | Ref. AUROC | Ref. sens@0.5 | Ref. spec@0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ResNet-50 | 0.840 | 0.783 | 0.902 | 0.972 | 0.592 | 0.697 | 0.358 | 0.434 | 0.970 | 0.895 | 0.939 |
| DenseNet-121 | 0.868 | 0.798 | 0.930 | 0.968 | 0.635 | 0.690 | 0.497 | 0.529 | 0.979 | 0.897 | 0.945 |
| EfficientNet-B0 | 0.841 | 0.776 | 0.915 | 0.967 | 0.627 | 0.666 | 0.352 | 0.447 | 0.976 | 0.881 | 0.940 |
| **Ensemble (mean of 3)** | **0.883** | **0.824** | **0.939** | 0.981 | 0.659 | 0.765 | 0.446 | 0.515 | **0.984** | 0.908 | 0.952 |

Threshold on P(grade ≥ 2) = **0.532** (first APTOS out-of-fold threshold with sensitivity ≥ 90%). Printed output: sensitivity **0.900**, specificity **0.955** (TP 1,339, FP 97, TN 2,078, FN 148). The notebook's written Result section rounds the same counts as 0.901 / 0.955. The screening target used in the notebook (sensitivity > 0.90 and specificity > 0.85) is **met** on APTOS out-of-fold scores. The headline reported here is the printed 0.900 / 0.955, not the rounded 0.901.

**IDRiD external (516 images), ensemble, same frozen threshold:**

| QWK | Acc | Macro AUROC | Rec0 | Rec1 | Rec2 | Rec3 | Rec4 | Ref. AUROC | Sens@0.532 | Spec@0.532 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.691 | 0.512 | 0.793 | 0.887 | 0.04 | 0.185 | 0.839 | 0.081 | 0.935 | **0.808** | **0.896** |

Counts at the frozen threshold: TP 261, FP 20, TN 173, FN 62. The same screening target is **not met** on IDRiD (sensitivity 0.808 < 0.90). Mild (grade 1) recall collapses to 0.04.

**Calibration:** ECE 0.022 on APTOS versus 0.150 on IDRiD (over-confident on the new domain).

**Fine-tune, EfficientNet-B0, 4 epochs, APTOS fold 1 only (2.5 minutes on CPU, from [`results/finetune.log`](results/finetune.log)):**

| Setting | QWK | Acc | Macro AUROC | Mild recall | Ref. sens@0.5 | Ref. spec@0.5 |
|---|---|---|---|---|---|---|
| Frozen + LR, fold 1 | 0.865 | 0.786 | 0.920 | 0.581 | 0.906 | 0.940 |
| Fine-tuned 4 ep, fold 1 | **0.900** | **0.827** | **0.947** | **0.770** | 0.889 | 0.961 |
| Frozen, all-APTOS → IDRiD | 0.535 | 0.390 | 0.759 | 0.320 | 0.889 | 0.637 |
| Fine-tuned fold-1 train → IDRiD | 0.711 | 0.405 | 0.802 | 0.760 | 0.675 | 0.984 |

Saved scalars for the fine-tuned fold-1 model: QWK 0.9001777305881267, accuracy 0.8267394270122783, IDRiD QWK 0.7112629991055814. The table uses the notebook's three-decimal rounding of those values (0.900, 0.827, 0.711). Fine-tuning raised fold-1 QWK and mild recall, and raised IDRiD QWK from 0.535 to 0.711, but IDRiD accuracy stayed low and referable sensitivity at 0.5 fell from 0.889 to 0.675. That fine-tune is one fold only.

## How to run

Open the executed notebook to see tables, ROC plots and Grad-CAM. To re-extract features, download APTOS and IDRiD, set `DR_DIR` to the folder the extract script expects (parquet files), and delete `results/features_dr.npz` if you want a fresh cache. That cache is gitignored. It is about 30 MB and was left out on purpose. [`extract_features.py`](extract_features.py) also needs SciPy and PyArrow, which are listed in the root [`requirements.txt`](../requirements.txt).

[`finetune_effb0.py`](finetune_effb0.py) reads `/workspace/dr_data/crops224.npz` from the original run. That array is not in the repository.

Libraries: Python, NumPy, pandas, scikit-learn, matplotlib, seaborn, SciPy, Pillow, PyArrow, PyTorch, torchvision.

## Notes and limitations

- The screening target is met on APTOS out-of-fold scores (sensitivity 0.900, specificity 0.955 at threshold 0.532) and is not met on the IDRiD external test (sensitivity 0.808, specificity 0.896 at the same threshold).
- APTOS was used at 224 px from a Hugging Face mirror, not at the original Kaggle resolution.
- No patient IDs are available, so the APTOS split is image-level.
- ECE rises from 0.022 on APTOS to 0.150 on IDRiD.
- Lesion segmentation and the Simulink part of the hackathon statement were not built.
- This is a course exercise, not a clinical tool. A threshold that meets a screening target on one camera can miss it on another.
