# BreakHis Transfer Learning: Benign vs Malignant

Patient-wise classification of breast histopathology images as benign or malignant, using frozen ImageNet CNNs plus a linear head, and a short EfficientNet-B0 fine-tune.

Notebook: [`Practical4_BreakHis_Transfer_Learning.ipynb`](Practical4_BreakHis_Transfer_Learning.ipynb) (executed). Feature script: [`extract_features.py`](extract_features.py). Metrics: [`results/frozen_summary.csv`](results/frozen_summary.csv), [`results/frozen_per_fold.csv`](results/frozen_per_fold.csv), [`results/finetune_effb0_fold1.json`](results/finetune_effb0_fold1.json).

## Objective

Separate benign from malignant BreakHis images at 200X magnification without leaking a patient's images across train and test, and compare three frozen ImageNet backbones plus one short fine-tune.

## Dataset

- **BreakHis** (Spanhol et al., IEEE TBME 2016). Official page: <https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/> (checked 27 Nov 2026, HTTP 200).
- Full set: 7,909 images from 82 patients, four magnifications. **This project uses 200X only: 2,013 images (623 benign, 1,390 malignant).**
- Patient ID is taken from the file name. The 200X folders contain 81 distinct IDs. ID `14-13412` appears in both ductal and lobular carcinoma folders (64 malignant images) and is kept in one fold so those images are not split.
- Images are not in this repository. Download BreakHis from the official page. The feature script reads `BREAKHIS_DIR`, or `/workspace/breakhis_data/BreaKHis_v1` if that variable is unset.

## Method

- Backbones: ResNet-50 (2,048-D), DenseNet-121 (1,024-D), EfficientNet-B0 (1,280-D), ImageNet-pretrained, frozen.
- Head: logistic regression with `class_weight="balanced"` on standardised features.
- Split: patient-wise 5-fold cross-validation (`StratifiedGroupKFold`).
- Short fine-tune: EfficientNet-B0, last MBConv blocks unfrozen, AdamW learning rate 3e-4, 4 epochs, fold 1 only. Frozen layers stay in eval mode so their BatchNorm statistics do not update.

Positive class = malignant. Metrics: accuracy, precision, recall, specificity, F1, AUC, and patient-level accuracy (Spanhol protocol).

## Results

Frozen features, mean ± standard deviation over 5 patient-wise folds ([`results/frozen_summary.csv`](results/frozen_summary.csv)):

| Model | Accuracy | Precision | Recall | Specificity | F1 | AUC | Patient-level acc. |
|---|---|---|---|---|---|---|---|
| ResNet-50 | 0.8787 ± 0.0424 | 0.9127 ± 0.0338 | 0.9136 ± 0.0672 | 0.7987 ± 0.0979 | 0.9116 ± 0.0334 | 0.9341 ± 0.0334 | 0.8800 ± 0.0464 |
| **DenseNet-121** | **0.9036 ± 0.0286** | 0.9231 ± 0.0338 | 0.9411 ± 0.0539 | 0.8179 ± 0.0977 | **0.9306 ± 0.0217** | **0.9443 ± 0.0394** | **0.8979 ± 0.0375** |
| EfficientNet-B0 | 0.8752 ± 0.0269 | 0.9109 ± 0.0521 | 0.9136 ± 0.0548 | 0.7866 ± 0.1464 | 0.9100 ± 0.0190 | 0.9386 ± 0.0333 | 0.8764 ± 0.0226 |

DenseNet-121 pooled confusion (all 2,013 images): TP=1308, FP=112, TN=511, FN=82. Pooled accuracy 0.9036, precision 0.9211, recall 0.9410, specificity 0.8202, F1 0.9310.

EfficientNet-B0 on **fold 1 only** (same test patients). Fine-tune metrics are from [`results/finetune_effb0_fold1.json`](results/finetune_effb0_fold1.json); the frozen row is the fold-1 line of [`results/frozen_per_fold.csv`](results/frozen_per_fold.csv):

| | Accuracy | Precision | Recall | Specificity | F1 | AUC | Patient-level acc. |
|---|---|---|---|---|---|---|---|
| Frozen + LR | 0.9005 | 0.9836 | 0.8696 | 0.9683 | 0.9231 | 0.9582 | 0.8786 |
| Fine-tuned (4 epochs) | **0.9328** | 0.9844 | **0.9167** | 0.9683 | **0.9493** | **0.9848** | **0.9301** |

Fine-tuned confusion: TN=122, FP=4, FN=23, TP=253. This is one fold, not a 5-fold estimate. The saved log records about 42–45 seconds per epoch (epoch seconds 45, 42, 43, 43).

Against published patient-level 200X figures cited in the notebook (checked from the papers on 24 Nov 2026): frozen DenseNet-121 (patient-level accuracy 0.8979, reported there as 89.8%) is above Spanhol 2016 PFTAS+SVM (85.1 ± 3.1%) and AlexNet (84.6%), and below fully trained or augmented models (Gour et al. ResHist+Aug 92.52%, Han et al. CSDCNN 96.5 ± 2.1%). Specificity (about 0.79–0.82) is the weak point of the frozen models.

## How to run

The notebook shows the saved outputs without the images. To re-extract features or fine-tune, download BreakHis, set `BREAKHIS_DIR` to the extracted `BreaKHis_v1` folder, and remove `results/features_200X.npz` if you want a fresh cache. That cache is gitignored and is not in the repository. Feature extraction is a CPU pass over 2,013 images.

Libraries: Python, NumPy, pandas, scikit-learn, matplotlib, seaborn, Pillow, PyTorch, torchvision.

## Notes and limitations

- The split is patient-wise. Image-level random splits on BreakHis leak near-duplicate tiles from the same patient and are not comparable to these numbers.
- Specificity of the frozen models stays near 0.79–0.82, so benign images are the harder class.
- The fine-tune is fold 1 only (4 epochs). Its accuracy 0.9328 and AUC 0.9848 are not 5-fold means.
- Published comparisons use different training regimes (full training, augmentation, or, in one cited case, an image-level split). They are context, not a matched benchmark.
- This is a course exercise on a public research dataset, not a diagnostic system.
