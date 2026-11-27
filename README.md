# Machine Learning and Deep Learning Portfolio

This repository collects machine-learning and deep-learning projects in Python, scikit-learn and PyTorch: classical classifiers on the Pima Indians Diabetes data, a fully worked backpropagation iteration, convolutional-network calculations, and applied computer vision for breast histopathology (BreakHis), diabetic-retinopathy grading (APTOS 2019 with an IDRiD external test), prostate MRI on the public PI-CAI dataset, and German traffic signs (GTSRB). The work was prepared as Machine Learning and Deep Learning coursework for the M.Tech Bioinformatics programme at MANIT Bhopal (November 2026). Each folder is a self-contained project with an executed Jupyter notebook (outputs saved) and, where a step was run offline, helper scripts and small metric files. Datasets and trained weights are not included.

**Author:** Md. Faizanur Rahman, M.Tech Bioinformatics, MANIT Bhopal.

## Results at a glance

Every figure below is taken from the folder README or a saved file under that folder's `results/`. Nothing here was re-run or rounded beyond those sources.

| Project | Dataset | Method | Headline metric |
|---|---|---|---|
| [01 Pima classifiers](01_Pima_Classifiers/) | KEEL Pima Indians Diabetes (768 samples, official 5-fold files) | KNN (k = 1, 3, 5, 7, 9), Gaussian Naive Bayes, entropy tree, CART, RBF SVM | Best AUC: RBF SVM **0.8259 ± 0.0226**. Best F1 and G-mean: Gaussian Naive Bayes **0.6322** and **0.7098**. |
| [01.01 All classical algorithms](01.01_Pima_All_Algorithms/) | KEEL Pima Indians Diabetes (768 samples, same official 5-fold files as 01) | 42 classifier settings from 9 families, plus soft voting and stacking | Best AUC: soft voting **0.8403 ± 0.0198**. 15 of 42 settings are within one SD of that AUC, including plain logistic regression (L2, C=1) at **0.8317 ± 0.0225**. |
| [02 Backpropagation](02_Backpropagation/) | Matt Mazur's 2–2–2 worked example (no external dataset) | One full iteration derived by hand and checked in NumPy | Forward-pass error **E_total = 0.298371109**, matching the article's printed digits. |
| [03 CNN theory](03_CNN_Theory/) | Worked problems; closing demo uses scikit-learn digits | Convolution, padding, stride, pooling, parameter and receptive-field calculations; small CNN demo | LeNet-5 C1 **28×28×6**, AlexNet conv1 **55×55×96**. Demo network: **1,898** parameters, digits test accuracy **0.9741**. |
| [04 BreakHis transfer learning](04_BreakHis_Transfer_Learning/) | BreakHis 200X, 2,013 images, patient-wise 5-fold CV | Frozen ImageNet ResNet-50, DenseNet-121 and EfficientNet-B0 plus logistic regression; short EfficientNet-B0 fine-tune on fold 1 | Best frozen model: DenseNet-121, accuracy **0.9036 ± 0.0286**, AUC **0.9443 ± 0.0394**. Fold-1 fine-tune: accuracy **0.9328**, AUC **0.9848**. |
| [05 Diabetic retinopathy grading](05_Diabetic_Retinopathy_SIH26038/) | APTOS 2019 (3,662 images) and IDRiD external test (516 images) | Ensemble of frozen ResNet-50, DenseNet-121 and EfficientNet-B0 plus logistic regression; Grad-CAM; short fine-tune | APTOS 5-fold out-of-fold ensemble **QWK 0.883**. Referable-DR at the APTOS threshold 0.532: sensitivity **0.900**, specificity **0.955**. Same threshold on IDRiD: sensitivity **0.808**, specificity **0.896** (screening target not met). |
| [06 Prostate MRI, PI-RADS](06_Prostate_MRI_A1_PIRADS/) | PI-CAI public training folds 0 and 1 (598 exams, 590 patients) | Logistic regression on 8 hand-crafted features; also frozen ResNet-18 features and a small teacher–student MLP | Best QWK: 8-feature logistic regression **0.497 ± 0.007** (accuracy 0.613 ± 0.012). The AIIMS external test was not run. |
| [07 Prostate MRI, lesion detection](07_Prostate_MRI_A2_Lesion_Detection/) | PI-CAI public training folds 0 and 1 (598 exams) | Pretrained PI-CAI U-Net, out-of-fold; patient score = max of the detection map | Pooled AUROC **0.795** (95% CI 0.758–0.828) for PI-RADS ≥ 3. Official picai_eval pooled score **0.6509** (AUROC 0.8284, AP 0.4733). The AIIMS external test was not run. |
| [08 Traffic-sign look-alikes](08_Traffic_Sign_Detection/) | GTSRB official test set (12,630 images, 43 classes) | Small 6-conv CNN (429,835 parameters): full image 32 px, ROI crop 48 px, ROI plus hard-negative mining | Test accuracy **0.9835 → 0.9882 → 0.9883** (209 → 149 → 148 errors). |

## Tech stack

Python, NumPy, pandas, matplotlib, seaborn, scikit-learn, SciPy, Pillow, PyArrow, PyTorch and torchvision. Notebooks open in Jupyter. Packages are listed in [`requirements.txt`](requirements.txt).

## Repository structure

Folder numbers follow the course practical sequence.

```
.
├── 01_Pima_Classifiers/                  # classical classifiers, 5-fold CV
├── 01.01_Pima_All_Algorithms/            # 42 classifiers on the same KEEL folds
├── 02_Backpropagation/                   # hand-worked backpropagation
├── 03_CNN_Theory/                        # convolution arithmetic and a small demo
├── 04_BreakHis_Transfer_Learning/        # patient-wise histopathology transfer learning
├── 05_Diabetic_Retinopathy_SIH26038/     # DR grading, external test, Grad-CAM
├── 06_Prostate_MRI_A1_PIRADS/            # PI-RADS grouping on public PI-CAI
├── 07_Prostate_MRI_A2_Lesion_Detection/  # lesion detection with the PI-CAI U-Net
├── 08_Traffic_Sign_Detection/            # GTSRB confusable classes
├── requirements.txt
├── LICENSE
└── README.md
```

Each project folder contains an executed `.ipynb`, a README with the same section order (objective, dataset, method, results, how to run, notes), and, where a step was run outside the notebook, a helper script plus small `results/` files (JSON, CSV or logs).

## How to run

The notebooks already contain their outputs. Reading them does not require the datasets.

```bash
git clone https://github.com/rehmanfaizan838-jpg/machine-learning-portfolio.git
cd machine-learning-portfolio
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

To reproduce a training or feature-extraction run, download the dataset from the source named in that folder's README and point the script's environment variable at your copy (`BREAKHIS_DIR`, `DR_DIR`, `PICAI_DIR`). `PICAI_DIR` defaults to `picai_data` next to the prostate-MRI scripts. Projects 02 and 03 need no download: open the notebook and Run All. Some helper scripts in the other folders still fall back to the absolute cache paths used in the original run (`/workspace/...`). Those caches, weights and arrays are not in this repository. The saved JSON and CSV files are enough to check the reported metrics.

## Datasets

Data is not redistributed here. Obtain each set from its official source and do not commit it. `data/`, `checkpoints/`, `*.pt`, `*.pth`, `*.h5`, `*.npz` and `*.npy` are listed in [`.gitignore`](.gitignore).

| Used in | Source |
|---|---|
| [01](01_Pima_Classifiers/) and [01.01](01.01_Pima_All_Algorithms/) | KEEL [pima-5-fold.zip](https://sci2s.ugr.es/keel/dataset/data/classification/pima-5-fold.zip) ([dataset index](https://sci2s.ugr.es/keel/datasets.php)). Practical 1.01 uses the same ten `.dat` files as Practical 1 |
| [02](02_Backpropagation/) | No dataset. Numerical example: Matt Mazur, [A Step by Step Backpropagation Example](https://mattmazur.com/2015/03/17/a-step-by-step-backpropagation-example/) |
| [03](03_CNN_Theory/) | No external dataset. The demo uses `sklearn.datasets.load_digits`, which ships with scikit-learn |
| [04](04_BreakHis_Transfer_Learning/) | [BreakHis](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/) (Spanhol et al., 2016) |
| [05](05_Diabetic_Retinopathy_SIH26038/) | [APTOS 2019](https://www.kaggle.com/competitions/aptos2019-blindness-detection) and [IDRiD](https://doi.org/10.3390/data3030025) (Porwal et al., 2018) |
| [06](06_Prostate_MRI_A1_PIRADS/) and [07](07_Prostate_MRI_A2_Lesion_Detection/) | PI-CAI public training images, folds 0 and 1: [Zenodo 6624726](https://zenodo.org/records/6624726). Labels: [picai_labels](https://github.com/DIAGNijmegen/picai_labels). Challenge: [pi-cai.grand-challenge.org](https://pi-cai.grand-challenge.org/). The study protocol is a different record, [Zenodo 6667655](https://zenodo.org/records/6667655) |
| [08](08_Traffic_Sign_Detection/) | GTSRB via [`torchvision.datasets.GTSRB`](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.GTSRB.html); project page now at [GermanTrafficSignBenchmarks](https://github.com/houbensebastian/GermanTrafficSignBenchmarks) |

The APTOS run used the public Hugging Face mirror [`bumbledeep/aptos`](https://huggingface.co/datasets/bumbledeep/aptos) (images resized to 224×224). The original Kaggle files are the canonical source; follow Kaggle's competition rules. IDRiD was read from the CC-BY-4.0 mirror [`amin-nejad/idrid-disease-grading`](https://huggingface.co/datasets/amin-nejad/idrid-disease-grading). These projects are coursework. They are not medical devices and are not for clinical use.

## Licence

Code in this repository is released under the MIT Licence. See [LICENSE](LICENSE). Copyright 2026 Md. Faizanur Rahman. Each dataset remains under its own terms.
