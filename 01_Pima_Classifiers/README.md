# Pima Indians Diabetes: Classical Classifiers

Five-fold comparison of KNN, Gaussian Naive Bayes, a C4.5-style entropy tree, CART and an RBF SVM on the official KEEL partitions of the Pima Indians Diabetes dataset.

Notebook: [`Pima_5FCV_Classifiers.ipynb`](Pima_5FCV_Classifiers.ipynb) (executed). Script: [`pima_5fcv.py`](pima_5fcv.py). Metrics: [`results/results_pima.json`](results/results_pima.json).

## Objective

Compare standard classifiers on the official KEEL 5-fold Pima files, without re-splitting, and report precision, recall, specificity, false-alarm rate, G-mean, F1 and AUC.

## Dataset

- **Source:** KEEL repository, [pima-5-fold.zip](https://sci2s.ugr.es/keel/dataset/data/classification/pima-5-fold.zip) (index: [KEEL datasets](https://sci2s.ugr.es/keel/datasets.php)). Link checked 27 Nov 2026 (HTTP 200).
- 768 samples, 8 numeric features, 268 `tested_positive` / 500 `tested_negative`.
- Official files `pima-5-Ntra.dat` / `pima-5-Ntst.dat` (N = 1…5) are used as given. The files are not in this repository.

## Method

- KNN with k = 1, 3, 5, 7, 9. Features are standardised on the training fold only.
- Gaussian Naive Bayes, with no scaling.
- Decision trees: `criterion="entropy"` (a scikit-learn CART tree with information gain, not Quinlan's C4.5) and `criterion="gini"`, both with `min_samples_leaf=2`.
- RBF SVM, `C=1`, `gamma="scale"`, standardised features. AUC uses `decision_function`.

Positive class = `tested_positive`. Metrics: precision, recall (TPR), TNR, FAR, G-mean, F1, AUC, plus pooled TP/FP/TN/FN.

## Results

Mean ± standard deviation over the 5 KEEL folds, from [`results/results_pima.json`](results/results_pima.json):

| Classifier | Precision | Recall | TNR | FAR | G-mean | F1 | AUC |
|---|---|---|---|---|---|---|---|
| KNN k=1 | 0.5907 ± 0.0276 | 0.5222 ± 0.0446 | 0.806 ± 0.0206 | 0.194 ± 0.0206 | 0.6479 ± 0.0277 | 0.5536 ± 0.0346 | 0.6641 ± 0.0217 |
| KNN k=3 | 0.6549 ± 0.0193 | 0.5706 ± 0.0525 | 0.838 ± 0.0248 | 0.162 ± 0.0248 | 0.6903 ± 0.0227 | 0.6083 ± 0.0273 | 0.7680 ± 0.0187 |
| KNN k=5 | 0.6557 ± 0.0185 | 0.5483 ± 0.0451 | 0.846 ± 0.0102 | 0.154 ± 0.0102 | 0.6804 ± 0.0263 | 0.5966 ± 0.0324 | 0.7751 ± 0.0127 |
| KNN k=7 | 0.6601 ± 0.0454 | 0.5519 ± 0.0848 | 0.850 ± 0.0141 | 0.150 ± 0.0141 | 0.6827 ± 0.0556 | 0.5997 ± 0.0693 | 0.7928 ± 0.0196 |
| KNN k=9 | 0.6612 ± 0.0357 | 0.5257 ± 0.0674 | 0.856 ± 0.0206 | 0.144 ± 0.0206 | 0.6690 ± 0.0420 | 0.5838 ± 0.0520 | 0.7943 ± 0.0187 |
| Naive Bayes | 0.6694 ± 0.0238 | **0.6008 ± 0.0342** | 0.840 ± 0.0228 | 0.160 ± 0.0228 | **0.7098 ± 0.0148** | **0.6322 ± 0.0177** | 0.8152 ± 0.0287 |
| C4.5 (entropy) | 0.5829 ± 0.0211 | 0.5631 ± 0.0695 | 0.782 ± 0.0387 | 0.218 ± 0.0387 | 0.6611 ± 0.0278 | 0.5697 ± 0.0334 | 0.6972 ± 0.0080 |
| CART (gini) | 0.5649 ± 0.0620 | 0.4816 ± 0.1084 | 0.804 ± 0.0314 | 0.196 ± 0.0314 | 0.6180 ± 0.0694 | 0.5166 ± 0.0847 | 0.6824 ± 0.0373 |
| SVM (RBF) | **0.7225 ± 0.0488** | 0.5406 ± 0.0574 | **0.888 ± 0.0264** | **0.112 ± 0.0264** | 0.6917 ± 0.0389 | 0.6168 ± 0.0496 | **0.8259 ± 0.0226** |

Pooled counts over all 768 samples: SVM TP=145, FP=56, TN=444, FN=123; Naive Bayes TP=161, FP=80, TN=420, FN=107.

The RBF SVM ranks patients best (AUC 0.8259) and raises the fewest false alarms (FAR 0.112), with recall 0.5406. Gaussian Naive Bayes has the highest recall (0.6008), F1 (0.6322) and G-mean (0.7098). The single trees are the weakest and the least stable.

## How to run

1. Download [pima-5-fold.zip](https://sci2s.ugr.es/keel/dataset/data/classification/pima-5-fold.zip) and extract the ten `.dat` files into `data/` next to the notebook. That directory is gitignored.
2. Open [`Pima_5FCV_Classifiers.ipynb`](Pima_5FCV_Classifiers.ipynb) and Run All (about 30 seconds), or run `python pima_5fcv.py` from this folder.

Libraries: Python, NumPy, pandas, scikit-learn, matplotlib, seaborn.

## Notes and limitations

- Zeros in some features are known missing values. They were left unchanged, so no imputed value is being treated as a measurement.
- The entropy tree is scikit-learn's CART implementation with `criterion="entropy"`. It is not Quinlan's C4.5 (no gain ratio, no C4.5 pruning).
- Folds are the official KEEL partitions. Metrics are mean ± standard deviation across those five folds, not a re-sampled estimate.
