# Pima Indians Diabetes: 42 Classical Classifiers

The same official KEEL 5-fold Pima split as [Practical 1](../01_Pima_Classifiers/README.md), with 42 classifier settings from 9 families, plus soft voting and stacking.

Notebook: [`Practical1.01_Pima_All_ML_Algorithms.ipynb`](Practical1.01_Pima_All_ML_Algorithms.ipynb) (executed). Metrics: [`results/comparison_table_p101.csv`](results/comparison_table_p101.csv), [`results/results_p101.json`](results/results_p101.json).

## Objective

Rank a broad set of scikit-learn classifiers on the KEEL Pima folds by AUC, and see whether a larger search beats the five model families in Practical 1 by a meaningful margin.

## Dataset

- **Same files as Practical 1.** KEEL [pima-5-fold.zip](https://sci2s.ugr.es/keel/dataset/data/classification/pima-5-fold.zip) (index: [KEEL datasets](https://sci2s.ugr.es/keel/datasets.php)). Download and placement are described in the [Practical 1 README](../01_Pima_Classifiers/README.md).
- 768 samples, 8 numeric features, 268 `tested_positive` / 500 `tested_negative`.
- Official files `pima-5-Ntra.dat` / `pima-5-Ntst.dat` (N = 1…5) are used as given. They are not in this repository.
- Put those ten `.dat` files in `data/` next to this notebook. The notebook reads `data/pima-5-Ntra.dat` and `data/pima-5-Ntst.dat`. That directory is gitignored.

## Method

- The 5 official KEEL train/test folds are used exactly as given. There is no re-split.
- 42 settings from 9 families: majority-class dummy; linear models (logistic regression, Ridge, Perceptron, SGD, LDA, QDA); naive Bayes (Gaussian, Bernoulli, Multinomial, Complement); distance models (KNN and nearest centroid); trees (CART, entropy, depth-limited CART); ensembles (bagging, random forest, extra trees, AdaBoost, gradient boosting, histogram gradient boosting, soft voting, stacking); SVM (linear, RBF, polynomial, sigmoid); an MLP; and a Gaussian process classifier.
- Every scaler sits inside a scikit-learn `Pipeline` and is fit on the training fold only. KNN, SVM, linear models, the MLP and the Gaussian process use `StandardScaler`. Multinomial and Complement naive Bayes use min-max scaling to [0, 1]. Bernoulli naive Bayes is standardised and then binarised at 0.
- `random_state = 42`. Models stay at library defaults except the four marked "(tuned)", which use an inner 5-fold CV on the training fold only, scored on AUC.
- Primary metric: AUC. Accuracy, precision, recall, TNR, FAR, G-mean and F1 are also mean ± standard deviation over the 5 folds.

## Results

Numbers below are copied from [`results/comparison_table_p101.csv`](results/comparison_table_p101.csv) and the notebook printout. The saved run used scikit-learn 1.9.1.

| Rank | Model | AUC | F1 | G-mean |
|---|---|---|---|---|
| 1 | Soft Voting (LR+GNB+RF+SVM+GB) | **0.8403 ± 0.0198** | **0.6417 ± 0.0266** | **0.7148 ± 0.0218** |
| 2 | Stacking (LR+KNN+GNB+RF+SVM -> LR) | 0.8387 ± 0.0200 | 0.6395 ± 0.0288 | 0.7115 ± 0.0241 |
| 3 | Gaussian Process (RBF kernel) | 0.8363 ± 0.0169 | 0.6397 ± 0.0306 | 0.7125 ± 0.0259 |
| 4 | LDA | 0.8326 ± 0.0237 | 0.6306 ± 0.0379 | 0.7045 ± 0.0312 |
| 5 | Logistic Regression (tuned C) | 0.8326 ± 0.0232 | 0.6293 ± 0.0403 | 0.7025 ± 0.0318 |
| 9 | Logistic Regression (L2, C=1) | 0.8317 ± 0.0225 | 0.6342 ± 0.0370 | 0.7077 ± 0.0293 |
| 14 | SVM (RBF) | 0.8259 ± 0.0226 | 0.6168 ± 0.0496 | 0.6917 ± 0.0389 |
| 19 | Gaussian NB | 0.8152 ± 0.0287 | 0.6322 ± 0.0177 | 0.7098 ± 0.0148 |

The full 42-row table, including accuracy, precision, recall, TNR, FAR, fit time and pooled counts, is in [`results/comparison_table_p101.csv`](results/comparison_table_p101.csv).

Soft voting has the highest AUC (0.8403 ± 0.0198) and the highest F1 (0.6417 ± 0.0266). The notebook's gap check uses a strict comparison: gap = AUC(best) − AUC(model), and "within 1 SD" means that gap is smaller than the best model's SD (0.0198). That check prints **15 of 42** models as within 1 SD. Plain logistic regression (L2, C=1) is one of them, at 0.8317 ± 0.0225, so it is a sensible default. AdaBoost prints a gap of 0.0198, equal to the printed SD, and the notebook marks it **no** under the strict rule.

Practical 1's best AUC was the RBF SVM at 0.8259 ± 0.0226, and its best F1 and G-mean were Gaussian naive Bayes at 0.6322 and 0.7098. Those two rows in this table match those figures. The notebook states that the nine Practical 1 models, re-run here, reproduce Practical 1's numbers, and that the soft-voting gain over that SVM is +0.0144, which is smaller than Practical 1's SD of 0.0226.

XGBoost, LightGBM and CatBoost were not installed for the saved run. The JSON records them as skipped.

## How to run

1. Download the KEEL archive linked above, or follow [Practical 1](../01_Pima_Classifiers/README.md), and extract the ten `.dat` files into `data/` in this folder.
2. Open [`Practical1.01_Pima_All_ML_Algorithms.ipynb`](Practical1.01_Pima_All_ML_Algorithms.ipynb) and Run All. The saved README timing is about 1 minute on the machine that produced the outputs, and about 1–3 minutes on an i5.

Libraries: Python, NumPy, pandas, matplotlib, scikit-learn. SciPy is used for the paired t-test. Optional, and not required to read the saved outputs: `xgboost`, `lightgbm`, `catboost`.

## Notes and limitations

- With 5 folds, 15 of the 42 settings sit within one SD of the leading AUC. The notebook treats that gap as not meaningful at this sample size. No setting is clearly best.
- A different scikit-learn version can move the random models (random forest, MLP and similar) in the 3rd or 4th decimal. Fit times will differ. The saved numbers are from scikit-learn 1.9.1.
- The inner tuning for the four "(tuned)" settings is nested inside each training fold. It is not a search on the test folds.
- This is a course comparison on a public tabular dataset, not a diagnostic model.
