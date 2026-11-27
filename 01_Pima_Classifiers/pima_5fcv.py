# Pima Diabetes (KEEL 5-fold CV) - KNN, Naive Bayes, C4.5, CART, SVM
# STEP ANCHORS: "READ, LOOP FOLDS, SCALE, FIT, PREDICT, COUNT, METRICS, AVERAGE"
#   1 READ      - parse KEEL .dat (skip '@' header lines, take rows after @data)
#   2 LOOP      - for fold 1..5: train = tra.dat, test = tst.dat (never re-split)
#   3 SCALE     - StandardScaler fitted on the TRAIN fold only (KNN, SVM)
#   4 FIT       - train each classifier
#   5 PREDICT   - labels + scores (predict_proba / decision_function) for AUC
#   6 COUNT     - TP, FP, TN, FN (positive = tested_positive)
#   7 METRICS   - precision, recall, TNR, FAR, G-mean, F1, AUC
#   8 AVERAGE   - mean +- std over 5 folds
import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, roc_auc_score

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

def read_keel(path):                                   # STEP 1 READ
    X, y, in_data = [], [], False
    for line in open(path):
        line = line.strip()
        if line.lower().startswith("@data"):
            in_data = True
        elif in_data and line:
            v = [s.strip() for s in line.split(",")]
            X.append([float(a) for a in v[:-1]])
            y.append(1 if v[-1] == "tested_positive" else 0)
    return np.array(X), np.array(y)

models = {f"KNN k={k}": lambda k=k: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
          for k in [1, 3, 5, 7, 9]}
models["Naive Bayes"] = lambda: GaussianNB()
models["C4.5 (entropy)"] = lambda: DecisionTreeClassifier(criterion="entropy", min_samples_leaf=2, random_state=42)
models["CART (gini)"] = lambda: DecisionTreeClassifier(criterion="gini", min_samples_leaf=2, random_state=42)
models["SVM (RBF)"] = lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1, gamma="scale"))

names = ["Precision", "Recall", "TNR", "FAR", "G-mean", "F1", "AUC"]
for name, make in models.items():
    rows, pooled = [], np.zeros(4, int)
    for f in range(1, 6):                              # STEP 2 LOOP FOLDS
        X_tr, y_tr = read_keel(f"{DATA}/pima-5-{f}tra.dat")
        X_te, y_te = read_keel(f"{DATA}/pima-5-{f}tst.dat")
        model = make().fit(X_tr, y_tr)                 # STEP 3 SCALE + STEP 4 FIT (scaler inside pipeline)
        pred = model.predict(X_te)                     # STEP 5 PREDICT
        score = (model.predict_proba(X_te)[:, 1] if hasattr(model, "predict_proba")
                 else model.decision_function(X_te))
        tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()   # STEP 6 COUNT
        pooled += [tp, fp, tn, fn]
        prec = tp / (tp + fp) if tp + fp else 0.0      # STEP 7 METRICS
        rec = tp / (tp + fn)
        tnr = tn / (tn + fp)
        far = fp / (fp + tn)
        gmean = np.sqrt(rec * tnr)
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append([prec, rec, tnr, far, gmean, f1, roc_auc_score(y_te, score)])
    m, s = np.mean(rows, axis=0), np.std(rows, axis=0)  # STEP 8 AVERAGE
    print(f"\n== {name} ==  pooled TP={pooled[0]} FP={pooled[1]} TN={pooled[2]} FN={pooled[3]}")
    print("   " + "  ".join(f"{n}={a:.4f}+-{b:.4f}" for n, a, b in zip(names, m, s)))
