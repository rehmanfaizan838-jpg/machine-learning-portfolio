# Traffic-Sign Look-Alike Classes (GTSRB)

Second-stage classification of German traffic signs, aimed at reducing confusion between look-alike classes (speed limits, and visually similar warning signs). A box detector is not trained. The official GTSRB region-of-interest annotation stands in for a detector crop. No mAP is reported.

Notebook: [`Practical8_Traffic_Sign_Confusable_Classes.ipynb`](Practical8_Traffic_Sign_Confusable_Classes.ipynb) (executed). Training: [`train_gtsrb.py`](train_gtsrb.py). Sample helper: [`make_samples.py`](make_samples.py). Metrics: [`results/A_full32_baseline.json`](results/A_full32_baseline.json), [`results/B_roi48.json`](results/B_roi48.json), [`results/C_roi48_hnm.json`](results/C_roi48_hnm.json), [`results/train.log`](results/train.log).

## Objective

Measure whether a tight official crop, and then hard-negative mining, reduces confusions among look-alike traffic-sign classes on the official GTSRB test set.

## Dataset

- **GTSRB** (German Traffic Sign Recognition Benchmark). Stallkamp et al., *Neural Networks* 32 (2012) 323–332.
- Downloaded in the original run with `torchvision.datasets.GTSRB` ([docs](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.GTSRB.html), checked 27 Nov 2026, HTTP 200). The historical INI project page `benchmark.ini.rub.de` now redirects to [github.com/houbensebastian/GermanTrafficSignBenchmarks](https://github.com/houbensebastian/GermanTrafficSignBenchmarks) (HTTP 200).
- Counts from the downloaded files: **26,640** training images, 43 classes, **888 tracks**; official test set **12,630** images. A track is about 30 frames of the same physical sign.
- Two inputs: `full32` (whole image resized to 32×32) and `roi48` (official ROI crop resized to 48×48). Raw images are not in this repository.
- The training script reads cached arrays from `/workspace/gtsrb_data/cache`. Those arrays are gitignored and are not in the repository.

Validation was split by track (`GroupShuffleSplit`, `test_size=0.1`, `random_state=0`) so frames of the same physical sign do not fall on both sides. No horizontal flips (a flip changes a sign's meaning).

## Method

One small 6-conv CNN, **429,835 parameters**, 8 epochs, AdamW with a one-cycle learning rate, label smoothing 0.05, seed 0 (one run per model):

- **A** — baseline on `full32`.
- **B** — the same network on `roi48`.
- **C** — B plus hard-negative mining. From epoch 2, training samples in the 8 most confused training pairs are drawn with weight 3, and misclassified training images with weight 5. Mining uses training data only.

## Results

Official 12,630-image test set. Accuracy, parameter count and batch-1 CPU throughput are in the JSON files. Macro-F1 and error counts are the notebook printout (accuracy there matches the JSON to four decimals: 0.9834520981789391, 0.988202692003167, 0.9882818685669041).

| Model | Accuracy | Macro-F1 | Errors | Params | Training-time CPU crops/s (batch 1) |
|---|---|---|---|---|---|
| A: full image 32 px | 0.9835 | 0.9693 | 209 | 429,835 | 1,602.6 |
| B: ROI crop 48 px | 0.9882 | **0.9852** | 149 | 429,835 | 1,144.8 |
| C: ROI 48 px + HNM | **0.9883** | 0.9811 | **148** | 429,835 | 1,037.7 |

- The tight crop cut errors from 209 to 149 and raised macro-F1 from 0.9693 to 0.9852.
- B and C differ by one test error (149 versus 148). With a single seed that difference is within run-to-run noise.
- Speed-limit family (classes 0–8) errors: **46 (A) → 51 (B) → 38 (C)**. The crop alone did not reduce speed-limit confusion. Hard-negative mining did (the notebook states about −17% against A and −25% against B).
- The baseline's worst pairs in the notebook discussion are Pedestrians → Ice/snow (30), Keep right → Roundabout (22), Bumpy road → Road work (22) and Speed 120 → Speed 60 (22). The ROI crop removes most of those, and new pairs appear (for example Speed 120 → Speed 80). In model C, Pedestrians → Right-of-way returns, which is why Pedestrians F1 is 0.788 for C against 1.000 for B (baseline Pedestrians F1 0.667).
- A 645-image sample re-checked in the notebook: A accuracy 0.9752, C accuracy 0.9767. Live frames-per-second in that cell depends on the machine. The JSON figures above are from training time.

## How to run

Open the executed notebook to see the tables. Retraining needs the official GTSRB download (via `torchvision.datasets.GTSRB`) cached as the `full32` / `roi48` arrays [`train_gtsrb.py`](train_gtsrb.py) expects, then `python train_gtsrb.py` from this folder. Weights (`.pt`) and probability arrays (`.npy`) are gitignored and were left out on purpose. The saved JSON files are enough to confirm accuracy, parameter count and the training-time throughput.

Libraries: Python, NumPy, pandas, scikit-learn, matplotlib, seaborn, PyTorch, torchvision.

## Notes and limitations

- No detector was trained, and no mAP is reported. The ROI is the dataset annotation, not a predicted box. Detector errors would add to the errors above.
- One seed per model. The one-error gap between B and C (0.9882 versus 0.9883) is not a stable ranking.
- Hard-negative mining reduced speed-limit-family errors (51 → 38) and lowered macro-F1 relative to the crop alone (0.9852 → 0.9811), including the Pedestrians F1 drop from 1.000 to 0.788.
- Horizontal flips are omitted because they change the class of directional signs.
