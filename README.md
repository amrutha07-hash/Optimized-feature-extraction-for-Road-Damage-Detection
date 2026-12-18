# RoadDamage — ViT vs HOG vs LBP vs Fusion Comparison

Compares four feature-extraction approaches for classifying road
damage (RDD2022) into `D00` / `D10` / `D20` / `D40`, on exactly the
same dataset and splits, so the comparison is fair.

| Branch | Feature Extractor | Classifier |
|---|---|---|
| **ViT** | Vision Transformer (deep, global features) | ViT's own fine-tuned classification head |
| **HOG** | Histogram of Oriented Gradients (edges/shape) | MLP |
| **LBP** | Local Binary Patterns (texture) | MLP |
| **Fusion** | ViT + HOG + LBP concatenated | MLP |

> **On accuracy numbers:** this README and codebase does not, and
> cannot, tell you what accuracy/precision/recall each branch will
> get — that depends entirely on your data and training run. Run the
> pipeline below and `results/comparison.csv` will have the real,
> measured numbers.

---

## 1. Dataset Setup

Same as before — download RDD2022 manually (no Kaggle API token) and
extract into `dataset/raw`, so you end up with:
```
dataset/raw/RDD_SPLIT/train/images/*.jpg
dataset/raw/RDD_SPLIT/train/labels/*.txt   (YOLO format)
```

Then crop bounding boxes into the classification dataset:
```
python preprocess\crop_and_split.py
```
This populates `dataset\train`, `dataset\validation`, `dataset\test`
(70/15/15 split), shared by all four branches.

---

## 2. Full Workflow

Train each branch, evaluate it, then compare all trained/evaluated
branches at once.

```
# --- Branch 1: ViT (fine-tuned end-to-end) ---
python train_vit.py
python evaluate.py --model vit

# --- Branch 2: HOG features + MLP ---
python train_hog.py
python evaluate.py --model hog

# --- Branch 3: LBP features + MLP ---
python train_lbp.py
python evaluate.py --model lbp

# --- Branch 4: Fusion (ViT + HOG + LBP) + MLP ---
python train_fusion.py
python evaluate.py --model fusion

# --- Final comparison across all evaluated branches ---
python compare_models.py
```

**Important ordering note:** run `train_vit.py` *before*
`train_fusion.py`. The Fusion branch uses the ViT feature extractor
internally — if a fine-tuned `weights\vit_best_model.pth` already
exists, Fusion uses those (task-specific, stronger) features; if not,
it silently falls back to generic ImageNet-pretrained ViT features.

You don't have to run all four — `compare_models.py` only compares
whichever branches have both been trained *and* evaluated; it skips
(with a warning) any that are missing.

---

## 3. Single-image prediction (any branch)

```
python predict.py --model vit --image "C:\path\to\image.jpg"
python predict.py --model hog --image "C:\path\to\image.jpg"
python predict.py --model lbp --image "C:\path\to\image.jpg"
python predict.py --model fusion --image "C:\path\to\image.jpg"
```

Output shows the full probability breakdown across all classes, e.g.:
```
==================================================
Image             : C:\path\to\image.jpg
Model             : Fusion (ViT+HOG+LBP)
Predicted Class   : D40
Inference Time    : 187.32 ms

Probability Distribution:
  D00 → 2.1%
  D10 → 1.8%
  D20 → 1.9%
  D40 → 94.2%
==================================================
```

---

## 4. What each output means

- `results/<branch>/metrics.csv` — accuracy, precision, recall, F1,
  ROC-AUC, balanced accuracy, MCC, and average end-to-end inference
  time (ms), for that branch's test-set evaluation.
- `results/<branch>/results.csv` — every test image's true label,
  predicted label, and per-class probability.
- `graphs/<branch>/` — loss/accuracy curves (training), confusion
  matrix, ROC curve, PR curve, class distribution (test evaluation).
- `results/comparison.csv` — one row per branch, side-by-side.
- `graphs/comparison_bar_chart.png` — grouped bar chart: accuracy,
  precision, recall, F1 across all evaluated branches.
- `graphs/comparison_time_chart.png` — training time (minutes) and
  average inference time (ms) across all evaluated branches.

---

## 5. Why the same MLP for HOG, LBP, and Fusion

To keep the comparison scientifically fair, HOG, LBP, and Fusion all
use the *identical* MLP classifier architecture
(`models/mlp_classifier.py`, configured via `config.MLP_*`). This way,
any performance difference between HOG/LBP/Fusion reflects the
feature extractor, not a different classifier. ViT keeps its own
built-in classification head, since that's what makes it "ViT" as a
method (end-to-end fine-tuning, not just feature extraction).

---

## 6. Feature caching

Extracting HOG/LBP/ViT features from ~59k images is comparatively
slow (worst on CPU) — so the first time you train/evaluate each
branch, extracted features are cached to `features_cache\*.npz`. All
later runs load the cache instantly instead of re-extracting. If you
ever change `preprocess/crop_and_split.py`'s output (e.g. re-run it
after redownloading data), delete the relevant `.npz` files in
`features_cache\` first so features get recomputed from the new
images.

---

## 7. Key hyperparameters (all in `config/config.py`)

```python
EPOCHS = 5                 # ViT branch epochs
MLP_EPOCHS = 30             # HOG/LBP/Fusion branch epochs (MLP trains
                             # much faster per epoch since features are
                             # precomputed -- no image loading/augmentation)
MLP_HIDDEN_DIMS = (512, 128)
FEATURE_IMG_SIZE = 128       # HOG/LBP resize size
HOG_ORIENTATIONS = 9
LBP_RADIUS = 3
LBP_POINTS = 24
```

Adjust these directly in `config.py` if you want longer/shorter runs.
