# KidneyXAI-Radiomics-SHAP

An **Explainable AI (XAI)** framework for automated kidney disease diagnosis from CT imaging.  
The system classifies CT scans into four categories — **Normal**, **Cyst**, **Stone**, **Tumor** — using hand-crafted radiomic features and tree-based machine-learning models, then explains every prediction with **SHAP** (SHapley Additive exPlanations).

---

## Project Structure

```
KidneyXAI-Radiomics-SHAP/
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # CT image loading & stratified splitting
│   ├── feature_extraction.py  # Radiomic feature extraction (58 features)
│   ├── preprocessing.py       # Feature scaling, variance filtering, PCA
│   ├── models.py              # RF / XGBoost / SVM training & evaluation
│   ├── explainability.py      # SHAP (TreeExplainer / KernelExplainer)
│   └── visualization.py       # Confusion matrix, ROC, importance plots
├── tests/
│   ├── test_feature_extraction.py
│   ├── test_preprocessing.py
│   ├── test_models.py
│   ├── test_explainability.py
│   └── test_visualization.py
├── main.py                     # End-to-end pipeline CLI
├── requirements.txt
└── README.md
```

---

## Dataset

The pipeline expects the **CT-KIDNEY-DATASET** organised as:

```
<data_dir>/
    Normal/   *.jpg | *.png | ...
    Cyst/     ...
    Stone/    ...
    Tumor/    ...
```

A commonly used public dataset that matches this layout is the  
[CT KIDNEY DATASET: Normal-Cyst-Tumor-Stone](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone) on Kaggle.

---

## Radiomic Features (58 per image)

| Group | Count | Description |
|---|---|---|
| First-order statistics | 14 | Mean, median, std, variance, skewness, kurtosis, energy, entropy, RMS, IQR, range, MAD, min, max |
| GLCM texture | 20 | Contrast, dissimilarity, homogeneity, energy, correlation at 4 distances |
| Shape / morphology | 8 | Area, perimeter, circularity, extent, solidity, eccentricity, aspect ratio, convex area |
| Histogram | 16 | Normalised 16-bin intensity histogram |

---

## Models

| Algorithm | Notes |
|---|---|
| **Random Forest** | 200 trees, balanced class weights (default) |
| **XGBoost** | Gradient boosted trees, 200 rounds, mlogloss |
| **SVM** | RBF kernel, probability calibrated |

---

## Explainability

SHAP explanations are generated using:

- **TreeExplainer** for Random Forest and XGBoost (exact, fast)
- **KernelExplainer** for SVM (model-agnostic, slower)

Plots produced per class:

| Plot | Description |
|---|---|
| Summary (beeswarm) | Global feature importance + directionality |
| Bar chart | Mean \|SHAP\| per feature |
| Waterfall | Single-sample prediction breakdown |
| Dependence | SHAP value vs feature value |

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Quick Start

```bash
python main.py \
    --data_dir path/to/CT-KIDNEY-DATASET \
    --output_dir outputs/ \
    --algorithm random_forest \
    --img_size 224
```

### Train all three classifiers and run cross-validation

```bash
python main.py \
    --data_dir path/to/CT-KIDNEY-DATASET \
    --output_dir outputs/ \
    --all_models \
    --cv
```

### Quick experiment with a data cap

```bash
python main.py \
    --data_dir path/to/CT-KIDNEY-DATASET \
    --max_per_class 200 \
    --algorithm xgboost
```

---

## Python API

```python
from src.data_loader import KidneyDataLoader
from src.feature_extraction import RadiomicFeatureExtractor
from src.preprocessing import FeaturePreprocessor
from src.models import KidneyClassifier
from src.explainability import SHAPExplainer

# 1. Load data
loader = KidneyDataLoader("path/to/dataset", img_size=(224, 224))
images_train, labels_train, _ = loader.load_split("train")
images_test,  labels_test,  _ = loader.load_split("test")

# 2. Extract radiomic features
extractor = RadiomicFeatureExtractor()
df_train = extractor.extract_batch(images_train, labels_train)
df_test  = extractor.extract_batch(images_test,  labels_test)

X_train = df_train.drop(columns=["label"]).to_numpy()
y_train = df_train["label"].to_numpy()
X_test  = df_test.drop(columns=["label"]).to_numpy()
y_test  = df_test["label"].to_numpy()

# 3. Preprocess
preprocessor = FeaturePreprocessor()
X_train = preprocessor.fit_transform(X_train)
X_test  = preprocessor.transform(X_test)

# 4. Train
clf = KidneyClassifier(algorithm="random_forest")
clf.fit(X_train, y_train)

# 5. Evaluate
metrics = clf.evaluate(X_test, y_test)
print(metrics["classification_report"])

# 6. SHAP explanations
explainer = SHAPExplainer(
    clf,
    feature_names=preprocessor.selected_feature_names,
    output_dir="outputs/shap",
)
explainer.explain(X_test)
explainer.plot_summary(class_idx=3)   # Tumor class
explainer.plot_waterfall(sample_idx=0, class_idx=3)
```

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Outputs

All artefacts are written to `--output_dir` (default `outputs/`):

```
outputs/
├── class_distribution.png
├── models/
│   └── random_forest_model.pkl
├── metrics/
│   ├── random_forest_metrics.csv
│   └── summary.csv
├── plots/
│   ├── random_forest_confusion_matrix.png
│   ├── random_forest_roc_curves.png
│   └── random_forest_feature_importance.png
└── shap/
    └── random_forest/
        ├── summary_normal.png
        ├── summary_cyst.png
        ├── summary_stone.png
        ├── summary_tumor.png
        ├── bar_*.png
        ├── waterfall_*.png
        └── mean_abs_shap.csv
```

---

## License

MIT © 2026 Nardeen Ezz Zarif Kamel
