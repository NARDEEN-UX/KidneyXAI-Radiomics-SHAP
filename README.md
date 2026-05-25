# 🩺 KidneyXAI: Radiomics & Robust Classical ML for CT Kidney Diagnosis

A clinically rigorous machine learning pipeline that classifies kidney CT scans into **Cyst**, **Normal**, and **Stone** pathologies using radiomic feature engineering, patient-level data integrity, and SHAP-based explainability.

---

## Overview

This project demonstrates how to build a production-grade medical imaging classifier that avoids the most common pitfalls in clinical AI — data leakage, black-box predictions, and class imbalance. Instead of end-to-end deep learning, the pipeline is built entirely on interpretable classical ML models backed by a 1,565-dimensional radiomic fingerprint per scan.

---

## Key Clinical Challenges Addressed

| Challenge | Solution |
|---|---|
| **Data leakage** | Patient-level `GroupKFold` — CT slices from the same patient never span train/test boundaries |
| **View contamination** | Strict pixel-dimension filter: only 512×512 axial slices are kept |
| **Class imbalance** | Floor-based patient undersampling + `class_weight='balanced'` + optional SMOTE |
| **Feature sparsity** | Variance thresholding removes 761 dead GLCM columns before training |
| **Black-box predictions** | SHAP TreeExplainer with PCA back-projection for per-scan clinical annotations |

---

## Pipeline Architecture

```
Phase 1  →  Data Ingestion & EDA
Phase 2  →  Anatomical Filtering & Leakage-Free Splitting
Phase 3  →  Preprocessing & ROI Extraction
Phase 4  →  High-Dimensional Radiomic Feature Extraction
Phase 5  →  Multi-Trial Training & Evaluation
Phase 6  →  SHAP + Clinical Explainability
```

---

## Phase Details

### Phase 1 — Data Ingestion & EDA
Scans the dataset directory while preserving patient group IDs (`group_id`). Produces:
- Per-class image counts and patient group statistics
- CT slices-per-patient distribution (variance audit)
- Class imbalance analysis (bar chart + pie chart)
- Raw image resolution and aspect ratio audit

### Phase 2 — Anatomical Filtering & Splitting
- **Whitelist filter**: keeps only 512×512 images (standard PACS axial slices); removes 560×560 oblique reconstructions and all other non-standard sizes.
- **Patient-level split**: iteratively assigns whole patients to train/val/test using an image-count target (15% val, 15% test), with hard `assert` checks confirming zero patient overlap.
- **Tumor exclusion**: the pipeline focuses on Cyst / Normal / Stone only.

### Phase 3 — Preprocessing & ROI Extraction (`KidneyPreprocessor`)
Each 512×512 axial image passes through a sequential pipeline:

1. BGR → Grayscale conversion
2. Median filter (3×3) for denoising
3. CLAHE (clip=2.0, tile=8×8) for contrast enhancement
4. Morphological body silhouette extraction (Gaussian blur → threshold → closing → largest contour)
5. Fixed axial crop: vertical 35–75%, lateral 10–40% (left kidney) and 60–90% (right kidney)
6. Both crops resized to 128×128 and horizontally stacked → **128×256 uint8 output**

Fallback logic handles any image where contour detection fails. Batch processing uses `joblib` parallel threads.

### Phase 4 — Radiomic Feature Extraction (`KidneyFeaturesExtraction`)
Extracts a **1,565-dimensional feature vector** per image:

| Feature Group | Dims | Index Range | Description |
|---|---|---|---|
| Intensity Histogram | 256 | 0 – 255 | Tissue brightness distribution |
| LBP Texture Histogram | 256 | 256 – 511 | Micro-texture (edges, corners, flat spots) |
| GLCM Matrix (32×32) | 1024 | 512 – 1535 | Spatial pixel co-occurrence texture |
| Global Statistics | 10 | 1536 – 1545 | Mean, Std, Skewness, Kurtosis, Percentiles |
| Lesion Blobs | 4 | 1546 – 1549 | Dedicated Stone (top 5% brightness) and Cyst (dark blob) hunters |
| Shape Vectors | 15 | 1550 – 1564 | Area, Perimeter, Circularity, Solidity, Hu Moments for top 3 contours |

**Sparsity cleanup**: 761 zero-variance GLCM columns are removed via variance thresholding (calculated on train set only), leaving a clean feature matrix for ML.

### Phase 5 — Multi-Trial Training

Four distinct training strategies are evaluated:

**Trial 1 — PCA Pipeline (GridSearchCV, no SMOTE)**
Baseline. `StandardScaler → PCA → Classifier` with `GroupKFold` (5-fold). Tests Linear SVM, RBF SVM, Logistic L1/L2, Random Forest, and XGBoost.

**Trial 2 — Hybrid Feature Selection (SelectKBest + RFE + SMOTE)**
Replaces PCA with a two-stage filter-then-wrapper approach: ANOVA F-test selects top 200 features, then RFE narrows to a 15–40 feature "golden subset." SMOTE is applied inside each CV fold.

**Trial 3 — Bayesian Tuning + Clinical Threshold Calibration (Optuna)**
Uses Optuna `TPESampler` (15 trials per model) instead of exhaustive grid search. Adds probability threshold tuning: a 3-element weight vector `[W_Cyst, W_Normal, W_Stone]` is optimized on out-of-fold predictions to boost Stone sensitivity. A **stacking ensemble** (XGBoost + RandomForest + Lasso → Logistic meta-learner) is also built here.

**Trial 4 — SMOTE + PCA (GridSearchCV)**
Direct SMOTE-enabled counterpart to Trial 1. SMOTE is applied *before* PCA so minority Stone features aren't compressed away as noise.

**Trial 5 — Hierarchical Two-Stage Architecture**
Decomposes the 3-class problem into two binary tasks:
- **Stage 1 (Gatekeeper)**: Normal vs. Abnormal (Cyst + Stone merged). Achieves 95.5–99.9% test accuracy.
- **Stage 2 (Specialist)**: Cyst vs. Stone, applied only to scans flagged Abnormal.

Two routing modes: **Hard Routing** (binary Gatekeeper decision) and **Soft Blending** (probability-weighted vote near the 0.5–0.75 Gatekeeper confidence boundary).

### Phase 6 — SHAP + Clinical Explainability
The best-performing XGBoost pipeline (auto-selected by test F1-Macro) is explained via SHAP:

- **TreeExplainer** with `tree_path_dependent` perturbation and `model_output="raw"` for exact additive consistency.
- **PCA back-projection**: SHAP values in PCA space are mapped back to original feature groups via `shap_pca @ pca.components_`.
- **Outputs**:
  - Global feature importance bar charts (group-level) with top-5 individual feature insets
  - Clinical domain attribution donut charts per class
  - Beeswarm plots (PCA space, top 15 PCs)
  - Per-scan force plots with sign-aware clinical annotations (e.g., "↑ GLCM heterogeneity: irregular mineralized matrix")
  - SHAP interaction heatmaps for top 10 PCs
  - PCA variance explained chart
  - Fidelity verification: `base + ΣSHAP = raw_margin` checked for all test samples
  - `kidney_shap_clinical_report.csv`: deployable table with dominant domain and top-3 PCs per scan

---

## Results Summary

| Model | Test F1-Macro | Notes |
|---|---|---|
| RBF SVM (Trial 3, threshold-tuned) | ~0.76 | Stone recall rescued to ~43–44% via probability weighting |
| XGBoost (Trial 3, threshold-tuned) | ~0.76 | Highest Stone precision (61%) |
| RBF SVM (Trial 4, SMOTE+PCA) | ~0.74 | Best Trial 4 result |
| Hierarchical (Gate + Specialist) | Varies | Gatekeeper: 95.5–99.9% accuracy; Specialist XGBoost Test F1: 0.685 |

---

## Project Structure

```
kidneyxai-radiomics-robust-classical-ml.ipynb   # Main notebook
kidney_dataset_clean.csv                         # Filtered, split dataset index
kidney_radiomics_features.npz                    # Extracted feature matrices (train/val/test)
robust_medical_models.pkl                        # Trial 1 models
hybrid_medical_models.pkl                        # Trial 2 models
robust_medical_models_with_thresholds.pkl        # Trial 3 models + threshold weights
final_stacked_kidney_model.pkl                   # Trial 3 stacking ensemble
robust_medical_models_smote.pkl                  # Trial 4 models
stage1_gatekeeper_models.pkl                     # Stage 1 gatekeeper models
stage2_specialist_models.pkl                     # Stage 2 specialist models
best_hierarchical_pipeline.pkl                   # Best two-stage pipeline
kidney_shap_clinical_report.csv                  # Per-scan SHAP explainability table
```

---

## Dependencies

```
numpy, pandas, matplotlib, seaborn
scikit-learn
imbalanced-learn (SMOTE, ImbPipeline)
xgboost, lightgbm
optuna
opencv-python (cv2)
scikit-image (LBP, GLCM)
scipy
shap (≥ 0.41)
Pillow
tqdm
joblib
```

---

## Dataset

The pipeline expects a Kaggle dataset organized as:

```
/kaggle/input/.../Grouped images/
    Cyst/
        GroupNNN/
            *.jpg
    Normal/
        ...
    Stone/
        ...
    Tumor/
        ...
```

Each subdirectory under a class folder represents one patient. The `Tumor` class is excluded from multi-class training by design.

---

## Design Principles

- **No global shuffle**: all splits operate at the patient group level.
- **No leakage by construction**: StandardScaler, PCA, SMOTE, and variance masks are always fit on training data only, then applied to val/test.
- **Uint8 preservation**: crops are kept in uint8 throughout preprocessing to preserve radiomic intensity distributions — no z-score normalization before feature extraction.
- **Fail-safe fallback**: if body silhouette extraction fails for any image, the full image is used as the crop rather than discarding the sample.
