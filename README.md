# KidneyXAI: Radiomics and Classical ML for Kidney CT

KidneyXAI is a research prototype for classifying kidney CT images as **Cyst**, **Normal**, or **Stone**. Its primary experiment combines patient-grouped data splitting, handcrafted radiomic features, classical machine-learning models, and SHAP explanations.

> **Scope:** This repository implements a kidney CT classification workflow. It does not implement cardiac MRI, pulse-sequence simulation, or pulse-sequence optimization. It is a research project, not a medical device or diagnostic tool.

## Table of Contents

- [Overview](#overview)
- [Scientific Background](#scientific-background)
- [Project Architecture](#project-architecture)
- [Simulation Methodology](#simulation-methodology)
- [Optimization Framework](#optimization-framework)
- [Experimental Results](#experimental-results)
- [Repository Structure](#repository-structure)
- [Installation and Setup](#installation-and-setup)
- [How to Run](#how-to-run)
- [Reproducibility](#reproducibility)
- [Limitations and Future Work](#limitations-and-future-work)
- [References](#references)
- [Team and Acknowledgments](#team-and-acknowledgments)

## Overview

Kidney abnormalities can be difficult to distinguish from normal tissue in CT images, and a model that treats slices as independent samples can appear more accurate than it is if slices from the same patient occur in both training and test sets. This project explores a classical-ML alternative to end-to-end deep learning: fixed kidney-region crops are converted into intensity, texture, lesion-heuristic, and shape features, then used to train multi-class classifiers.

The main notebook keeps patient groups together during data partitioning and cross-validation. It compares several model-training strategies and includes a hierarchical Normal-versus-Abnormal, then Cyst-versus-Stone classifier. SHAP is used to inspect an XGBoost model's predictions. The input data are JPEG images; the pipeline does not load DICOM metadata or calibrate pixel values to Hounsfield units.

## Scientific Background

### CT intensity and segmentation

For calibrated CT data, the conventional Hounsfield Unit (HU) scale is

$$
\mathrm{HU} = 1000 \,\frac{\mu_{\text{tissue}}-\mu_{\text{water}}}{\mu_{\text{water}}},
$$

where $\mu$ is the linear attenuation coefficient. This equation provides context only: the experiment reads raster images with OpenCV and uses their grayscale pixel intensities, not calibrated HU values.

The primary notebook enhances grayscale images with a median filter and CLAHE, thresholds a blurred image, closes small gaps morphologically, and uses the largest detected contour to define a body region. Its fixed axial crop is a geometric heuristic, not a learned kidney segmentation model. If contour/crop extraction fails, the notebook uses a fallback crop rather than discarding that image.

### Radiomic features

The notebook creates a 1,565-element vector per combined crop:

| Feature group | Dimensions | Implemented calculation |
|---|---:|---|
| Intensity histogram | 256 | Density-normalized histogram over grayscale values in `[0, 256)` |
| LBP histogram | 256 | Local Binary Pattern with 8 neighbors, radius 1, then a 256-bin density histogram |
| GLCM | 1,024 | Flattened normalized, symmetric 32 × 32 gray-level co-occurrence matrix; distance 1, angle 0 |
| Global statistics | 10 | Mean, standard deviation, skewness, kurtosis, percentiles 5/10/90/95/99, and max-to-mean ratio |
| Lesion heuristics | 4 | Count and largest relative area for bright (top-5%-threshold) and dark (bottom 10% of non-background) connected contours |
| Shape vectors | 15 | Five measurements for each of up to three largest contours: relative area, normalized perimeter, circularity, solidity, and transformed first Hu moment |

For the shape features, circularity is computed as

$$
\mathrm{circularity} = \frac{4\pi A}{P^2},
$$

where $A$ is contour area and $P$ is perimeter. Solidity is contour area divided by convex-hull area. The bright/dark contour features are hand-designed heuristics; they are not clinical lesion segmentations.

### Evaluation measures

The primary model-selection score is macro-averaged F1:

$$
F_1 = \frac{2\,\mathrm{precision}\,\mathrm{recall}}
{\mathrm{precision}+\mathrm{recall}},
\qquad
F_{1,\mathrm{macro}} = \frac{1}{K}\sum_{k=1}^{K} F_{1,k}.
$$

Accuracy is also reported. The repository does **not** implement MRI contrast ratio (CR), CNR, or a radiologist-reviewed segmentation metric.

## Project Architecture

```mermaid
flowchart TD
    A["Grouped kidney CT images<br/>external Kaggle input"] --> B["Scan images; retain class and patient group"]
    B --> C["Exclude Tumor; keep 512×512 images"]
    C --> D["Count-aware train / validation / test split<br/>by patient group"]
    D --> E["Undersample training patients by class"]
    E --> F["Grayscale → median filter → CLAHE"]
    F --> G["Threshold / contour body crop<br/>fixed left and right regions"]
    G --> H["Resize each region to 128×128<br/>stack to 128×256 uint8"]
    H --> I["Extract 1,565 radiomic features"]
    I --> J["Drop train-set zero-variance columns<br/>1,565 → 820"]
    J --> K["Grouped CV model search<br/>PCA / feature selection / SMOTE / Optuna"]
    K --> L["Validation and test reports"]
    K --> M["XGBoost SHAP analysis"]
    N["Local Data/ images + kidneyData_with_plane.csv"] --> O["data_loader.py<br/>separate image/view utility"]
```

### Main files and responsibilities

- `kidneyxai-radiomics-robust-classical-ml.ipynb` is the primary end-to-end experiment. Its preprocessing and radiomics classes are defined inline.
- `data_loader.py` and `data_loader.ipynb` scan the checkout's separate flat `Data/<class>/` image folders and use `kidneyData_with_plane.csv` to look up plane labels.
- `preprocessing/` contains additional image-processing utilities and a separate `KidneyPreprocessor` implementation. These utilities are not imported as a single package by the primary notebook; in particular, that standalone preprocessor uses different normalization and threshold settings.
- `features/Intensity.py` and `features/texture_features.py` provide separate feature-extraction utilities. They are not the primary notebook's integrated 1,565-feature extractor.
- `kidneyxai-preprocessing-final.ipynb` contains an overlapping notebook workflow; the reported experiment figures and scores below refer to the primary robust-classical-ML notebook.

## Simulation Methodology

This is an image-classification experiment, not a physical simulation.

### Data and splitting

The primary notebook reads an external grouped dataset configured at `/kaggle/input/datasets/hadighahroudi/ct-kidney-dataset-normal-cyst-tumor-and-stone/Grouped images`. It assigns each class/patient folder a `group_id`, removes Tumor, and treats 512 × 512 images as the axial subset. The recorded notebook run scanned 12,441 images across 217 groups; after class and dimension filtering, 6,368 images across 101 groups remained.

Patients—not individual images—are assigned to train, validation, and test partitions, with target fractions of 70%, 15%, and 15% by image count. The recorded split contains 4,016 training images from 63 groups before training undersampling, 1,248 validation images from 22 groups, and 1,104 test images from 16 groups. The training-only class balancing step reduces training to 2,983 images across 56 groups. No patient overlap was reported by the notebook's split check.

### Image processing and feature extraction

| Setting | Primary notebook value |
|---|---|
| Input subset | 512 × 512 images, treated as axial |
| Grayscale enhancement | 3 × 3 median filter; CLAHE clip limit 2.0, tile grid 8 × 8 |
| Body contour | 5 × 5 blur, threshold 30, morphological closing, largest contour |
| Kidney-region crop | Vertical 35–75%; left 10–40%; right 60–90% of body region |
| Crop output | Bicubic resize to 128 × 128 per side; horizontal stack to 128 × 256 `uint8` |
| Feature cleanup | Remove columns with zero variance on training features; apply the same mask to validation and test |

The primary notebook preserves 8-bit intensities through resizing; it does not apply the per-crop z-score normalization used by `preprocessing/KidneyPreprocessor.py`. The latter standalone module uses its own threshold (15), 2% body-box padding, and per-crop z-score normalization. Do not treat its output as interchangeable with the primary notebook's input without checking the downstream feature assumptions.

No separate image reconstruction, acquisition-noise simulation, or CR/CNR calculation is implemented.

## Optimization Framework

The optimization target is classification performance, not a pulse-sequence parameter. The grid-search and Optuna experiments use macro-F1 as the cross-validation score, with five-fold `GroupKFold` on training patients.

| Experiment | Implemented strategy |
|---|---|
| Trial 1 | `StandardScaler → PCA → classifier`; `GridSearchCV`, grouped folds, no SMOTE |
| Trial 2 | Filter/wrapper feature selection (`SelectKBest` and RFE) with SMOTE in the imbalanced-learn pipeline; grouped `GridSearchCV` |
| Trial 3 | Optuna TPE search, 15 trials per model, with grouped CV; class-probability weights are selected over `[0.8, 1.0, 1.2, 1.5]^3` using out-of-fold training predictions |
| Trial 4 | SMOTE followed by PCA and a classifier; grouped `GridSearchCV` |
| Hierarchical | Stage 1 predicts Normal vs. Abnormal (Cyst + Stone); Stage 2 predicts Cyst vs. Stone. Hard routing and probability blending are evaluated. The blend threshold is 0.75 abnormal probability. |

The notebook's SHAP section compares PCA-structured candidates by **test-set macro-F1** before selecting the model to explain. The hierarchical section also ranks gatekeeper/specialist combinations using test metrics. These choices make the test set part of model selection; see [Limitations](#limitations-and-future-work).

## Experimental Results

The figures below are genuine PNG outputs embedded in the primary notebook and exported to `figures/` for the README.

![Class counts and patient-group counts from the notebook's initial dataset scan.](figures/class_imbalance.png)

*Figure 1. The notebook's initial four-class dataset scan (before Tumor exclusion and 512 × 512 filtering). Image counts and group counts are shown separately; images from the same group are not independent patients.*

![Per-class global SHAP feature-group attribution from the selected PCA-XGBoost model.](figures/shap_global_bar_original_space.png)

*Figure 2. Per-class global SHAP attribution by radiomic feature group for the selected Trial 3 XGBoost model. Group attribution is back-projected from PCA space; the inset shows relative top individual features. This describes model behavior, not causal or clinical importance.*

### Recorded held-out results

| Experiment / selected candidate | Test macro-F1 | Test accuracy |
|---|---:|---:|
| Trial 1 — RBF SVM, PCA, no SMOTE | 0.7366 | 0.8342 |
| Trial 2 — L2 logistic regression, feature selection + SMOTE | 0.7605 | 0.8533 |
| Trial 3 — XGBoost with Optuna / threshold-weight search (selected for SHAP) | 0.7406 | 0.8442 |
| Trial 4 — XGBoost, SMOTE + PCA | 0.7098 | 0.8261 |
| Hierarchical — logistic gatekeeper + XGBoost specialist, soft blend | 0.7301 | 0.8388 |

The hierarchical combination's recorded validation macro-F1 and accuracy are 0.8392 and 0.9030. In the reported test ranking, its hard-routing counterpart has the same rounded test macro-F1 and accuracy (0.7301 and 0.8388).

The Trial 3 XGBoost test report gives the following class-level results:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Cyst | 0.76 | 0.90 | 0.82 | 376 |
| Normal | 0.95 | 1.00 | 0.98 | 531 |
| Stone | 0.63 | 0.32 | 0.42 | 197 |

The SHAP run selected `T3_XGBoost`, reported test macro-F1 0.7406, and used 25 PCA components over 820 retained input features. Its additive-fidelity check passed for 60 checks at tolerance `1e-4`. This verifies the reported SHAP additivity calculation for those checks; it does not validate the classifier clinically.

These are notebook-recorded metrics, not independently reproduced results. Multiple candidates and hierarchical combinations are compared using the same test split, and the notebook selects some results using that split. Therefore, the best displayed test scores are exploratory and should not be interpreted as unbiased final generalization estimates.

## Repository Structure

```text
.
├── Data/                                  # 600 local sample images: 150 per class
│   ├── Cyst/
│   ├── Normal/
│   ├── Stone/
│   └── Tumor/
├── SHAP/                                  # Placeholder directory
├── features/
│   ├── Intensity.py                       # Four standalone intensity features
│   └── texture_features.py                # GLCM entropy/contrast and GLRLM SRE
├── figures/
│   ├── class_imbalance.png                # Exported from primary notebook output
│   └── shap_global_bar_original_space.png # Exported from primary notebook output
├── notebooks/                             # Placeholder directory
├── preprocessing/
│   ├── KidneyPreprocessor.py              # Standalone axial crop pipeline
│   ├── ROI_localization.py                # Axial/coronal ROI utilities
│   ├── anatomical_segmentation.py         # Otsu and morphology orchestration
│   ├── Grayscale.py
│   ├── clahe.py
│   ├── morphology_operations.py
│   ├── noise_reduction.py
│   ├── thresholding.py
│   └── preprocessing.ipynb                # Utility-module experiments
├── reports/                               # Placeholder directory
├── data_loader.py                         # Local image and plane-label loader
├── data_loader.ipynb                      # Loader example
├── kidneyData_with_plane.csv              # Image metadata and plane labels
├── kidneyxai-preprocessing-final.ipynb     # Overlapping notebook workflow
├── kidneyxai-radiomics-robust-classical-ml.ipynb # Primary experiment
└── requirements.txt                       # Partial dependency list
```

The primary notebook's external grouped dataset is not included in `Data/`. The tracked `Data/` directory contains a small, flat-folder image set for the separate loader workflow; it does not satisfy the primary notebook's grouped-folder input layout. Generated model files, feature matrices, reports, and most figures are not checked in.

## Installation and Setup

The code uses Python 3.9+ syntax, but the repository does not pin or document a tested Python/package-version matrix. The checked-in `requirements.txt` contains only `opencv-python`, `pandas`, `matplotlib`, `numpy`, and `ipykernel`; the experiment notebooks also import additional unpinned packages. Install the notebook dependencies explicitly:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install jupyter scikit-learn scikit-image scipy seaborn joblib imbalanced-learn xgboost lightgbm optuna shap tqdm
```

There is no lockfile or recorded tested package-version matrix. Package compatibility may require adjustment for the Python version and platform.

## How to Run

### Primary experiment

The primary notebook is configured for the Kaggle input path shown above. Attach the matching dataset in Kaggle, then open and run all cells in `kidneyxai-radiomics-robust-classical-ml.ipynb` in order. For local execution, first set `DATA_ROOT` in the notebook's configuration cell to the external dataset directory with the expected layout:

```text
<DATA_ROOT>/
├── Cyst/<patient-group>/*.jpg
├── Normal/<patient-group>/*.jpg
├── Stone/<patient-group>/*.jpg
└── Tumor/<patient-group>/*.jpg
```

Then launch Jupyter from the repository root:

```bash
jupyter lab kidneyxai-radiomics-robust-classical-ml.ipynb
```

Run cells from top to bottom; later model and SHAP cells depend on variables and fitted models created earlier in the notebook. The notebook writes intermediate tables, compressed feature arrays, model pickle files, SHAP outputs, and plots during execution. Some paths are hard-coded to `/kaggle/working/`, while many other outputs are saved relative to the notebook's working directory; check the save paths in the cells before running outside Kaggle.

The recorded notebook run writes `kidney_dataset_clean.csv` and `/kaggle/working/kidney_radiomics_features.npz`, along with model artifacts such as `robust_medical_models.pkl`, `hybrid_medical_models.pkl`, `robust_medical_models_with_thresholds.pkl`, `robust_medical_models_smote.pkl`, `best_hierarchical_pipeline.pkl`, and `kidney_shap_clinical_report.csv`. These are generated outputs and are not present in the repository by default.

### Local image-loader utility

From the repository root, the separate loader can scan the checked-in flat image folders:

```bash
python -c "from data_loader import KidneyDatasetLoader; loader = KidneyDatasetLoader(data_dir='Data'); print(loader.scan_dataset())"
```

The loader uses `kidneyData_with_plane.csv` to map filenames to views and applies the plane-label correction implemented in `data_loader.py`. This command does not run the radiomics training experiment.

## Reproducibility

- The primary notebook sets Python's `random` and NumPy seeds to `42`; most estimators and SMOTE instances also receive that seed.
- Patient groups are kept together in the train/validation/test split and five-fold grouped cross-validation.
- The recorded split and filtering counts are documented above. Training-only undersampling and the train-fitted zero-variance feature mask are applied before evaluation.
- The notebook path, dataset contents, split code, installed package versions, and generated outputs should be retained when reproducing a run. There is no dependency lockfile, standalone configuration file, or checked-in model artifact.
- The separate local loader's optional class-balanced sampling uses `random_state=42`.

## Limitations and Future Work

### Current limitations

- Inputs are JPEG raster images rather than calibrated DICOM volumes; HU calibration, acquisition metadata, and 3D context are not used.
- Fixed image-dimension filters and crop proportions are heuristics. The pipeline does not perform validated kidney segmentation and may crop anatomy inconsistently.
- Bright/dark contour features are simple intensity heuristics, not lesion delineations.
- The included primary experiment excludes Tumor and reports only Cyst, Normal, and Stone classification.
- Test-set metrics are used to rank some model combinations and select the SHAP candidate, which can bias the reported best score upward.
- The grouped external dataset required by the primary notebook is not included; package versions and full data provenance/license details are not recorded.
- No prospective validation, external-site validation, calibration study, uncertainty assessment, or clinician review is documented.

### Possible next steps

Document dataset provenance and licensing; freeze dependencies and data/split configuration; reserve an untouched external test set; add DICOM-aware preprocessing and validated kidney/lesion segmentation; and evaluate calibration, uncertainty, and clinically reviewed error cases. These are recommendations, not implemented features.

## References

The notebooks cite the following SHAP references:

1. Lundberg, S. M., & Lee, S.-I. (2017). “A Unified Approach to Interpreting Model Predictions.” *Advances in Neural Information Processing Systems*.
2. Lundberg, S. M., et al. (2020). “From Local Explanations to Global Understanding with Explainable AI for Trees.” *Nature Machine Intelligence*, 2, 56–67. [https://doi.org/10.1038/s42256-019-0138-9](https://doi.org/10.1038/s42256-019-0138-9).

The primary notebook's dataset path identifies the input as Kaggle dataset `hadighahroudi/ct-kidney-dataset-normal-cyst-tumor-and-stone`. A formal dataset citation and license are not recorded in the repository. Another notebook comment mentions “Twala & Mbali 2023” without enough bibliographic information to identify or cite the work reliably.

## Team and Acknowledgments

No team member, institutional affiliation, funding statement, or acknowledgment is identified in the checked-in documentation. Add verified information here when available.
