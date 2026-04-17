"""
KidneyXAI-Radiomics-SHAP
========================
An Explainable AI (XAI) framework for automated kidney disease diagnosis
(Normal, Cyst, Stone, Tumor) from CT imaging using radiomic feature
engineering and SHAP-based clinical interpretation.
"""

from .data_loader import KidneyDataLoader
from .feature_extraction import RadiomicFeatureExtractor
from .preprocessing import FeaturePreprocessor
from .models import KidneyClassifier
from .explainability import SHAPExplainer
from .visualization import (
    plot_confusion_matrix,
    plot_roc_curves,
    plot_feature_importance,
    plot_class_distribution,
    save_metrics_table,
)

__all__ = [
    "KidneyDataLoader",
    "RadiomicFeatureExtractor",
    "FeaturePreprocessor",
    "KidneyClassifier",
    "SHAPExplainer",
    "plot_confusion_matrix",
    "plot_roc_curves",
    "plot_feature_importance",
    "plot_class_distribution",
    "save_metrics_table",
]

__version__ = "1.0.0"
