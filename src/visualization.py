"""
visualization.py
----------------
Plotting utilities for the KidneyXAI-Radiomics-SHAP framework.

Functions
---------
* plot_confusion_matrix  – styled heatmap with per-class recall/precision
* plot_roc_curves        – one-vs-rest ROC curves for all four classes
* plot_feature_importance – horizontal bar chart of tree feature importances
* plot_class_distribution – class balance across dataset splits
* save_metrics_table     – export evaluation metrics as a styled CSV/HTML
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Union

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

from .data_loader import CLASS_NAMES

_DEFAULT_PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]


def plot_confusion_matrix(
    cm: np.ndarray,
    title: str = "Confusion Matrix",
    output_path: Optional[Union[str, Path]] = None,
    figsize: tuple = (7, 6),
) -> plt.Figure:
    """Plot a styled confusion matrix heatmap.

    Parameters
    ----------
    cm : np.ndarray, shape (4, 4)
        Confusion matrix (rows=true, cols=predicted).
    title : str
    output_path : str or Path, optional
        If given, the figure is saved here.
    figsize : tuple

    Returns
    -------
    matplotlib.figure.Figure
    """
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-12)

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm_norm,
        annot=cm,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        linewidths=0.5,
        ax=ax,
        cbar_kws={"label": "Normalised proportion"},
    )
    ax.set_xlabel("Predicted label", fontsize=11)
    ax.set_ylabel("True label", fontsize=11)
    ax.set_title(title, fontsize=13, pad=12)
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    return fig


def plot_roc_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    title: str = "One-vs-Rest ROC Curves",
    output_path: Optional[Union[str, Path]] = None,
    figsize: tuple = (8, 6),
) -> plt.Figure:
    """Plot one-vs-rest ROC curves for all four kidney classes.

    Parameters
    ----------
    y_true : np.ndarray, shape (n,)
        Integer class labels.
    y_prob : np.ndarray, shape (n, 4)
        Predicted class probabilities.
    title, output_path, figsize : as above.

    Returns
    -------
    matplotlib.figure.Figure
    """
    y_bin = label_binarize(y_true, classes=[0, 1, 2, 3])

    fig, ax = plt.subplots(figsize=figsize)
    for i, (cls, color) in enumerate(zip(CLASS_NAMES, _DEFAULT_PALETTE)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{cls} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title(title, fontsize=13, pad=12)
    ax.legend(loc="lower right", fontsize=10)
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    return fig


def plot_feature_importance(
    importances: pd.Series,
    top_n: int = 20,
    title: str = "Top Feature Importances",
    output_path: Optional[Union[str, Path]] = None,
    figsize: tuple = (9, 7),
) -> plt.Figure:
    """Horizontal bar chart of feature importances.

    Parameters
    ----------
    importances : pd.Series
        Feature importance values indexed by feature name (sorted descending).
    top_n : int
        Number of features to display (default 20).
    title, output_path, figsize : as above.

    Returns
    -------
    matplotlib.figure.Figure
    """
    top = importances.head(top_n).sort_values()

    fig, ax = plt.subplots(figsize=figsize)
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top)))
    top.plot.barh(ax=ax, color=colors)
    ax.set_xlabel("Importance", fontsize=11)
    ax.set_title(title, fontsize=13, pad=12)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    return fig


def plot_class_distribution(
    distribution_df: pd.DataFrame,
    title: str = "Class Distribution by Split",
    output_path: Optional[Union[str, Path]] = None,
    figsize: tuple = (9, 5),
) -> plt.Figure:
    """Grouped bar chart of per-split class counts.

    Parameters
    ----------
    distribution_df : pd.DataFrame
        Output of :meth:`KidneyDataLoader.get_class_distribution`.
        Columns: ``split``, ``class_name``, ``count``.
    title, output_path, figsize : as above.

    Returns
    -------
    matplotlib.figure.Figure
    """
    pivot = distribution_df.pivot(index="class_name", columns="split", values="count").fillna(0)

    fig, ax = plt.subplots(figsize=figsize)
    pivot.plot.bar(ax=ax, color=_DEFAULT_PALETTE[: pivot.shape[1]], rot=0)
    ax.set_xlabel("Class", fontsize=11)
    ax.set_ylabel("Number of images", fontsize=11)
    ax.set_title(title, fontsize=13, pad=12)
    ax.legend(title="Split", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    return fig


def save_metrics_table(
    metrics: Dict,
    output_path: Union[str, Path],
    fmt: str = "csv",
) -> None:
    """Persist evaluation metrics to a CSV or HTML file.

    Parameters
    ----------
    metrics : dict
        Output of :meth:`KidneyClassifier.evaluate`.
    output_path : str or Path
    fmt : str
        ``'csv'`` or ``'html'``.
    """
    row = {
        "algorithm": metrics.get("algorithm", ""),
        "split": metrics.get("split", ""),
        "accuracy": metrics.get("accuracy", float("nan")),
        "balanced_accuracy": metrics.get("balanced_accuracy", float("nan")),
        "f1_macro": metrics.get("f1_macro", float("nan")),
        "roc_auc_ovr": metrics.get("roc_auc_ovr", float("nan")),
    }
    df = pd.DataFrame([row])
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    if fmt == "html":
        df.to_html(output_path, index=False)
    else:
        df.to_csv(output_path, index=False)
