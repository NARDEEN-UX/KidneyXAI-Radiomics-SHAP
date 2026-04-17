"""
explainability.py
-----------------
SHAP-based clinical interpretation of kidney disease classifiers.

Supports
--------
* TreeExplainer   – for Random Forest and XGBoost (fast, exact)
* KernelExplainer – for any sklearn estimator (slower, model-agnostic)

Output artifacts
----------------
* Summary (beeswarm) plot  – global feature importance + directionality
* Bar chart               – mean |SHAP| per feature
* Waterfall plot          – single-sample explanation
* Dependence plot         – SHAP vs feature value for a chosen feature
* Force plot (HTML)       – interactive single-sample force diagram
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import List, Optional, Union

import matplotlib
matplotlib.use("Agg")  # non-interactive backend

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from .data_loader import CLASS_NAMES


class SHAPExplainer:
    """Compute and visualise SHAP values for a fitted KidneyClassifier.

    Parameters
    ----------
    classifier : KidneyClassifier
        A **fitted** classifier instance.
    feature_names : list of str, optional
        Feature names aligned with the columns of the feature matrix passed
        to :meth:`explain`.
    output_dir : str or Path, optional
        Directory where plots are saved.  Defaults to ``'outputs/shap'``.
    """

    def __init__(
        self,
        classifier,
        feature_names: Optional[List[str]] = None,
        output_dir: Union[str, Path] = "outputs/shap",
    ) -> None:
        self.classifier = classifier
        self.feature_names = feature_names
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._explainer: Optional[shap.Explainer] = None
        self._shap_values: Optional[np.ndarray] = None
        self._X_explained: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def explain(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        background_data: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        n_background: int = 100,
    ) -> np.ndarray:
        """Compute SHAP values for every sample in *X*.

        Parameters
        ----------
        X : array or DataFrame, shape (n_samples, n_features)
        background_data : array or DataFrame, optional
            Background (reference) dataset used by KernelExplainer.
            When omitted, a random subsample of *X* is used.
        n_background : int
            Number of background samples for KernelExplainer (default 100).

        Returns
        -------
        np.ndarray
            SHAP values array.  For multi-class tree models the shape is
            ``(n_classes, n_samples, n_features)``; for KernelExplainer it
            is ``(n_samples, n_features, n_classes)``.
        """
        X_arr = X.to_numpy() if isinstance(X, pd.DataFrame) else np.asarray(X)

        algorithm = self.classifier.algorithm
        model = self.classifier.model

        if algorithm in ("random_forest", "xgboost"):
            explainer = shap.TreeExplainer(model)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                shap_values = explainer.shap_values(X_arr)
        else:
            if background_data is None:
                n_bg = min(n_background, X_arr.shape[0])
                idx = np.random.default_rng(42).choice(
                    X_arr.shape[0], size=n_bg, replace=False
                )
                background_data = X_arr[idx]
            elif isinstance(background_data, pd.DataFrame):
                background_data = background_data.to_numpy()

            explainer = shap.KernelExplainer(
                model.predict_proba, background_data
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                shap_values = explainer.shap_values(X_arr)

        self._explainer = explainer
        self._shap_values = shap_values
        self._X_explained = X_arr
        return shap_values

    # ------------------------------------------------------------------
    # Per-class SHAP matrix helpers
    # ------------------------------------------------------------------

    def _get_class_shap(self, class_idx: int) -> np.ndarray:
        """Return the SHAP value matrix for a specific class.

        Handles both tree (list-of-arrays) and kernel (3-D array) output.
        """
        if self._shap_values is None:
            raise RuntimeError("Call explain() before accessing SHAP values.")

        sv = self._shap_values
        # TreeExplainer returns a list [class0_arr, class1_arr, ...]
        if isinstance(sv, list):
            return sv[class_idx]
        # KernelExplainer returns (n_samples, n_features, n_classes)
        if sv.ndim == 3:
            return sv[:, :, class_idx]
        # Binary or already squeezed
        return sv

    def mean_abs_shap(self) -> pd.DataFrame:
        """Return a DataFrame of mean |SHAP| values per feature per class.

        Returns
        -------
        pd.DataFrame
            Index: feature names.  Columns: class names + 'mean'.
        """
        if self._shap_values is None:
            raise RuntimeError("Call explain() first.")

        rows = {}
        for i, cls in enumerate(CLASS_NAMES):
            sv = self._get_class_shap(i)
            rows[cls] = np.abs(sv).mean(axis=0)

        df = pd.DataFrame(rows, index=self.feature_names or range(rows[CLASS_NAMES[0]].shape[0]))
        df["mean"] = df.mean(axis=1)
        return df.sort_values("mean", ascending=False)

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------

    def plot_summary(
        self,
        class_idx: int = 0,
        max_display: int = 20,
        save: bool = True,
        filename: Optional[str] = None,
    ) -> plt.Figure:
        """Beeswarm summary plot for a single class.

        Parameters
        ----------
        class_idx : int
            Index of the class to explain (0=Normal, 1=Cyst, 2=Stone, 3=Tumor).
        max_display : int
            Maximum number of features to display.
        save : bool
            Whether to save the figure to *output_dir*.
        filename : str, optional
            Output filename; auto-generated when omitted.

        Returns
        -------
        matplotlib.figure.Figure
        """
        sv = self._get_class_shap(class_idx)
        class_name = CLASS_NAMES[class_idx]

        fig, ax = plt.subplots(figsize=(10, 7))
        shap.summary_plot(
            sv,
            self._X_explained,
            feature_names=self.feature_names,
            max_display=max_display,
            show=False,
            plot_type="dot",
        )
        plt.title(f"SHAP Summary – {class_name}", fontsize=13, pad=12)
        plt.tight_layout()

        if save:
            fname = filename or f"summary_{class_name.lower()}.png"
            fig.savefig(self.output_dir / fname, dpi=150, bbox_inches="tight")
        return fig

    def plot_bar(
        self,
        class_idx: int = 0,
        max_display: int = 20,
        save: bool = True,
        filename: Optional[str] = None,
    ) -> plt.Figure:
        """Bar chart of mean |SHAP| values for a single class."""
        sv = self._get_class_shap(class_idx)
        class_name = CLASS_NAMES[class_idx]

        fig, ax = plt.subplots(figsize=(10, 7))
        shap.summary_plot(
            sv,
            self._X_explained,
            feature_names=self.feature_names,
            max_display=max_display,
            show=False,
            plot_type="bar",
        )
        plt.title(f"SHAP Feature Importance (bar) – {class_name}", fontsize=13, pad=12)
        plt.tight_layout()

        if save:
            fname = filename or f"bar_{class_name.lower()}.png"
            fig.savefig(self.output_dir / fname, dpi=150, bbox_inches="tight")
        return fig

    def plot_waterfall(
        self,
        sample_idx: int = 0,
        class_idx: int = 0,
        max_display: int = 15,
        save: bool = True,
        filename: Optional[str] = None,
    ) -> plt.Figure:
        """Waterfall plot explaining a single prediction.

        Parameters
        ----------
        sample_idx : int
            Row index within the explained dataset (default 0).
        class_idx : int
            Class for which to show the explanation.
        """
        if not isinstance(self._explainer, shap.TreeExplainer):
            warnings.warn(
                "Waterfall plots are currently supported for tree-based "
                "explainers only.",
                stacklevel=2,
            )
            return plt.figure()

        sv = self._get_class_shap(class_idx)
        class_name = CLASS_NAMES[class_idx]

        # Build an Explanation object
        base_val = (
            self._explainer.expected_value[class_idx]
            if isinstance(self._explainer.expected_value, (list, np.ndarray))
            else self._explainer.expected_value
        )
        exp = shap.Explanation(
            values=sv[sample_idx],
            base_values=base_val,
            data=self._X_explained[sample_idx],
            feature_names=self.feature_names,
        )

        fig, ax = plt.subplots(figsize=(10, 6))
        shap.plots.waterfall(exp, max_display=max_display, show=False)
        plt.title(
            f"SHAP Waterfall – Sample {sample_idx}, Class: {class_name}",
            fontsize=13,
            pad=12,
        )
        plt.tight_layout()

        if save:
            fname = filename or f"waterfall_sample{sample_idx}_{class_name.lower()}.png"
            fig.savefig(self.output_dir / fname, dpi=150, bbox_inches="tight")
        return fig

    def plot_dependence(
        self,
        feature: Union[str, int],
        class_idx: int = 0,
        interaction_feature: Union[str, int, None] = None,
        save: bool = True,
        filename: Optional[str] = None,
    ) -> plt.Figure:
        """Dependence plot: SHAP value vs feature value for a chosen feature.

        Parameters
        ----------
        feature : str or int
            Feature name (or column index) to plot on the x-axis.
        class_idx : int
            Class for which to show SHAP values.
        interaction_feature : str, int, or None
            Colour-coding feature.  When *None* SHAP auto-selects.
        """
        sv = self._get_class_shap(class_idx)
        class_name = CLASS_NAMES[class_idx]

        fig, ax = plt.subplots(figsize=(8, 5))
        shap.dependence_plot(
            feature,
            sv,
            self._X_explained,
            feature_names=self.feature_names,
            interaction_index=interaction_feature,
            show=False,
            ax=ax,
        )
        feature_label = (
            feature if isinstance(feature, str)
            else (self.feature_names[feature] if self.feature_names else str(feature))
        )
        ax.set_title(
            f"SHAP Dependence – {feature_label} | Class: {class_name}",
            fontsize=12,
        )
        plt.tight_layout()

        if save:
            fname = filename or f"dependence_{feature_label}_{class_name.lower()}.png"
            fig.savefig(self.output_dir / fname, dpi=150, bbox_inches="tight")
        return fig

    def plot_all_classes_summary(
        self,
        max_display: int = 15,
        save: bool = True,
    ) -> List[plt.Figure]:
        """Generate summary + bar plots for all four kidney classes.

        Returns
        -------
        list of Figure
        """
        figs = []
        for i in range(len(CLASS_NAMES)):
            figs.append(self.plot_summary(class_idx=i, max_display=max_display, save=save))
            figs.append(self.plot_bar(class_idx=i, max_display=max_display, save=save))
        return figs
