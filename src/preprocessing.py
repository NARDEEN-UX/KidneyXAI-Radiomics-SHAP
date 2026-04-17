"""
preprocessing.py
----------------
Feature-level preprocessing pipeline:

1. Remove near-zero-variance features.
2. Standard scaling (zero mean, unit variance).
3. Optional dimensionality reduction via PCA.
4. Convenience wrapper that returns ready-to-use train/val/test arrays.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler


class FeaturePreprocessor:
    """Preprocessing pipeline for radiomic feature matrices.

    Parameters
    ----------
    variance_threshold : float, optional
        Features with variance below this value are dropped (default 0.01).
    use_pca : bool, optional
        Apply PCA after scaling.  Defaults to *False*.
    pca_variance_ratio : float, optional
        Cumulative explained-variance target for PCA (default 0.95).
    random_state : int, optional
        Random seed for PCA (default 42).
    """

    def __init__(
        self,
        variance_threshold: float = 0.01,
        use_pca: bool = False,
        pca_variance_ratio: float = 0.95,
        random_state: int = 42,
    ) -> None:
        self.variance_threshold = variance_threshold
        self.use_pca = use_pca
        self.pca_variance_ratio = pca_variance_ratio
        self.random_state = random_state

        self._var_selector: Optional[VarianceThreshold] = None
        self._scaler: Optional[StandardScaler] = None
        self._pca: Optional[PCA] = None
        self._selected_feature_names: Optional[List[str]] = None
        self._is_fitted: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, X: pd.DataFrame | np.ndarray) -> "FeaturePreprocessor":
        """Fit the preprocessing pipeline on training data.

        Parameters
        ----------
        X : DataFrame or ndarray, shape (n_samples, n_features)

        Returns
        -------
        self
        """
        feature_names: Optional[List[str]] = None
        if isinstance(X, pd.DataFrame):
            feature_names = list(X.columns)
            X_arr = X.to_numpy(dtype=float)
        else:
            X_arr = np.asarray(X, dtype=float)

        # 1. Variance-based feature selection
        self._var_selector = VarianceThreshold(threshold=self.variance_threshold)
        X_arr = self._var_selector.fit_transform(X_arr)
        if feature_names is not None:
            mask = self._var_selector.get_support()
            self._selected_feature_names = [
                f for f, keep in zip(feature_names, mask) if keep
            ]

        # 2. Standard scaling
        self._scaler = StandardScaler()
        X_arr = self._scaler.fit_transform(X_arr)

        # 3. Optional PCA
        if self.use_pca:
            self._pca = PCA(
                n_components=self.pca_variance_ratio, random_state=self.random_state
            )
            self._pca.fit(X_arr)

        self._is_fitted = True
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Apply the fitted pipeline to *X*.

        Parameters
        ----------
        X : DataFrame or ndarray

        Returns
        -------
        np.ndarray
        """
        self._check_fitted()
        if isinstance(X, pd.DataFrame):
            X_arr = X.to_numpy(dtype=float)
        else:
            X_arr = np.asarray(X, dtype=float)

        X_arr = self._var_selector.transform(X_arr)
        X_arr = self._scaler.transform(X_arr)
        if self.use_pca and self._pca is not None:
            X_arr = self._pca.transform(X_arr)
        return X_arr

    def fit_transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(X).transform(X)

    @property
    def selected_feature_names(self) -> Optional[List[str]]:
        """Names of features retained after variance filtering."""
        return self._selected_feature_names

    @property
    def n_features_out(self) -> int:
        """Number of features after the full pipeline."""
        self._check_fitted()
        if self.use_pca and self._pca is not None:
            return self._pca.n_components_
        return self._scaler.n_features_in_

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError(
                "FeaturePreprocessor has not been fitted yet. Call fit() first."
            )
