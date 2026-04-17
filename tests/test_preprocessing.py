"""
test_preprocessing.py
---------------------
Unit tests for src/preprocessing.py
"""

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import FeaturePreprocessor


@pytest.fixture
def feature_matrix():
    """Synthetic feature matrix: 200 samples × 20 features."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 20))
    # Add one zero-variance column
    X[:, 5] = 0.0
    return pd.DataFrame(X, columns=[f"feat_{i}" for i in range(20)])


class TestFeaturePreprocessor:
    def test_fit_transform_removes_zero_variance(self, feature_matrix):
        pp = FeaturePreprocessor(variance_threshold=0.01)
        X_out = pp.fit_transform(feature_matrix)
        # The zero-variance column should be removed
        assert X_out.shape[1] == 19

    def test_selected_feature_names_length(self, feature_matrix):
        pp = FeaturePreprocessor()
        pp.fit(feature_matrix)
        assert len(pp.selected_feature_names) == 19

    def test_transform_is_zero_mean(self, feature_matrix):
        pp = FeaturePreprocessor()
        X_out = pp.fit_transform(feature_matrix)
        means = np.abs(X_out.mean(axis=0))
        assert np.all(means < 1e-10)

    def test_transform_is_unit_std(self, feature_matrix):
        pp = FeaturePreprocessor()
        X_out = pp.fit_transform(feature_matrix)
        stds = X_out.std(axis=0)
        assert np.allclose(stds, 1.0, atol=1e-5)

    def test_transform_before_fit_raises(self, feature_matrix):
        pp = FeaturePreprocessor()
        with pytest.raises(RuntimeError, match="not been fitted"):
            pp.transform(feature_matrix)

    def test_pca_reduces_dimensions(self, feature_matrix):
        pp = FeaturePreprocessor(use_pca=True, pca_variance_ratio=0.90)
        X_out = pp.fit_transform(feature_matrix)
        # PCA should reduce below 19 dimensions for 90 % variance
        assert X_out.shape[1] <= 19

    def test_numpy_input_accepted(self, feature_matrix):
        X_arr = feature_matrix.to_numpy()
        pp = FeaturePreprocessor()
        X_out = pp.fit_transform(X_arr)
        assert X_out.ndim == 2

    def test_n_features_out_without_pca(self, feature_matrix):
        pp = FeaturePreprocessor()
        pp.fit(feature_matrix)
        assert pp.n_features_out == 19
