"""
test_explainability.py
----------------------
Unit tests for src/explainability.py
"""

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

from src.models import KidneyClassifier
from src.explainability import SHAPExplainer


@pytest.fixture
def fitted_rf():
    """Return a fitted RandomForest KidneyClassifier on 4-class synthetic data."""
    X, y = make_classification(
        n_samples=200,
        n_features=15,
        n_informative=8,
        n_classes=4,
        n_clusters_per_class=1,
        random_state=0,
    )
    clf = KidneyClassifier(algorithm="random_forest")
    clf.fit(X, y)
    return clf, X, y


@pytest.fixture
def feature_names():
    return [f"feat_{i}" for i in range(15)]


class TestSHAPExplainer:
    def test_explain_returns_array(self, fitted_rf, feature_names, tmp_path):
        clf, X, y = fitted_rf
        exp = SHAPExplainer(clf, feature_names=feature_names, output_dir=tmp_path)
        shap_vals = exp.explain(X[:50])
        # For tree models, shap_values is a list of 4 arrays
        assert isinstance(shap_vals, (list, np.ndarray))

    def test_mean_abs_shap_shape(self, fitted_rf, feature_names, tmp_path):
        clf, X, y = fitted_rf
        exp = SHAPExplainer(clf, feature_names=feature_names, output_dir=tmp_path)
        exp.explain(X[:50])
        table = exp.mean_abs_shap()
        assert table.shape[1] == 5  # 4 classes + 'mean'
        assert len(table) == 15     # 15 features

    def test_mean_abs_shap_non_negative(self, fitted_rf, feature_names, tmp_path):
        clf, X, y = fitted_rf
        exp = SHAPExplainer(clf, feature_names=feature_names, output_dir=tmp_path)
        exp.explain(X[:50])
        table = exp.mean_abs_shap()
        assert (table.values >= 0).all()

    def test_plot_summary_creates_file(self, fitted_rf, feature_names, tmp_path):
        clf, X, y = fitted_rf
        exp = SHAPExplainer(clf, feature_names=feature_names, output_dir=tmp_path)
        exp.explain(X[:50])
        exp.plot_summary(class_idx=0, save=True)
        assert (tmp_path / "summary_normal.png").exists()

    def test_plot_bar_creates_file(self, fitted_rf, feature_names, tmp_path):
        clf, X, y = fitted_rf
        exp = SHAPExplainer(clf, feature_names=feature_names, output_dir=tmp_path)
        exp.explain(X[:50])
        exp.plot_bar(class_idx=1, save=True)
        assert (tmp_path / "bar_cyst.png").exists()

    def test_explain_before_call_raises(self, fitted_rf, feature_names, tmp_path):
        clf, X, y = fitted_rf
        exp = SHAPExplainer(clf, feature_names=feature_names, output_dir=tmp_path)
        with pytest.raises(RuntimeError, match="explain()"):
            exp.mean_abs_shap()

    def test_explain_accepts_dataframe(self, fitted_rf, feature_names, tmp_path):
        import pandas as pd
        clf, X, y = fitted_rf
        X_df = pd.DataFrame(X[:50], columns=feature_names)
        exp = SHAPExplainer(clf, feature_names=feature_names, output_dir=tmp_path)
        shap_vals = exp.explain(X_df)
        assert shap_vals is not None
