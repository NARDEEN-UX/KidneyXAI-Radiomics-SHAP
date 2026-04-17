"""
test_models.py
--------------
Unit tests for src/models.py
"""

import numpy as np
import pytest
from sklearn.datasets import make_classification

from src.models import KidneyClassifier


@pytest.fixture
def synthetic_data():
    """400-sample, 20-feature 4-class dataset."""
    X, y = make_classification(
        n_samples=400,
        n_features=20,
        n_informative=10,
        n_classes=4,
        n_clusters_per_class=1,
        random_state=42,
    )
    split = 320
    return X[:split], y[:split], X[split:], y[split:]


@pytest.mark.parametrize("algo", ["random_forest", "xgboost", "svm"])
class TestKidneyClassifier:
    def test_fit_predict(self, synthetic_data, algo):
        X_tr, y_tr, X_te, y_te = synthetic_data
        clf = KidneyClassifier(algorithm=algo)
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        assert preds.shape == (len(y_te),)
        assert set(np.unique(preds)).issubset({0, 1, 2, 3})

    def test_predict_proba_shape(self, synthetic_data, algo):
        X_tr, y_tr, X_te, y_te = synthetic_data
        clf = KidneyClassifier(algorithm=algo)
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)
        assert proba.shape == (len(y_te), 4)
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)

    def test_evaluate_keys(self, synthetic_data, algo):
        X_tr, y_tr, X_te, y_te = synthetic_data
        clf = KidneyClassifier(algorithm=algo)
        clf.fit(X_tr, y_tr)
        metrics = clf.evaluate(X_te, y_te)
        for key in ("accuracy", "balanced_accuracy", "f1_macro", "roc_auc_ovr"):
            assert key in metrics
            assert 0.0 <= metrics[key] <= 1.0

    def test_predict_before_fit_raises(self, synthetic_data, algo):
        X_tr, y_tr, X_te, y_te = synthetic_data
        clf = KidneyClassifier(algorithm=algo)
        with pytest.raises(RuntimeError, match="not been trained"):
            clf.predict(X_te)

    def test_save_load(self, synthetic_data, algo, tmp_path):
        X_tr, y_tr, X_te, y_te = synthetic_data
        clf = KidneyClassifier(algorithm=algo)
        clf.fit(X_tr, y_tr)
        path = tmp_path / f"{algo}_model.pkl"
        clf.save(path)
        clf2 = KidneyClassifier.load(path, algorithm=algo)
        np.testing.assert_array_equal(clf.predict(X_te), clf2.predict(X_te))


class TestFeatureImportances:
    def test_tree_models_return_series(self, synthetic_data):
        X_tr, y_tr, X_te, y_te = synthetic_data
        for algo in ("random_forest", "xgboost"):
            clf = KidneyClassifier(algorithm=algo)
            clf.fit(X_tr, y_tr)
            imp = clf.feature_importances()
            assert imp is not None
            assert len(imp) == X_tr.shape[1]

    def test_svm_returns_none(self, synthetic_data):
        X_tr, y_tr, X_te, y_te = synthetic_data
        clf = KidneyClassifier(algorithm="svm")
        clf.fit(X_tr, y_tr)
        assert clf.feature_importances() is None


class TestInvalidAlgorithm:
    def test_raises_on_unknown_algorithm(self):
        with pytest.raises(ValueError, match="Unknown algorithm"):
            KidneyClassifier(algorithm="neural_network")


class TestCrossValidation:
    def test_cv_returns_dataframe(self, synthetic_data):
        X_tr, y_tr, X_te, y_te = synthetic_data
        clf = KidneyClassifier(algorithm="random_forest")
        clf.fit(X_tr, y_tr)
        X_all = np.vstack([X_tr, X_te])
        y_all = np.concatenate([y_tr, y_te])
        cv_df = clf.cross_validate(X_all, y_all, n_splits=3)
        assert len(cv_df) == 3
        assert "accuracy" in cv_df.columns
