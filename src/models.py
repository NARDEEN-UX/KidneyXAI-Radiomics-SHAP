"""
models.py
---------
Training and evaluation of multi-class kidney disease classifiers.

Supported algorithms
--------------------
* ``'random_forest'``  – RandomForestClassifier
* ``'xgboost'``        – XGBClassifier (gradient boosted trees)
* ``'svm'``            – SVC with RBF kernel (probability=True)

The ``KidneyClassifier`` wrapper provides a unified API for fitting,
prediction, cross-validation, and serialisation.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .data_loader import CLASS_NAMES

# Model registry – maps string keys to (class, default_kwargs)
_MODEL_REGISTRY: Dict[str, Tuple[type, Dict[str, Any]]] = {
    "random_forest": (
        RandomForestClassifier,
        {
            "n_estimators": 200,
            "max_depth": None,
            "min_samples_split": 2,
            "class_weight": "balanced",
            "random_state": 42,
            "n_jobs": -1,
        },
    ),
    "xgboost": (
        XGBClassifier,
        {
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "eval_metric": "mlogloss",
            "random_state": 42,
            "n_jobs": -1,
        },
    ),
    "svm": (
        SVC,
        {
            "kernel": "rbf",
            "C": 10.0,
            "gamma": "scale",
            "probability": True,
            "class_weight": "balanced",
            "random_state": 42,
        },
    ),
}


class KidneyClassifier:
    """Train and evaluate a kidney disease classifier.

    Parameters
    ----------
    algorithm : str, optional
        One of ``'random_forest'``, ``'xgboost'``, ``'svm'``.
        Defaults to ``'random_forest'``.
    model_params : dict, optional
        Additional or overriding hyperparameters for the chosen algorithm.
    """

    def __init__(
        self,
        algorithm: str = "random_forest",
        model_params: Optional[Dict[str, Any]] = None,
    ) -> None:
        algorithm = algorithm.lower()
        if algorithm not in _MODEL_REGISTRY:
            raise ValueError(
                f"Unknown algorithm '{algorithm}'. "
                f"Choose from: {list(_MODEL_REGISTRY.keys())}"
            )
        self.algorithm = algorithm
        cls, defaults = _MODEL_REGISTRY[algorithm]
        params = {**defaults, **(model_params or {})}
        self._model = cls(**params)
        self._is_fitted: bool = False

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "KidneyClassifier":
        """Fit the model on training data.

        Parameters
        ----------
        X_train, y_train : training features and integer labels
        X_val, y_val : optional validation set (used only for XGBoost early
            stopping when both are provided).
        """
        if self.algorithm == "xgboost" and X_val is not None:
            self._model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
        else:
            self._model.fit(X_train, y_train)
        self._is_fitted = True
        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predicted class indices."""
        self._check_fitted()
        return self._model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class-probability matrix, shape (n, 4)."""
        self._check_fitted()
        return self._model.predict_proba(X)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        split_name: str = "test",
    ) -> Dict[str, Any]:
        """Compute a comprehensive set of evaluation metrics.

        Parameters
        ----------
        X, y : feature matrix and integer labels
        split_name : label used in the returned dict (default ``'test'``).

        Returns
        -------
        dict
            ``accuracy``, ``balanced_accuracy``, ``f1_macro``,
            ``roc_auc_ovr``, ``confusion_matrix``,
            ``classification_report`` (str).
        """
        self._check_fitted()
        y_pred = self.predict(X)
        y_prob = self.predict_proba(X)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            auc = roc_auc_score(
                y, y_prob, multi_class="ovr", average="macro"
            )

        return {
            "split": split_name,
            "algorithm": self.algorithm,
            "accuracy": float(accuracy_score(y, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, y_pred)),
            "f1_macro": float(f1_score(y, y_pred, average="macro")),
            "roc_auc_ovr": float(auc),
            "confusion_matrix": confusion_matrix(y, y_pred),
            "classification_report": classification_report(
                y, y_pred, target_names=CLASS_NAMES
            ),
        }

    def cross_validate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_splits: int = 5,
    ) -> pd.DataFrame:
        """Run stratified k-fold cross-validation.

        Parameters
        ----------
        X, y : feature matrix and integer labels
        n_splits : number of CV folds (default 5)

        Returns
        -------
        pd.DataFrame
            Per-fold scores (accuracy, balanced_accuracy, f1_macro).
        """
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        scoring = {
            "accuracy": "accuracy",
            "balanced_accuracy": "balanced_accuracy",
            "f1_macro": "f1_macro",
        }
        results = cross_validate(
            self._model, X, y, cv=cv, scoring=scoring, return_train_score=False
        )
        df = pd.DataFrame(
            {
                "fold": range(1, n_splits + 1),
                "accuracy": results["test_accuracy"],
                "balanced_accuracy": results["test_balanced_accuracy"],
                "f1_macro": results["test_f1_macro"],
            }
        )
        return df

    # ------------------------------------------------------------------
    # Feature importance
    # ------------------------------------------------------------------

    def feature_importances(
        self, feature_names: Optional[List[str]] = None
    ) -> Optional[pd.Series]:
        """Return feature importances (tree-based models only).

        Parameters
        ----------
        feature_names : list of str, optional

        Returns
        -------
        pd.Series or None
            Sorted feature importances, or ``None`` for SVM.
        """
        self._check_fitted()
        if not hasattr(self._model, "feature_importances_"):
            return None
        imp = self._model.feature_importances_
        idx = feature_names if feature_names else list(range(len(imp)))
        series = pd.Series(imp, index=idx, name="importance").sort_values(
            ascending=False
        )
        return series

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Serialise the trained model to disk using joblib.

        Parameters
        ----------
        path : str or Path
            Destination file (e.g. ``models/rf_model.pkl``).
        """
        self._check_fitted()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._model, path)

    @classmethod
    def load(cls, path: str | Path, algorithm: str = "random_forest") -> "KidneyClassifier":
        """Load a previously saved model from disk.

        Parameters
        ----------
        path : str or Path
        algorithm : str
            The algorithm name corresponding to the saved model.

        Returns
        -------
        KidneyClassifier
        """
        instance = cls.__new__(cls)
        instance.algorithm = algorithm
        instance._model = joblib.load(path)
        instance._is_fitted = True
        return instance

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def model(self):
        """Direct access to the underlying sklearn/XGBoost estimator."""
        return self._model

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError(
                "Model has not been trained yet. Call fit() first."
            )
