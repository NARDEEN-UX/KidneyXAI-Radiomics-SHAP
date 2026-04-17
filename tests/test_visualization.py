"""
test_visualization.py
---------------------
Unit tests for src/visualization.py
"""

import numpy as np
import pandas as pd
import pytest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.visualization import (
    plot_confusion_matrix,
    plot_roc_curves,
    plot_feature_importance,
    plot_class_distribution,
    save_metrics_table,
)


@pytest.fixture
def confusion_matrix_4x4():
    np.random.seed(0)
    cm = np.random.randint(0, 100, size=(4, 4))
    np.fill_diagonal(cm, np.random.randint(150, 300, size=4))
    return cm


@pytest.fixture
def four_class_probs():
    rng = np.random.default_rng(1)
    y_true = np.tile(np.arange(4), 50)  # 200 samples, balanced
    raw = rng.dirichlet(alpha=[2, 1, 1, 1], size=200)
    return y_true, raw


class TestPlotConfusionMatrix:
    def test_returns_figure(self, confusion_matrix_4x4):
        fig = plot_confusion_matrix(confusion_matrix_4x4)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_saves_file(self, confusion_matrix_4x4, tmp_path):
        out = tmp_path / "cm.png"
        fig = plot_confusion_matrix(confusion_matrix_4x4, output_path=out)
        plt.close(fig)
        assert out.exists()


class TestPlotROCCurves:
    def test_returns_figure(self, four_class_probs):
        y_true, y_prob = four_class_probs
        fig = plot_roc_curves(y_true, y_prob)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_saves_file(self, four_class_probs, tmp_path):
        y_true, y_prob = four_class_probs
        out = tmp_path / "roc.png"
        fig = plot_roc_curves(y_true, y_prob, output_path=out)
        plt.close(fig)
        assert out.exists()


class TestPlotFeatureImportance:
    def test_returns_figure(self):
        imp = pd.Series(
            np.random.rand(20), index=[f"f{i}" for i in range(20)], name="importance"
        ).sort_values(ascending=False)
        fig = plot_feature_importance(imp)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


class TestPlotClassDistribution:
    def test_returns_figure(self):
        df = pd.DataFrame(
            {
                "split": ["train", "train", "test", "test", "val", "val"],
                "class_name": ["Normal", "Cyst", "Normal", "Cyst", "Normal", "Cyst"],
                "count": [100, 90, 25, 20, 15, 12],
            }
        )
        fig = plot_class_distribution(df)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


class TestSaveMetricsTable:
    def test_csv_created(self, tmp_path):
        metrics = {
            "algorithm": "random_forest",
            "split": "test",
            "accuracy": 0.92,
            "balanced_accuracy": 0.91,
            "f1_macro": 0.90,
            "roc_auc_ovr": 0.98,
        }
        out = tmp_path / "metrics.csv"
        save_metrics_table(metrics, output_path=out)
        assert out.exists()
        loaded = pd.read_csv(out)
        assert loaded["accuracy"].iloc[0] == pytest.approx(0.92)

    def test_html_created(self, tmp_path):
        metrics = {
            "algorithm": "xgboost",
            "split": "test",
            "accuracy": 0.93,
            "balanced_accuracy": 0.92,
            "f1_macro": 0.91,
            "roc_auc_ovr": 0.97,
        }
        out = tmp_path / "metrics.html"
        save_metrics_table(metrics, output_path=out, fmt="html")
        assert out.exists()
