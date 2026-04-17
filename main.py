#!/usr/bin/env python
"""
main.py
-------
End-to-end pipeline for kidney disease diagnosis using radiomic features
and SHAP-based explainability.

Usage
-----
    python main.py --data_dir path/to/dataset [options]

Dataset layout expected
-----------------------
    <data_dir>/
        Normal/   *.jpg | *.png | ...
        Cyst/     ...
        Stone/    ...
        Tumor/    ...

Options
-------
    --data_dir      Root directory of the CT image dataset (required)
    --output_dir    Where results (models, plots, metrics) are saved
                    (default: outputs/)
    --algorithm     Classifier: random_forest | xgboost | svm
                    (default: random_forest)
    --img_size      Image resize dimension, e.g. 128 for 128×128
                    (default: 224)
    --max_per_class Cap images per class for quick experiments
    --cv            Run 5-fold cross-validation after training
    --all_models    Train all three classifiers and compare
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_loader import KidneyDataLoader, CLASS_NAMES
from src.feature_extraction import RadiomicFeatureExtractor
from src.preprocessing import FeaturePreprocessor
from src.models import KidneyClassifier
from src.explainability import SHAPExplainer
from src.visualization import (
    plot_confusion_matrix,
    plot_roc_curves,
    plot_feature_importance,
    plot_class_distribution,
    save_metrics_table,
)

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Pipeline helpers
# ---------------------------------------------------------------------------

def extract_features(
    loader: KidneyDataLoader,
    extractor: RadiomicFeatureExtractor,
    split: str,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Load images for a split, extract features, return (X, y)."""
    if verbose:
        print(f"  Extracting features for {split} split …", end=" ", flush=True)
    t0 = time.time()
    images, labels, _ = loader.load_split(split)
    df = extractor.extract_batch(images, labels)
    X = df.drop(columns=["label"]).to_numpy(dtype=float)
    y = df["label"].to_numpy(dtype=int)
    if verbose:
        print(f"done ({len(y)} samples, {time.time() - t0:.1f}s)")
    return X, y


def run_pipeline(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # 1. Load dataset                                                      #
    # ------------------------------------------------------------------ #
    print("\n[1/6] Loading dataset …")
    loader = KidneyDataLoader(
        data_dir=args.data_dir,
        img_size=(args.img_size, args.img_size),
        grayscale=True,
        max_per_class=args.max_per_class,
    )
    dist_df = loader.get_class_distribution()
    print(dist_df.to_string(index=False))

    fig_dist = plot_class_distribution(
        dist_df,
        output_path=output_dir / "class_distribution.png",
    )
    plt.close(fig_dist)

    # ------------------------------------------------------------------ #
    # 2. Extract radiomic features                                         #
    # ------------------------------------------------------------------ #
    print("\n[2/6] Extracting radiomic features …")
    extractor = RadiomicFeatureExtractor()
    X_train_raw, y_train = extract_features(loader, extractor, "train")
    X_val_raw, y_val = extract_features(loader, extractor, "val")
    X_test_raw, y_test = extract_features(loader, extractor, "test")
    feature_names = extractor.feature_names
    print(f"  Feature vector size: {len(feature_names)}")

    # ------------------------------------------------------------------ #
    # 3. Preprocessing                                                     #
    # ------------------------------------------------------------------ #
    print("\n[3/6] Preprocessing features …")
    preprocessor = FeaturePreprocessor()
    X_train = preprocessor.fit_transform(X_train_raw)
    X_val = preprocessor.transform(X_val_raw)
    X_test = preprocessor.transform(X_test_raw)
    selected_names = preprocessor.selected_feature_names or feature_names
    print(f"  Features after variance filtering: {X_train.shape[1]}")

    # ------------------------------------------------------------------ #
    # 4. Train model(s)                                                    #
    # ------------------------------------------------------------------ #
    print("\n[4/6] Training classifier(s) …")
    algorithms = ["random_forest", "xgboost", "svm"] if args.all_models else [args.algorithm]
    all_metrics = []

    for algo in algorithms:
        print(f"  → {algo} …", end=" ", flush=True)
        t0 = time.time()
        clf = KidneyClassifier(algorithm=algo)
        clf.fit(X_train, y_train, X_val, y_val)
        print(f"done ({time.time() - t0:.1f}s)")

        # Evaluate
        metrics = clf.evaluate(X_test, y_test, split_name="test")
        metrics["val_accuracy"] = clf.evaluate(X_val, y_val, split_name="val")["accuracy"]
        all_metrics.append(metrics)

        print(
            f"    Test accuracy:          {metrics['accuracy']:.4f}\n"
            f"    Balanced accuracy:      {metrics['balanced_accuracy']:.4f}\n"
            f"    Macro F1:               {metrics['f1_macro']:.4f}\n"
            f"    ROC-AUC (OvR macro):    {metrics['roc_auc_ovr']:.4f}"
        )
        print(f"\n  Classification report:\n{metrics['classification_report']}")

        # Save model
        model_path = output_dir / "models" / f"{algo}_model.pkl"
        clf.save(model_path)

        # Save metrics
        save_metrics_table(
            metrics,
            output_path=output_dir / "metrics" / f"{algo}_metrics.csv",
        )

        # Confusion matrix
        fig_cm = plot_confusion_matrix(
            metrics["confusion_matrix"],
            title=f"Confusion Matrix – {algo.replace('_', ' ').title()}",
            output_path=output_dir / "plots" / f"{algo}_confusion_matrix.png",
        )
        plt.close(fig_cm)

        # ROC curves
        y_prob = clf.predict_proba(X_test)
        fig_roc = plot_roc_curves(
            y_test,
            y_prob,
            title=f"ROC Curves – {algo.replace('_', ' ').title()}",
            output_path=output_dir / "plots" / f"{algo}_roc_curves.png",
        )
        plt.close(fig_roc)

        # Feature importance (tree models)
        imp = clf.feature_importances(selected_names)
        if imp is not None:
            fig_imp = plot_feature_importance(
                imp,
                title=f"Feature Importance – {algo.replace('_', ' ').title()}",
                output_path=output_dir / "plots" / f"{algo}_feature_importance.png",
            )
            plt.close(fig_imp)

        # Optional cross-validation
        if args.cv:
            print(f"  Running 5-fold CV for {algo} …", end=" ", flush=True)
            t0 = time.time()
            X_all = np.vstack([X_train, X_val, X_test])
            y_all = np.concatenate([y_train, y_val, y_test])
            cv_df = clf.cross_validate(X_all, y_all, n_splits=5)
            print(f"done ({time.time() - t0:.1f}s)")
            print(f"  CV accuracy: {cv_df['accuracy'].mean():.4f} ± {cv_df['accuracy'].std():.4f}")
            cv_df.to_csv(output_dir / "metrics" / f"{algo}_cv_results.csv", index=False)

        # ---------------------------------------------------------------- #
        # 5. SHAP explainability                                            #
        # ---------------------------------------------------------------- #
        if algo in ("random_forest", "xgboost"):
            print(f"\n[5/6] Computing SHAP values for {algo} …")
            shap_dir = output_dir / "shap" / algo
            explainer = SHAPExplainer(clf, feature_names=selected_names, output_dir=shap_dir)

            # Use at most 500 test samples for SHAP speed
            n_shap = min(500, X_test.shape[0])
            shap_vals = explainer.explain(X_test[:n_shap])

            # Generate plots for all classes
            for class_idx in range(len(CLASS_NAMES)):
                fig_s = explainer.plot_summary(class_idx=class_idx, save=True)
                plt.close(fig_s)
                fig_b = explainer.plot_bar(class_idx=class_idx, save=True)
                plt.close(fig_b)
                if n_shap > 0:
                    fig_w = explainer.plot_waterfall(sample_idx=0, class_idx=class_idx, save=True)
                    plt.close(fig_w)

            # Save mean |SHAP| table
            shap_table = explainer.mean_abs_shap()
            shap_table.to_csv(shap_dir / "mean_abs_shap.csv")
            print(f"  SHAP plots saved to {shap_dir}")

    # ------------------------------------------------------------------ #
    # 6. Summary                                                           #
    # ------------------------------------------------------------------ #
    print("\n[6/6] Summary of results")
    summary_rows = []
    for m in all_metrics:
        summary_rows.append(
            {
                "Algorithm": m["algorithm"],
                "Accuracy": f"{m['accuracy']:.4f}",
                "Bal. Accuracy": f"{m['balanced_accuracy']:.4f}",
                "Macro F1": f"{m['f1_macro']:.4f}",
                "ROC-AUC (OvR)": f"{m['roc_auc_ovr']:.4f}",
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False))
    summary_df.to_csv(output_dir / "metrics" / "summary.csv", index=False)
    print(f"\nAll outputs saved to: {output_dir.resolve()}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="KidneyXAI Radiomics-SHAP pipeline"
    )
    parser.add_argument("--data_dir", required=True, help="Root CT image directory")
    parser.add_argument("--output_dir", default="outputs", help="Output directory")
    parser.add_argument(
        "--algorithm",
        default="random_forest",
        choices=["random_forest", "xgboost", "svm"],
    )
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--max_per_class", type=int, default=None)
    parser.add_argument("--cv", action="store_true", help="Run cross-validation")
    parser.add_argument("--all_models", action="store_true", help="Train all models")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)
