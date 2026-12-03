"""Generate visual evaluation artifacts for model report and presentation slides."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Add project root to sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, precision_recall_curve, roc_curve
from sklearn.pipeline import Pipeline

from src.data.feature_contract import (
    MODEL_FEATURE_NAMES,
    TARGET_COLUMN,
    adapt_mendeley_features,
)
from src.ml.training import stratified_train_validation_test_split


def generate_figures(
    *,
    data_path: str | Path = "data/external/attention_detection_dataset_v3.csv",
    model_path: str | Path = "models/attentiveness_pipeline.joblib",
    metrics_path: str | Path = "reports/metrics/internal_metrics.json",
    figures_dir: str | Path = "reports/figures",
) -> None:
    figures_path = Path(figures_dir)
    figures_path.mkdir(parents=True, exist_ok=True)

    # 1. Load metrics JSON
    with open(metrics_path, encoding="utf-8") as f:
        metrics = json.load(f)

    # Set clean styling
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    plt.rcParams.update({"font.size": 10.5, "figure.autolayout": True})

    # -------------------------------------------------------------
    # FIGURE 1: Confusion Matrices (All Candidate Models)
    # -------------------------------------------------------------
    candidates_meta = [
        ("logistic_regression", "Logistic Regression (Validation)"),
        ("random_forest", "Random Forest (Validation)"),
        ("hist_gradient_boosting", "HistGradientBoosting (Validation)"),
    ]
    available_models = [
        (
            key,
            f"{label} (Selected)" if key == metrics["selected_model"] else label,
        )
        for key, label in candidates_meta
        if key in metrics["candidates"]
    ]
    fig, axes = plt.subplots(1, len(available_models), figsize=(5.2 * len(available_models), 4.8), dpi=300)
    if len(available_models) == 1:
        axes = [axes]

    for ax, (key, title) in zip(axes, available_models):
        cm = np.array(metrics["candidates"][key]["confusion_matrix"])
        cax = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)

        classes = ["Attentive", "Inattentive"]
        tick_marks = np.arange(len(classes))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(classes, fontweight="semibold")
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(classes, fontweight="semibold")
        ax.set_title(title, fontsize=11.5, pad=10, fontweight="bold")
        ax.set_xlabel("Predicted Label", fontweight="semibold")
        ax.set_ylabel("True Ground Truth", fontweight="semibold")

        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = cm[i, j]
                total_in_class = cm[i].sum()
                pct = (val / total_in_class) * 100
                ax.text(
                    j,
                    i,
                    f"{val:,}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color="white" if val > thresh else "black",
                    fontsize=10.5,
                    fontweight="bold",
                )
        ax.grid(False)

    cm_file = figures_path / "confusion_matrix.png"
    plt.savefig(cm_file, bbox_inches="tight")
    plt.close()
    print(f"Generated {cm_file}")

    # -------------------------------------------------------------
    # FIGURE 2: ROC & Precision-Recall Curves
    # -------------------------------------------------------------
    raw_df = pd.read_csv(data_path).drop_duplicates().reset_index(drop=True)
    X = adapt_mendeley_features(raw_df).loc[:, MODEL_FEATURE_NAMES]
    y = pd.to_numeric(raw_df[TARGET_COLUMN], errors="coerce").astype(int)

    X_train, y_train, X_validation, y_validation, _X_test, _y_test = (
        stratified_train_validation_test_split(X, y, random_state=42)
    )

    selected_pipe = joblib.load(model_path)
    lr_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
    ]).fit(X_train, y_train)
    hgb_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("model", HistGradientBoostingClassifier(max_iter=300, max_depth=8, learning_rate=0.06, random_state=42)),
    ]).fit(X_train, y_train)

    curves = [
        (selected_pipe, f"Selected ({metrics['selected_model']})", "#1f77b4", "-"),
        (hgb_pipe, "HistGradientBoosting", "#2ca02c", "-."),
        (lr_pipe, "Logistic Regression", "#ff7f0e", ":"),
    ]
    if metrics["selected_model"] == "hist_gradient_boosting":
        curves[1] = (hgb_pipe, "HistGradientBoosting (Selected)", "#2ca02c", "-.")

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)
    for pipe, label, color, style in curves:
        probs = pipe.predict_proba(X_validation)[:, 1]
        fpr, tpr, _ = roc_curve(y_validation, probs)
        roc_auc = auc(fpr, tpr)
        ax_roc.plot(fpr, tpr, color=color, lw=2.2, linestyle=style, label=f"{label} (AUC = {roc_auc:.3f})")

        precision, recall, _ = precision_recall_curve(y_validation, probs)
        pr_auc = auc(recall, precision)
        ax_pr.plot(recall, precision, color=color, lw=2.2, linestyle=style, label=f"{label} (AUC = {pr_auc:.3f})")

    ax_roc.plot([0, 1], [0, 1], color="gray", lw=1.2, linestyle="--", label="Random Chance (AUC = 0.500)")
    ax_roc.set_xlim([0.0, 1.0])
    ax_roc.set_ylim([0.0, 1.05])
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)", fontweight="semibold")
    ax_roc.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontweight="semibold")
    ax_roc.set_title("Validation ROC", fontsize=12, fontweight="bold")
    ax_roc.legend(loc="lower right", fontsize=9)
    ax_roc.grid(True, linestyle=":", alpha=0.6)

    baseline_pr = y_validation.sum() / len(y_validation)
    ax_pr.plot([0, 1], [baseline_pr, baseline_pr], color="gray", lw=1.2, linestyle="--", label=f"Baseline ({baseline_pr:.2f})")
    ax_pr.set_xlim([0.0, 1.0])
    ax_pr.set_ylim([0.0, 1.05])
    ax_pr.set_xlabel("Recall", fontweight="semibold")
    ax_pr.set_ylabel("Precision", fontweight="semibold")
    ax_pr.set_title("Validation Precision-Recall Curve", fontsize=12, fontweight="bold")
    ax_pr.legend(loc="lower left", fontsize=9)
    ax_pr.grid(True, linestyle=":", alpha=0.6)

    roc_pr_file = figures_path / "roc_pr_curve.png"
    plt.savefig(roc_pr_file, bbox_inches="tight")
    plt.close()
    print(f"Generated {roc_pr_file}")

    # -------------------------------------------------------------
    # FIGURE 3: Feature Importance Ranking (Classifier Features)
    # -------------------------------------------------------------
    model = selected_pipe.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        from sklearn.ensemble import RandomForestClassifier
        rf_fallback = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", RandomForestClassifier(n_estimators=300, max_depth=16, min_samples_leaf=2, min_samples_split=4, class_weight="balanced", random_state=42, n_jobs=-1)),
        ]).fit(X_train, y_train)
        imputer = rf_fallback.named_steps["imputer"]
        model = rf_fallback.named_steps["model"]
        feat_names_in = rf_fallback.feature_names_in_
    else:
        imputer = selected_pipe.named_steps["imputer"]
        feat_names_in = selected_pipe.feature_names_in_

    out_features = list(imputer.get_feature_names_out(feat_names_in))
    raw_importances = model.feature_importances_

    contract_importances = {name: 0.0 for name in feat_names_in}
    for name, imp in zip(out_features, raw_importances):
        base_name = name.replace("missingindicator_", "")
        if base_name in contract_importances:
            contract_importances[base_name] += float(imp)
        else:
            contract_importances[name] = float(imp)

    sorted_pairs = sorted(contract_importances.items(), key=lambda item: item[1])
    sorted_features = [p[0] for p in sorted_pairs]
    sorted_importances = np.array([p[1] for p in sorted_pairs])

    plt.figure(figsize=(9.5, 8.2), dpi=300)
    colors = plt.cm.viridis(np.linspace(0.2, 0.85, len(sorted_features)))
    bars = plt.barh(range(len(sorted_features)), sorted_importances, color=colors, edgecolor="black", linewidth=0.5)

    plt.yticks(range(len(sorted_features)), sorted_features, fontsize=9)
    plt.xlabel("Gini Feature Importance Weight", fontweight="bold", fontsize=11)
    plt.title(
        f"Public-Data Model Feature Importance ({len(feat_names_in)} Features)",
        fontweight="bold",
        fontsize=12,
        pad=12,
    )

    for bar, val in zip(bars, sorted_importances):
        plt.text(
            val + 0.002,
            bar.get_y() + bar.get_height() / 2,
            f"{val * 100:.2f}%",
            va="center",
            ha="left",
            fontsize=8,
            fontweight="bold",
            color="#222222",
        )

    plt.xlim(0, max(sorted_importances) * 1.16)
    plt.grid(axis="x", linestyle=":", alpha=0.7)

    feat_file = figures_path / "feature_importance.png"
    plt.savefig(feat_file, bbox_inches="tight")
    plt.close()
    print(f"Generated {feat_file}")

    # -------------------------------------------------------------
    # FIGURE 4: Candidate Model Comparison
    # -------------------------------------------------------------
    metric_labels = ["Accuracy", "Balanced Acc", "Macro-F1", "ROC-AUC", "PR-AUC"]
    x = np.arange(len(metric_labels))
    n_cands = len(available_models)
    width = 0.25 if n_cands >= 3 else 0.35
    palette = {"logistic_regression": "#aec7e8", "random_forest": "#1f77b4", "hist_gradient_boosting": "#2ca02c"}

    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=300)
    for idx, (key, title) in enumerate(available_models):
        m = metrics["candidates"][key]
        scores = [
            m["accuracy"] * 100,
            m["balanced_accuracy"] * 100,
            m["macro_f1"] * 100,
            m.get("roc_auc", 0.0) * 100,
            m.get("pr_auc", 0.0) * 100,
        ]
        offset = (idx - (n_cands - 1) / 2.0) * width
        rects = ax.bar(x + offset, scores, width, label=title, color=palette.get(key, "#666666"), edgecolor="black", linewidth=0.5)
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.1f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    ax.set_ylabel("Score (%)", fontweight="semibold")
    ax.set_title(
        f"Validation Model Comparison ({len(MODEL_FEATURE_NAMES)} Features)",
        fontweight="bold",
        fontsize=12,
        pad=26,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontweight="semibold")
    ax.set_ylim(0, 108)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=len(available_models), frameon=True)
    ax.grid(axis="y", linestyle=":", alpha=0.7)

    comp_file = figures_path / "model_comparison.png"
    plt.savefig(comp_file, bbox_inches="tight")
    plt.close()
    print(f"Generated {comp_file}")


if __name__ == "__main__":
    generate_figures()
