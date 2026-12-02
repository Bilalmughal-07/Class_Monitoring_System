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
from sklearn.metrics import auc, precision_recall_curve, roc_curve
from sklearn.model_selection import train_test_split

from src.data.feature_contract import TARGET_COLUMN, adapt_mendeley_features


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
    plt.rcParams.update({"font.size": 11, "figure.autolayout": True})

    # -------------------------------------------------------------
    # FIGURE 1: Confusion Matrices (Random Forest vs Logistic Regression)
    # -------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=300)
    models_to_plot = [
        ("Random Forest (Selected)", metrics["candidates"]["random_forest"]["confusion_matrix"]),
        ("Logistic Regression (Baseline)", metrics["candidates"]["logistic_regression"]["confusion_matrix"]),
    ]

    for idx, (title, cm_data) in enumerate(models_to_plot):
        ax = axes[idx]
        cm = np.array(cm_data)
        cax = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)

        classes = ["Attentive", "Inattentive"]
        tick_marks = np.arange(len(classes))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(classes, fontweight="semibold")
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(classes, fontweight="semibold")
        ax.set_title(title, fontsize=12, pad=10, fontweight="bold")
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
                    fontsize=11,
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
    # Recreate holdout for exact ROC computation
    raw_df = pd.read_csv(data_path).drop_duplicates().reset_index(drop=True)
    X = adapt_mendeley_features(raw_df)
    y = pd.to_numeric(raw_df[TARGET_COLUMN], errors="coerce").astype(int)

    _X_train, X_test, _y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = joblib.load(model_path)
    probs = pipeline.predict_proba(X_test)[:, 1]  # P(Inattentive, class 1)

    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_auc = auc(fpr, tpr)

    precision, recall, _ = precision_recall_curve(y_test, probs)
    pr_auc = auc(recall, precision)

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=300)

    # ROC Plot
    ax_roc.plot(fpr, tpr, color="#1f77b4", lw=2.5, label=f"Random Forest (AUC = {roc_auc:.3f})")
    ax_roc.plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle="--", label="Random Chance (AUC = 0.500)")
    ax_roc.set_xlim([0.0, 1.0])
    ax_roc.set_ylim([0.0, 1.05])
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)", fontweight="semibold")
    ax_roc.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontweight="semibold")
    ax_roc.set_title("Receiver Operating Characteristic (ROC)", fontsize=12, fontweight="bold")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(True, linestyle=":", alpha=0.6)

    # PR Plot
    ax_pr.plot(recall, precision, color="#2ca02c", lw=2.5, label=f"PR Curve (AUC = {pr_auc:.3f})")
    baseline_pr = y_test.sum() / len(y_test)
    ax_pr.plot([0, 1], [baseline_pr, baseline_pr], color="gray", lw=1.5, linestyle="--", label=f"Baseline ({baseline_pr:.2f})")
    ax_pr.set_xlim([0.0, 1.0])
    ax_pr.set_ylim([0.0, 1.05])
    ax_pr.set_xlabel("Recall", fontweight="semibold")
    ax_pr.set_ylabel("Precision", fontweight="semibold")
    ax_pr.set_title("Precision-Recall Curve", fontsize=12, fontweight="bold")
    ax_pr.legend(loc="lower left")
    ax_pr.grid(True, linestyle=":", alpha=0.6)

    roc_pr_file = figures_path / "roc_pr_curve.png"
    plt.savefig(roc_pr_file, bbox_inches="tight")
    plt.close()
    print(f"Generated {roc_pr_file}")

    # -------------------------------------------------------------
    # FIGURE 3: Feature Importance Ranking
    # -------------------------------------------------------------
    model = pipeline.named_steps["model"]
    imputer = pipeline.named_steps["imputer"]
    out_features = list(imputer.get_feature_names_out(pipeline.feature_names_in_))
    raw_importances = model.feature_importances_

    # Map missing indicator importances to their base features
    contract_importances = {name: 0.0 for name in pipeline.feature_names_in_}
    for name, imp in zip(out_features, raw_importances):
        base_name = name.replace("missingindicator_", "")
        if base_name in contract_importances:
            contract_importances[base_name] += float(imp)
        else:
            contract_importances[name] = float(imp)

    sorted_pairs = sorted(contract_importances.items(), key=lambda item: item[1])
    sorted_features = [p[0] for p in sorted_pairs]
    sorted_importances = np.array([p[1] for p in sorted_pairs])

    plt.figure(figsize=(9, 6), dpi=300)
    colors = plt.cm.viridis(np.linspace(0.2, 0.85, len(sorted_features)))
    bars = plt.barh(range(len(sorted_features)), sorted_importances, color=colors, edgecolor="black", linewidth=0.5)

    plt.yticks(range(len(sorted_features)), sorted_features, fontsize=9.5)
    plt.xlabel("Gini Feature Importance Weight", fontweight="bold", fontsize=11)
    plt.title("Random Forest Feature Importance (16 Frozen Features)", fontweight="bold", fontsize=12, pad=12)

    for bar, val in zip(bars, sorted_importances):
        plt.text(
            val + 0.002,
            bar.get_y() + bar.get_height() / 2,
            f"{val * 100:.2f}%",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color="#222222",
        )

    plt.xlim(0, max(sorted_importances) * 1.15)
    plt.grid(axis="x", linestyle=":", alpha=0.7)

    feat_file = figures_path / "feature_importance.png"
    plt.savefig(feat_file, bbox_inches="tight")
    plt.close()
    print(f"Generated {feat_file}")

    # -------------------------------------------------------------
    # FIGURE 4: Candidate Model Comparison
    # -------------------------------------------------------------
    rf_m = metrics["candidates"]["random_forest"]
    lr_m = metrics["candidates"]["logistic_regression"]

    metric_labels = ["Accuracy", "Balanced Acc", "Macro-F1", "Attentive F1", "Inattentive F1"]
    rf_scores = [
        rf_m["accuracy"],
        rf_m["balanced_accuracy"],
        rf_m["macro_f1"],
        rf_m["classification_report"]["Attentive"]["f1-score"],
        rf_m["classification_report"]["Inattentive"]["f1-score"],
    ]
    lr_scores = [
        lr_m["accuracy"],
        lr_m["balanced_accuracy"],
        lr_m["macro_f1"],
        lr_m["classification_report"]["Attentive"]["f1-score"],
        lr_m["classification_report"]["Inattentive"]["f1-score"],
    ]

    x = np.arange(len(metric_labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=300)
    rects1 = ax.bar(x - width / 2, [s * 100 for s in rf_scores], width, label="Random Forest (Selected)", color="#1f77b4", edgecolor="black", linewidth=0.5)
    rects2 = ax.bar(x + width / 2, [s * 100 for s in lr_scores], width, label="Logistic Regression", color="#aec7e8", edgecolor="black", linewidth=0.5)

    ax.set_ylabel("Score (%)", fontweight="semibold")
    ax.set_title("Candidate Algorithm Performance Benchmark (Internal Holdout)", fontweight="bold", fontsize=12, pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontweight="semibold")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle=":", alpha=0.7)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.1f}%",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    autolabel(rects1)
    autolabel(rects2)

    comp_file = figures_path / "model_comparison.png"
    plt.savefig(comp_file, bbox_inches="tight")
    plt.close()
    print(f"Generated {comp_file}")


if __name__ == "__main__":
    generate_figures()
