"""Train the saved classifier from an audited Mendeley CSV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ml.training import train_and_save


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/attentiveness_pipeline.joblib"))
    parser.add_argument("--metadata", type=Path, default=Path("models/model_metadata.json"))
    parser.add_argument(
        "--metrics", type=Path, default=Path("reports/metrics/internal_metrics.json")
    )
    args = parser.parse_args()
    result = train_and_save(
        args.input,
        model_path=args.model,
        metadata_path=args.metadata,
        metrics_path=args.metrics,
    )
    print(f"Selected model by validation macro-F1: {result['selected_model']}")
    for name, metrics in result["candidates"].items():
        print(
            f"{name} validation: accuracy={metrics['accuracy']:.4f}, "
            f"balanced_accuracy={metrics['balanced_accuracy']:.4f}, "
            f"macro_f1={metrics['macro_f1']:.4f}"
        )
    test = result["test"]
    print(
        "Selected model test: "
        f"accepted_macro_f1={test['accepted_metrics']['macro_f1']:.4f}, "
        f"all_rows_macro_f1={test['all_rows']['macro_f1']:.4f}, "
        f"coverage={test['coverage']:.4f}, "
        f"confidence_threshold={test['confidence_threshold']:.2f}"
    )


if __name__ == "__main__":
    main()
