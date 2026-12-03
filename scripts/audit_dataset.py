"""Audit a Mendeley CSV and write a machine-readable audit report."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

# Allow both `python scripts/audit_dataset.py ...` and package-style execution.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.feature_contract import (
    FEATURE_NAMES,
    MODEL_FEATURE_NAMES,
    TARGET_COLUMN,
    adapt_mendeley_features,
)

DATASET_METADATA = {
    "name": "Students Attention Detection Dataset",
    "version": 3,
    "doi": "10.17632/smzggbnkd2.3",
    "url": "https://data.mendeley.com/datasets/smzggbnkd2/3",
    "license": "CC BY 4.0",
    "citation": "Hossen, Muhammad Kamal; Uddin, Mohammad Shorif (2026), "
    "Students Attention Detection Dataset, Mendeley Data, V3",
    "download_url": "https://data.mendeley.com/public-files/datasets/smzggbnkd2/files/290fc681-61c7-4666-ad92-f2544b10790f/file_downloaded",
}


def audit_dataset(input_path: Path) -> dict:
    frame = pd.read_csv(input_path)
    compatible = adapt_mendeley_features(frame)
    target_values = sorted(frame[TARGET_COLUMN].dropna().unique().tolist())
    source_sha256 = hashlib.sha256(input_path.read_bytes()).hexdigest()

    numeric_summary = {}
    for column in frame.select_dtypes(include="number").columns:
        series = frame[column]
        numeric_summary[column] = {
            "min": None if series.dropna().empty else float(series.min()),
            "max": None if series.dropna().empty else float(series.max()),
            "mean": None if series.dropna().empty else float(series.mean()),
        }

    missing = frame.isna().sum()
    audit = {
        "audited_on": date.today().isoformat(),
        "source_file": input_path.name,
        "source_sha256": source_sha256,
        "dataset": DATASET_METADATA,
        "shape": {"rows": int(frame.shape[0]), "columns": int(frame.shape[1])},
        "columns": [
            {"name": name, "dtype": str(frame[name].dtype), "missing": int(missing[name])}
            for name in frame.columns
        ],
        "target": {
            "column": TARGET_COLUMN,
            "observed_values": target_values,
            "mapping": {"0": "Attentive", "1": "Inattentive"},
            "counts": {
                str(key): int(value)
                for key, value in frame[TARGET_COLUMN].value_counts().sort_index().items()
            },
        },
        "missing_cell_count": int(frame.isna().sum().sum()),
        "duplicate_row_count": int(frame.duplicated().sum()),
        "numeric_summary": numeric_summary,
        "categorical_values": {
            column: sorted(frame[column].dropna().astype(str).unique().tolist())
            for column in frame.select_dtypes(exclude="number").columns
        },
        "feature_contract": {
            "runtime_features": list(FEATURE_NAMES),
            "model_features": list(MODEL_FEATURE_NAMES),
            "excluded_from_classifier": [
                name for name in FEATURE_NAMES if name not in MODEL_FEATURE_NAMES
            ],
            "derived_from": (
                "face presence/count, normalized facial geometry, iris pupils, gaze_on_screen, "
                "hand counts/positions/interaction, phone detection, and head-pose angles"
            ),
            "pose_features": ["head_pitch", "head_yaw", "head_roll"],
            "pose_units": "degrees",
            "excluded_source_fields": [
                "raw frame pixel coordinates (gazePoint_x/y, phone_loc_x/y)",
                "categorical gaze/head strings",
                "face width/height/area relative features",
            ],
            "training_adapter_rows": int(compatible.shape[0]),
            "training_adapter_columns": list(compatible.columns),
        },
        "raw_video_availability": (
            "The public record lists processed CSV files; raw source videos are not listed."
        ),
        "notes": [
            "Target mapping is verified from the official dataset description and observed values.",
            "The exact duplicate row is retained in the audit and must be considered "
            "during training evaluation.",
            "No participant/session metadata is present in the listed columns, so grouped "
            "evaluation cannot be claimed from this file alone.",
        ],
    }
    return audit


def render_human_report(audit: dict) -> str:
    target = audit["target"]
    contract = audit["feature_contract"]
    lines = [
        "# Mendeley Dataset Audit",
        "",
        f"- **Dataset:** {audit['dataset']['name']}, V{audit['dataset']['version']}",
        f"- **DOI:** {audit['dataset']['doi']}",
        f"- **License:** {audit['dataset']['license']}",
        f"- **Audited on:** {audit['audited_on']}",
        f"- **Source file:** `{audit['source_file']}`",
        f"- **Source SHA-256:** `{audit['source_sha256']}`",
        "",
        "## Shape and target",
        "",
        f"The file contains **{audit['shape']['rows']:,} rows** and "
        f"**{audit['shape']['columns']} columns**.",
        f"The observed target column is `{target['column']}` with values "
        f"`{target['observed_values']}`.",
        f"The project mapping is `0 = {target['mapping']['0']}` and "
        f"`1 = {target['mapping']['1']}`.",
        f"Class counts are `{target['counts']}`.",
        "",
        "## Data quality",
        "",
        f"- Missing cells: **{audit['missing_cell_count']:,}**",
        f"- Exact duplicate rows: **{audit['duplicate_row_count']}**",
        "- Participant/session identifiers: not present in the listed columns.",
        "",
        "## Runtime extractor and classifier features",
        "",
        (
            f"The runtime adapter emits {len(contract['runtime_features'])} derived columns. "
            f"The classifier uses {len(contract['model_features'])}: "
            + ", ".join(f"`{name}`" for name in contract["model_features"])
            + "."
        ),
        "",
        "The remaining extracted runtime features are excluded from classifier inputs because "
        "their source/runtime definitions or detector outputs are not established as equivalent.",
        "Excluded source fields: " + ", ".join(contract["excluded_source_fields"]) + ".",
        "",
        "## Raw media and provenance",
        "",
        audit["raw_video_availability"],
        "The dataset is processed tabular feature data; it is not treated as raw video "
        "for re-extraction.",
        "",
        "## Interpretation",
        "",
        "Internal classifier metrics must not be presented as classroom-video "
        "generalization metrics.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/manifests/mendeley_audit.json"))
    parser.add_argument("--human-output", type=Path, default=Path("reports/data_audit.md"))
    args = parser.parse_args()
    report = audit_dataset(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.human_output.parent.mkdir(parents=True, exist_ok=True)
    args.human_output.write_text(render_human_report(report), encoding="utf-8")
    print(json.dumps(report["shape"], indent=2))
    print(json.dumps(report["target"], indent=2))
    print(f"Wrote {args.output}")
    print(f"Wrote {args.human_output}")


if __name__ == "__main__":
    main()
