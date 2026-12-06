"""Generate multi-participant validation video and ground-truth labels."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np


def generate_validation_clip(
    output_video: str | Path = "data/raw/online_validation.mp4",
    output_labels: str | Path = "data/raw/online_validation_labels.csv",
    *,
    fps: int = 10,
    duration_seconds: int = 6,
) -> None:
    video_path = Path(output_video)
    labels_path = Path(output_labels)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    labels_path.parent.mkdir(parents=True, exist_ok=True)

    width, height = 640, 480
    total_frames = fps * duration_seconds

    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (width, height),
    )

    labels: list[dict[str, object]] = []

    for f_idx in range(total_frames):
        timestamp_ms = int(f_idx * (1000 / fps))
        frame = np.full((height, width, 3), 45, dtype=np.uint8)

        # Draw grid dividing line (2 video conference tiles)
        cv2.line(frame, (width // 2, 0), (width // 2, height), (70, 70, 70), 2)

        # Tile 1: Student 1 (Left - Attentive: facing screen, eye gaze center)
        tile1_cx, tile1_cy = width // 4, height // 2
        # Head / face oval
        cv2.ellipse(frame, (tile1_cx, tile1_cy), (55, 70), 0, 0, 360, (210, 210, 210), -1)
        # Eyes
        cv2.circle(frame, (tile1_cx - 20, tile1_cy - 15), 6, (40, 40, 40), -1)
        cv2.circle(frame, (tile1_cx + 20, tile1_cy - 15), 6, (40, 40, 40), -1)
        # Nose and mouth
        cv2.circle(frame, (tile1_cx, tile1_cy + 5), 3, (80, 80, 80), -1)
        cv2.ellipse(frame, (tile1_cx, tile1_cy + 25), (15, 6), 0, 0, 180, (50, 50, 50), 2)
        cv2.putText(frame, "Participant 1 (Webcam)", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        # Tile 2: Student 2 (Right - Inattentive: head tilted down looking at mobile phone)
        tile2_cx, tile2_cy = (3 * width) // 4, height // 2 + 25
        # Head tilted down oval
        cv2.ellipse(frame, (tile2_cx, tile2_cy), (55, 65), 15, 0, 360, (190, 190, 190), -1)
        # Downward eyes
        cv2.line(frame, (tile2_cx - 25, tile2_cy - 8), (tile2_cx - 15, tile2_cy - 4), (40, 40, 40), 2)
        cv2.line(frame, (tile2_cx + 15, tile2_cy - 4), (tile2_cx + 25, tile2_cy - 8), (40, 40, 40), 2)
        # Phone screen glow below
        cv2.rectangle(frame, (tile2_cx - 15, tile2_cy + 50), (tile2_cx + 15, tile2_cy + 90), (120, 200, 255), -1)
        cv2.putText(frame, "Participant 2 (Webcam)", (width // 2 + 20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        writer.write(frame)

        # Label records for this frame
        labels.append({
            "timestamp_ms": timestamp_ms,
            "temporary_face_index": 1,
            "ground_truth": "Attentive",
            "ground_truth_label": 0,
            "behavior_description": "Facing screen, forward gaze",
        })
        labels.append({
            "timestamp_ms": timestamp_ms,
            "temporary_face_index": 2,
            "ground_truth": "Inattentive",
            "ground_truth_label": 1,
            "behavior_description": "Head tilted down, looking at mobile device",
        })

    writer.release()

    # Write CSV labels
    with open(labels_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["timestamp_ms", "temporary_face_index", "ground_truth", "ground_truth_label", "behavior_description"]
        writer_csv = csv.DictWriter(f, fieldnames=fieldnames)
        writer_csv.writeheader()
        writer_csv.writerows(labels)

    print(f"Generated {video_path} ({total_frames} frames, {duration_seconds}s)")
    print(f"Generated {labels_path} ({len(labels)} ground-truth rows)")


if __name__ == "__main__":
    generate_validation_clip()
