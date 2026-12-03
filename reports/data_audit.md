# Mendeley Dataset Audit

- **Dataset:** Students Attention Detection Dataset, V3
- **DOI:** 10.17632/smzggbnkd2.3
- **License:** CC BY 4.0
- **Audited on:** 2026-12-03
- **Source file:** `attention_detection_dataset_v3.csv`
- **Source SHA-256:** `b577cb262d35f8b4b31db3bcb4132e82ed09aca0514f430178f3d3959154e685`

## Shape and target

The file contains **6,244 rows** and **38 columns**.
The observed target column is `label` with values `[0, 1]`.
The project mapping is `0 = Attentive` and `1 = Inattentive`.
Class counts are `{'0': 3244, '1': 3000}`.

## Data quality

- Missing cells: **1,438**
- Exact duplicate rows: **1**
- Participant/session identifiers: not present in the listed columns.

## Runtime-compatible feature contract

The model input contains 29 derived columns:
`face_present`, `no_of_face`, `left_eye_x_rel`, `left_eye_y_rel`, `right_eye_x_rel`, `right_eye_y_rel`, `nose_tip_x_rel`, `nose_tip_y_rel`, `mouth_x_rel`, `mouth_y_rel`, `eye_distance_rel`, `nose_mouth_distance_rel`, `face_aspect_ratio`, `head_pitch`, `head_yaw`, `head_roll`, `pupil_left_x_rel`, `pupil_left_y_rel`, `pupil_right_x_rel`, `pupil_right_y_rel`, `gaze_on_screen`, `hand_count`, `left_hand_x`, `left_hand_y`, `right_hand_x`, `right_hand_y`, `hand_obj_interaction`, `phone_present`, `phone_conf`.

Excluded source feature families: raw frame pixel coordinates (`gazePoint_x/y`, `phone_loc_x/y`),
categorical gaze/head strings, and face width/height/area relative features. The 29-column runtime
contract derives compatible gaze, pupil, hand, and phone signals through the project's MediaPipe
adapters; it does not pass through the raw source pixel coordinates or categorical fields.
Face pose is included as pitch, yaw, and roll in degrees. Width/height/area relative features
remain excluded because the Mendeley frame resolution is not confirmed.

## Raw media and provenance

The public record lists processed CSV files; raw source videos are not listed.
The dataset is processed tabular feature data; it is not treated as raw video for re-extraction.

## Interpretation

Internal classifier metrics must not be presented as online-class video generalization metrics.
