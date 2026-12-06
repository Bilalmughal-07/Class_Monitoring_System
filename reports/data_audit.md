# Mendeley Dataset Audit

- **Dataset:** Students Attention Detection Dataset, V3
- **DOI:** 10.17632/smzggbnkd2.3
- **License:** CC BY 4.0
- **Audited on:** 2026-12-04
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

## Runtime extractor and classifier features

The runtime adapter emits 29 derived columns. The classifier uses 11: `face_present`, `no_of_face`, `nose_tip_x_rel`, `nose_tip_y_rel`, `mouth_x_rel`, `mouth_y_rel`, `nose_mouth_distance_rel`, `pupil_left_x_rel`, `pupil_left_y_rel`, `pupil_right_x_rel`, `pupil_right_y_rel`.

The remaining extracted runtime features are excluded from classifier inputs because their source/runtime definitions or detector outputs are not established as equivalent.
Excluded source fields: raw frame pixel coordinates (gazePoint_x/y, phone_loc_x/y), categorical gaze/head strings, face width/height/area relative features.

## Raw media and provenance

The public record lists processed CSV files; raw source videos are not listed.
The dataset is processed tabular feature data; it is not treated as raw video for re-extraction.

## Interpretation

Internal classifier metrics must not be presented as classroom-video generalization metrics.
