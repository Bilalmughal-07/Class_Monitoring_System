# Methodology

## Intended use scope

The current target is online classes analyzed from recorded webcam/video-call footage or a
connected browser webcam. The app does not integrate directly with conferencing platforms.
Hybrid classrooms are a later extension and physical classrooms follow only after separate data
collection and validation. Neither is currently validated.

## Dataset and evaluation split

Training uses the Mendeley Students Attention Detection Dataset V3 (DOI
`10.17632/smzggbnkd2.3`, CC BY 4.0), a processed-feature CSV rather than raw video. It contains
6,244 records; one exact duplicate is removed, leaving 6,243 rows. The target mapping is
`0 = Attentive`, `1 = Inattentive`.

The shared deterministic split is stratified and row-wise: 4,370 training rows, 936 validation
rows, and 937 test rows, using random states 42 and 43. Candidate models are fitted only on the
training rows. Model selection and confidence-threshold calibration use validation rows. The
selected model is evaluated once on the untouched test rows and remains fitted on the training
partition. Median imputation and missing-value indicators are fitted inside each training
pipeline.

The source has no participant/session identifiers. Therefore, the split cannot prevent records
from the same person or session appearing in multiple partitions, and these processed-feature
metrics do not establish performance on webcam recordings or unseen participants.

## Feature compatibility audit

The runtime extractor retains a 29-column output schema, but the classifier uses only 11 features:

`face_present`, `no_of_face`, `nose_tip_x_rel`, `nose_tip_y_rel`, `mouth_x_rel`,
`mouth_y_rel`, `nose_mouth_distance_rel`, and the four pupil coordinates.

Both adapters transform the four eye/nose/mouth anchors into the same local coordinate frame:
x follows the eye line toward image-right, y is perpendicular and oriented toward the nose, and
distances are scaled by inter-eye distance. Runtime MediaPipe coordinates are converted to frame
pixels first. The two pupil centers are ordered by local x position. Missing or invalid pupil
estimates remain `NaN` for pipeline imputation.

Pose, face-box geometry, screen-gaze, hand, interaction, and phone-confidence features remain
available to runtime behavior but are excluded from classifier inputs because their source and
runtime definitions or detector outputs are not demonstrably equivalent. Synthetic contract tests
verify that both adapters apply the same coordinate formula; they do not prove detector-level
parity or camera-domain performance. See `docs/feature_compatibility.md` for the per-feature
decisions.

## Model selection and current metrics

The pipeline compares balanced Logistic Regression, Random Forest, and HistGradientBoosting.
Candidates are ranked by validation macro-F1, then balanced accuracy. The Random Forest is
selected. A confidence threshold of 0.60 is selected from validation probabilities while
requiring at least 80% validation coverage. The runtime face-quality threshold is configured
separately; the processed CSV cannot calibrate it.

Current results are generated in `reports/metrics/internal_metrics.json`:

| Evaluation | Accuracy | Balanced accuracy | Macro-F1 | Coverage |
|---|---:|---:|---:|---:|
| Random Forest validation, default 0.50 decision boundary | 0.8141 | 0.8109 | 0.8116 | 100% |
| Validation after 0.60 confidence rejection | 0.8553 | 0.8522 | 0.8533 | 81.94% |
| Locked test, all rows at 0.50 decision boundary | 0.8004 | 0.7992 | 0.7997 | 100% |
| Locked test, accepted rows at 0.60 | 0.8404 | 0.8390 | 0.8396 | 83.56% |

These are internal row-wise processed-feature results, not online-class video metrics. The
test-set result is reported once after model and threshold selection; it must not be used to
retune the model or threshold.

## Runtime decisions and limitations

The application combines classifier probability with face quality and behavioral rules for blink
state, head pose, gaze, and phone detections. `Uncertain` is a rejection outcome, not a trained
class, and is not counted as inattentive. The classifier's reported score does not validate those
separate runtime cues. Alerts are not a current feature; results are aggregate trends for instructor
review.
