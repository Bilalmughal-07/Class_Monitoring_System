# Methodology

## Intended use scope

The current target is online classes analyzed from recorded webcam/video-call footage or a
connected browser webcam. The app does not integrate directly with conferencing platforms.
After online-class validation, hybrid classrooms are the next extension and physical classrooms
follow. Neither is a current validated use case; each needs representative data and separate
evaluation.

## Dataset and split

Training uses the Mendeley Students Attention Detection Dataset V3 (DOI
`10.17632/smzggbnkd2.3`, CC BY 4.0), an audited processed-feature CSV rather than raw video. The
source contains 6,244 rows and 38 columns; one exact duplicate is removed, leaving 6,243 usable
rows. The label mapping is `0 = Attentive`, `1 = Inattentive`. The dataset has no participant or
session identifiers, so grouped evaluation is unavailable.

Training uses a stratified random 80/20 split (4,994 train, 1,249 holdout; random state 42).
Imputation is fitted inside the training pipeline with median values and missing indicators. All
reported classifier metrics are internal processed-feature holdout metrics, not online-class video
performance.

## Feature contract

Model A uses the frozen, ordered 29-feature contract in `src/data/feature_contract.py`: 16 face
presence/count, normalized facial geometry, and pose features; four normalized iris coordinates;
`gaze_on_screen`; five hand features; and `hand_obj_interaction`, `phone_present`, and `phone_conf`.
The Mendeley and runtime adapters map to this same schema. Runtime vision uses MediaPipe Face,
Hand, and Object Detector tasks; OpenCV `solvePnP` supplies runtime pose angles. Missing estimates
remain missing for the model imputer rather than being made to look like zero.

## Model selection and current metrics

The saved pipeline compares balanced Logistic Regression, Random Forest, and HistGradientBoosting.
Random Forest is selected by macro-F1, then balanced accuracy. The current saved metrics
(`reports/metrics/internal_metrics.json`) are:

| Candidate | Accuracy | Balanced accuracy | Macro-F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8903 | 0.8887 | 0.8897 | 0.9175 | 0.8944 |
| Random Forest (selected) | 0.9175 | 0.9177 | 0.9174 | 0.9254 | 0.8910 |
| HistGradientBoosting | 0.9159 | 0.9160 | 0.9158 | 0.9240 | 0.8876 |

The selected model's Brier score is 0.0784 and log loss is 0.3002. The threshold sweep in
`config/calibration.json` is also calculated on the 1,249-row internal holdout; it is not external
camera calibration. At the configured confidence threshold 0.60, it reports 0.9220 accuracy,
0.9219 macro-F1, and 0.9856 coverage.

## Runtime decision and aggregation

The application combines model probability with face quality and behavioral rules for blink state,
neutral-pose calibration, head pose, gaze, and phone detections. `Uncertain` is a rejection outcome,
not a trained class. It is not counted as inattentive. Reliable-only rates divide attentive or
inattentive predictions by accepted predictions; coverage divides accepted predictions by detected
face observations. The live and offline entry points use shared tracking and prediction behavior.
