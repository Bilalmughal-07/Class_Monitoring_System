# Methodology

## Training data

The implementation uses Mendeley Data, *Students Attention Detection Dataset*, V3,
DOI `10.17632/smzggbnkd2.3`, licensed CC BY 4.0. The public record describes 6,244 records and
38 columns with `label=0` as attentive and `label=1` as inattentive. The local audit is stored in
`data/manifests/mendeley_audit.json`.

The source is processed feature data from online-learning webcam streams, not raw videos. The
model therefore uses only a filtered, runtime-reproducible subset: face presence/count and
normalized facial geometry. Features from hands, phone detection, gaze, pupil tracking, and
categorical head pose are excluded.

## Model

The training script removes exact duplicate rows, creates a stratified 80/20 holdout, imputes
missing values with median values plus missing indicators, and compares balanced Logistic
Regression with balanced Random Forest. The selected model is the candidate with highest macro-F1
and then balanced accuracy. The complete pipeline is saved in
`models/attentiveness_pipeline.joblib` with metadata in `models/model_metadata.json`.

The current internal holdout result for the selected Random Forest is accuracy 0.7150, balanced
accuracy 0.7140, and macro-F1 0.7141. These metrics describe processed-feature classification and
must not be presented as classroom-video performance.

## Runtime decision

For each sampled face, the application computes model probabilities and applies a quality score and
confidence threshold. Low-quality or low-confidence observations become `Uncertain`; they are not
counted as `Inattentive`. Aggregate attentive/inattentive rates use only accepted predictions, and
coverage is accepted predictions divided by detected face observations.
