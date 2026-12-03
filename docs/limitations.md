# Limitations and validation status

## Model and data limitations

- The current intended domain is online classes captured through webcam or video-call footage.
  After online-class validation, hybrid classrooms are the next extension and physical classrooms
  follow; neither is currently a validated use case.
- The labels describe visible behavior, not a person's internal cognitive state.
- Mendeley V3 is processed online-learning feature data. It has no participant/session IDs, so
  grouped evaluation is unavailable and its holdout scores do not establish online-class video
  generalization.
- The runtime and training features share names and order, but source and runtime measurement
  semantics may still differ. The 29-feature model needs evaluation on independent, labelled
  recordings before real-world performance claims are justified.
- `Uncertain` is an application-level rejection result, not a third trained class. It must not be
  reported as inattentive.
- `gaze_on_screen`, hand/phone association, pose, and visual quality are imperfect proxies and can
  fail under occlusion, unusual camera placement, low resolution, lighting changes, or multiple
  nearby people.

## Validation status in this workspace

- `data/raw/online_validation.mp4` and `data/raw/online_validation_labels.csv` are present locally.
  The label file spans 0–5,900 ms for two temporary face indexes. This short labeled sample is not
  evidence of a complete, independently annotated 30–60 second evaluation.
- The current `config/calibration.json` threshold sweep uses the 1,249-row Mendeley holdout, not
  the local video labels. Because the same holdout informs the threshold sweep, treat the swept
  figures as internal calibration results rather than an independent final test.
- No processed run output is currently present under `reports/runs/` beyond its placeholder.
  Local-video performance, external accuracy, and final acceptance therefore remain unverified.
- Consent, independent annotation agreement, participant/session separation, and a frozen external
  test set must be recorded before reporting local validation metrics.

## Deployment and use limitations

- Asset bootstrap and public STUN configuration are implemented, but a successful public
  Streamlit Community Cloud deployment has not been verified in this repository.
- A real camera-enabled browser/WebRTC smoke test and multi-laptop demonstration still require
  environment-specific verification.
- Do not use the system for attendance, grading, discipline, ranking, or individual performance
  decisions. Do not add face recognition, names, biometric templates, or persistent identity.
