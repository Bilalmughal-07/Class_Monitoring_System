# Limitations and validation status

## Model and data limitations

- The current intended domain is online classes captured through webcam or video-call footage.
  After online-class validation, hybrid classrooms are the next extension and physical classrooms
  follow; neither is currently a validated use case.
- The labels describe visible behavior, not a person's internal cognitive state.
- Mendeley V3 is processed online-learning feature data. It has no participant/session IDs, so
  grouped evaluation is unavailable and its holdout scores do not establish online-class video
  generalization.
- The runtime extractor exposes 29 features, but the public-data classifier uses an 11-feature
  subset with a shared eye-centered coordinate transform. Synthetic contract tests do not establish
  detector-level parity or real-video performance; see `docs/feature_compatibility.md`.
- `Uncertain` is an application-level rejection result, not a third trained class. It must not be
  reported as inattentive.
- `gaze_on_screen`, hand/phone association, pose, and visual quality are imperfect proxies and can
  fail under occlusion, unusual camera placement, low resolution, lighting changes, or multiple
  nearby people.
- Confidence threshold 0.60 is selected from validation probabilities subject to at least 80%
  validation coverage. Runtime face quality remains configured separately because the public
  processed-feature data does not contain a compatible quality score.

## Validation status in this workspace

- Training and evaluation on this branch use only the public Mendeley CSV; no locally recorded
  participant footage is used.
- Candidate selection and confidence calibration use validation rows. The selected model is
  evaluated on the separate 937-row row-wise test split. Because the source lacks participant/session
  IDs, this still is not an independent participant-level evaluation.
- Local processed run outputs are present under `reports/runs/` and demonstrate pipeline
  execution, artifact generation, and playback encoding. They are unlabelled and therefore do
  not establish camera-video accuracy, external accuracy, or final acceptance.
- Consent, independent annotation agreement, participant/session separation, and a frozen external
  test set must be recorded before reporting local validation metrics.

## Deployment and use limitations

- Asset bootstrap and public STUN configuration are implemented, but a successful public
  Streamlit Community Cloud deployment has not been verified in this repository.
- Local camera-enabled browser/WebRTC smoke testing and multi-laptop operation have been reported
  successful by the group. Public Streamlit Community Cloud deployment and hosted-network
  operation remain unverified.
- Do not use the system for attendance, grading, discipline, ranking, or individual performance
  decisions. Do not add face recognition, names, biometric templates, or persistent identity.
