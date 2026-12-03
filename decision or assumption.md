# Decisions and Assumptions

This file records decisions made while planning or implementing the MVP. It exists so development can continue without repeatedly waiting for clarification, while keeping assumptions visible and reviewable.

## Current supersession notes (2026-12-04)

- D-012 records the historical 29-feature classifier decision. The runtime extractor still emits
  29 fields, but the public-data classifier now uses the 11-feature schema in
  `MODEL_FEATURE_NAMES`; see D-013 and `docs/feature_compatibility.md`.
- Pose, screen-gaze, hand, interaction, phone, and face-box features remain available to runtime
  logic but are excluded from classifier inputs because source/runtime parity is unverified.
- Temporary face tracks can associate observations across frames within a short processing
  session. They are anonymous, expire, and are not persistent identities or cross-session matches.
- Candidate selection and confidence calibration use validation rows; the selected model is
  evaluated on a locked row-wise test split. Neither result establishes unseen-participant or
  online-class video performance because Mendeley provides no participant/session IDs or raw video.
- No local participant recordings are used in the public-data branch.
- The current target is online classes analyzed from webcam/video-call footage. After validating
  this scope, extend to hybrid classrooms and then physical classrooms, with separate representative
  data and validation at each stage.
- See `TASK_LEDGER.md` and `docs/limitations.md` for current status; entries below preserve their
  historical context.

## D-001 — MVP starts with recorded classroom video

- **Date:** 2026-11-13
- **Decision:** The first working MVP will accept recorded classroom video as its input feed.
- **Reason:** Recorded input is easier to test, reproduce, debug, and evaluate than live streaming.
- **Impact:** The video-file processor becomes the reference implementation for later real-time mode.
- **Revisit:** Only after the recorded-video MVP passes its definition-of-done gate.

## D-002 — Final product supports recorded and real-time modes

- **Date:** 2026-11-13
- **Decision:** Real-time classroom-video support remains the final product goal, but it is an extension of the recorded-video MVP.
- **Reason:** Both modes must share the same feature contract, classifier, quality gate, and aggregation logic.
- **Impact:** No separate live-only model may be created.
- **Revisit:** After local live-stream feasibility is tested.

## D-003 — Binary training target with uncertainty rejection

- **Date:** 2026-11-13
- **Decision:** The model is trained for `Attentive` versus `Inattentive`. `Uncertain` is an application-level rejection state, not a standard training class.
- **Reason:** Uncertain describes insufficient evidence or unreliable input rather than a student behavior.
- **Impact:** The application must report confidence and coverage separately and must not count uncertain observations as inattentive.
- **Revisit:** Only if a sufficiently large, consistently annotated uncertain class is later collected.

## D-004 — No face recognition

- **Date:** 2026-11-13
- **Decision:** The system detects and analyzes visible faces anonymously. It does not identify students by name or maintain persistent identity across videos or sessions. Short-lived anonymous tracking across frames within one processing session is permitted for temporal logic.
- **Reason:** This matches the aggregate analytics goal and reduces privacy risk.
- **Impact:** Short-lived anonymous track labels may associate observations across frames inside
  one processing session; no face database, biometric template, or cross-session identity is
  permitted.
- **Revisit:** Not planned for this project.

## D-005 — Mendeley is processed-feature training data

- **Date:** 2026-11-13
- **Decision:** The Mendeley dataset is treated as a processed tabular feature dataset, not as a raw-video dataset.
- **Evidence:** The official record lists CSV files; raw videos are not listed as downloadable files.
- **Impact:** The team cannot re-run MediaPipe on the original Mendeley videos. Every training feature must be mapped to a reproducible inference feature.
- **Revisit:** If the authors publish raw videos or original frame data.

## D-006 — Filter Mendeley features to the runtime feature contract (historical baseline)

- **Date:** 2026-11-13
- **Decision:** The final model may use only features that the project’s MediaPipe/OpenCV inference pipeline can reproduce with matching semantics, units, and missing-value rules.
- **Reason:** The model must be valid when run on the project’s own recorded or real-time footage.
- **Impact:** At the time, phone, hand, pupil, and external gaze features were excluded. This exclusion was superseded after equivalent runtime extractors were implemented; see D-012.
- **Revisit:** During the dataset audit if a feature is proven reproducible.

## D-007 — Local footage is external validation data

- **Date:** 2026-11-13
- **Decision:** Own recorded classroom footage is used for validation, calibration, demonstration, and final external testing. It is not silently mixed into Mendeley training data.
- **Reason:** The project must measure transfer from processed Mendeley features to the intended classroom domain.
- **Impact:** The report must identify this as cross-domain evaluation and document the local labeling protocol.
- **Revisit:** If the team later collects enough local data for a separate fine-tuning experiment.

## A-001 — Target labels are observable attention-related behavior

- **Date:** 2026-11-13
- **Assumption:** `Attentive` and `Inattentive` are operational labels for observable behavior in the recorded context, not direct measurements of internal cognitive attention.
- **Reason:** Facial and pose features cannot conclusively establish a person’s mental state.
- **Impact:** The report, UI, slides, and demo must use cautious wording and include limitations.
- **Revisit:** Never remove this limitation; refine only the observable labeling protocol.

## A-002 — No raw-video re-extraction from Mendeley

- **Date:** 2026-11-13
- **Assumption:** Mendeley’s public Version 3 files are the available training source unless the official record changes.
- **Reason:** The current record lists CSV files and no raw webcam video.
- **Impact:** Feature equivalence and domain-shift validation are mandatory.
- **Revisit:** If raw source media becomes available.

## A-003 — Thresholds are calibrated on local validation footage

- **Date:** 2026-11-13
- **Decision:** Quality thresholds and the uncertainty probability threshold are selected on a labelled local validation set, not the final local test set.
- **Reason:** The Mendeley-to-webcam domain may shift probability calibration.
- **Impact:** Local validation and final test footage must be separated and frozen at different times. This target is not yet met: the current calibration file is based on the Mendeley holdout, not local footage.
- **Revisit:** If no local validation set can be collected; then use a documented conservative default and mark calibration as incomplete.

## A-004 — Temporary face indexes are not identity tracking

- **Date:** 2026-11-13
- **Decision:** The system may label faces within an individual frame or short processing window as `face_0`, `face_1`, etc.
- **Reason:** Structured records need a way to associate a prediction with a detected face in that frame.
- **Impact:** These indexes must not be persisted as student identifiers or matched across videos.
- **Revisit:** Not planned for this project.

## A-005 — MVP prioritizes correctness over live complexity

- **Date:** 2026-11-13
- **Decision:** Uploaded-video processing, real model inference, metrics, uncertainty, and reproducibility take priority over live WebRTC streaming.
- **Reason:** The recorded-video pipeline is the foundation and is easier to validate.
- **Impact:** Live streaming cannot delay the first working MVP.
- **Revisit:** After the recorded-video acceptance gate passes.

## A-006 — No fabricated final metrics

- **Date:** 2026-11-13
- **Decision:** Synthetic data may be used for smoke tests only. Final metrics require real Mendeley and/or labelled local data.
- **Reason:** Academic integrity and course requirements require truthful evaluation.
- **Impact:** If real data is missing, the agent must report the data blocker instead of claiming model success.
- **Revisit:** Not planned for this project.

## D-011 — Model A upgraded to 16 features (superseded by D-012 and D-013)

- **Date:** 2026-11-13
- **Decision:** The historical Model A used 16 features by adding `head_pitch`, `head_yaw`, and
  `head_roll` after the existing 13 face-geometry features.
- **Reason:** The Mendeley V3 dataset provides these pose columns, and the runtime already has
  an OpenCV `solvePnP` head-pose estimator using MediaPipe landmarks.
- **Units/order:** Pose values are degrees in pitch, yaw, roll order. The runtime preserves NaN
  when pose estimation fails so the existing median imputer and missing indicators can handle it.
- **Exclusions:** `face_width_rel`, `face_height_rel`, and `face_area_rel` are excluded because
  Mendeley frame resolution is not confirmed.
- **Scope:** This was the 16-feature baseline. D-012 recorded the historical 29-feature classifier; D-013 records the current 11-feature model input.
- **Uncertainty:** `Uncertain` remains a confidence/quality outcome, not a trained third class.

## D-010 — Live webcam is a separate Streamlit module

- **Date:** 2026-11-13
- **Decision:** Implement live webcam analysis in `src/live_camera/processor.py` with a separate Streamlit page at `pages/2_Live_Camera.py`.
- **Evidence/source:** User request; existing recorded-video pipeline and shared feature contract.
- **Alternatives considered:** Add live behavior directly to the recorded-video processor; create a separate live-only model.
- **Reason:** The live module can reuse the same MediaPipe feature extractor, saved classifier, uncertainty gate, and anonymous tracking while keeping recorded-video behavior stable.
- **Impact:** The live module must never retrain the model or create identity records. It requires `streamlit-webrtc` and `av` for execution.
- **Validation status:** Dependencies and unit tests are available; a real camera-enabled browser/WebRTC smoke test and hosted-network test remain pending.
- **Revisit condition:** If the WebRTC deployment target requires a different transport or browser configuration.

## D-007 — Runtime-compatible feature contract (historical 16-feature baseline)

- **Date:** 2026-11-13
- **Decision:** The historical baseline trained on the exact 16-feature runtime-compatible contract: the two presence/count
  fields, normalized eye/nose/mouth coordinates, eye distance, nose-mouth distance, face aspect
  ratio, and degree-valued `head_pitch`, `head_yaw`, and `head_roll`.
- **Evidence/source:** Audit of `attention_detection_dataset_v3.csv`; implementation in `src/data/feature_contract.py` and `data/manifests/feature_contract.json`.
- **Alternatives considered:** Use all 37 published features; use phone/hand/gaze/pupil features; use raw pixel coordinates.
- **Reason:** The application can reproduce normalized facial geometry from MediaPipe, but no equivalent runtime modules or reliable coordinate/unit contracts exist for the excluded families.
- **Impact:** This 16-feature decision was superseded by D-012 and D-013; 29 features remain in runtime extraction, and 11 enter the current classifier.
- **Validation status:** Training adapter and runtime adapter schema tests pass.
- **Revisit condition:** Only if an equivalent extractor is implemented and verified for an excluded family.

## D-008 — Historical internal split due absent group metadata (superseded by D-013)

- **Date:** 2026-11-13
- **Decision:** The historical internal evaluation used a stratified random 80/20 holdout, without claiming grouped or classroom-video generalization.
- **Evidence/source:** Audit found no participant/session identifier columns in the public V3 CSV.
- **Alternatives considered:** Fabricate groups; report grouped evaluation; omit all internal evaluation.
- **Reason:** A real holdout is useful for checking the training pipeline, but invented grouping would be invalid.
- **Impact:** Superseded by D-013's stratified 70/15/15 train/validation/test protocol.
- **Validation status:** Historical split; current metadata records the active split and its limits.
- **Revisit condition:** If labelled data with participant/session identifiers becomes available.

## D-009 — Environment pins follow verified workspace runtime

- **Date:** 2026-11-13
- **Decision:** Pin the currently verified Windows Python 3.14 package versions in `requirements.txt` and allow Python 3.11–3.14 in project metadata.
- **Evidence/source:** Successful imports and smoke tests for MediaPipe 1.2.3, OpenCV 5.0.0, scikit-learn 1.9.0, Streamlit 1.63.0, pytest, and ruff.
- **Alternatives considered:** Keep unverified older pins from the planning baseline; claim a Python 3.12 environment that is not installed.
- **Reason:** Reproducibility requires the manifest to describe the environment actually tested here.
- **Impact:** A future course machine on Python 3.11/3.12 must run the setup and compatibility checks before use.
- **Validation status:** `pytest`, `ruff`, compileall, and Streamlit startup pass in the workspace.
- **Revisit condition:** When the deployment target or Python version changes.

## D-012 — Historical 29-feature classifier contract

- **Date:** 2026-12-03
- **Decision:** At the time, the classifier used exactly the ordered 29 features in
  `src/data/feature_contract.py`.
- **Evidence/source:** The source adapters, model metadata, internal metrics, and feature-contract
  tests available on that date.
- **Reason:** The runtime now implements MediaPipe iris/gaze, hand, and object/phone signals in
  addition to face geometry and pose.
- **Impact:** Superseded for classifier inputs by D-013. The 29-feature runtime extraction schema
  remains active.
- **Validation status:** Historical decision; not current classifier configuration.
- **Revisit condition:** Not applicable; see D-013.

## D-013 — Public-data classifier schema and independent evaluation

- **Date:** 2026-12-04
- **Decision:** Train on the 11-feature model subset after applying a shared eye-centered
  transformation in the Mendeley and runtime adapters. Split public rows into stratified
  70/15/15 train, validation, and test partitions. Select candidates and calibrate confidence on
  validation only; report the selected model once on the untouched test partition.
- **Evidence/source:** `src/data/feature_contract.py`, `src/ml/training.py`,
  `scripts/calibrate_model_thresholds.py`, focused tests, and generated model metadata.
- **Reason:** The processed public dataset has no video or participant IDs, and several source
  signals do not have verified runtime equivalents. Conservative feature selection limits
  unsupported training-serving claims.
- **Impact:** Runtime still extracts 29 fields, but only 11 enter the classifier. Public-data
  metrics are row-wise processed-feature results and do not establish camera-domain performance.
- **Validation status:** 52 tests pass; Ruff and compileall pass. Camera-domain validation remains
  open and no local participant footage is used.
- **Revisit condition:** When consented data with session/participant IDs and matching runtime
  feature extraction is available for grouped validation.

## Template for new entries

```text
## D-XXX or A-XXX — Short title

- **Date:** YYYY-MM-DD
- **Decision/assumption:**
- **Evidence/source:**
- **Reason:**
- **Alternatives considered:**
- **Impact:**
- **Validation status:**
- **Revisit condition:**
```
