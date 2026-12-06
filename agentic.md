# Agentic Implementation Log

> **Historical record:** Entries below document work from November 2026 and are not the current
> implementation status. Use `TASK_LEDGER.md`, `README.md`, and `docs/limitations.md` for the
> current 29-feature implementation, latest verification, and remaining acceptance gates.

This document is the execution record for the autonomous implementation of the MVP described in
`MVP_Agentic_Development_Plan.md`. It records observed state, decisions, commands, evidence,
failures, fixes, and the next gate. It must remain aligned with the task ledger and decision log.

## Operating contract

- Follow the plan's phase order and acceptance gates.
- Do not fabricate data, metrics, screenshots, or completion claims.
- Do not implement face recognition, identity persistence, or student naming.
- Do not train on features that the inference extractor cannot reproduce.
- Keep private data and generated artifacts out of Git.
- When a dependency or data source is unavailable, record the blocker and continue with safe
  code-level work that does not pretend the missing gate passed.

## Current run

- **Date:** 2026-11-13
- **Phase:** 7 — Real-video inference and UI verification; final labelled-validation gate remains open
- **Observed repository state:** Planning documents existed; application source, tests, and runtime
  structure were absent. No official dataset was present under `data/external/`.
- **Current objective:** Run the supplied local video through the frozen pipeline and Streamlit UI,
  inspect the saved output, and keep the distinction between inference evidence and labelled
  performance evaluation explicit.

## Completed implementation

1. Created the repository structure required by the plan.
2. Added `requirements.txt`, `pyproject.toml`, `.gitignore`, Streamlit configuration, and YAML
   runtime settings.
3. Added `src/config.py` with configuration validation, including a hard rejection of identity
   persistence or recognition settings.
4. Added anonymous prediction and aggregation contracts:
   - `src/ml/predict.py`
   - `src/analytics/aggregator.py`
5. Added a Streamlit shell that accepts video files but deliberately does not emit placeholder
   predictions before a real model exists.
6. Added initial tests for settings, uncertainty handling, aggregation, and the stable prediction
   record schema.
7. Added `TASK_LEDGER.md` and this implementation log.

## Verification history

### Loop 1 — Bootstrap verification

- Command: `python -m compileall -q app.py src tests`
- Result: passed.
- Command: `python -m pytest -q`
- Initial result: 3 passed, 1 failed.
- Failure: aggregate constructor used display labels (`Attentive`, `Inattentive`, `Uncertain`)
  as dataclass keyword names.
- Fix: explicitly map display labels to lowercase dataclass fields.
- Second result: implementation logic passed; one assertion failed due to floating-point equality.
- Fix: compare coverage with `pytest.approx`.
- Environment note: `ruff` command is not installed in the current interpreter environment.

## Data and model gate

The official Mendeley V3 CSV was downloaded from the public record into the git-ignored
`data/external/` directory. The audit found 6,244 rows, 38 columns, target counts of 3,244
attentive (`0`) and 3,000 inattentive (`1`), 1,438 missing cells, and one exact duplicate row.
The public record lists processed CSV files and no raw source videos. The upgraded runtime
contract uses exactly 16 features: the original 13 face-presence/normalized-geometry features
plus dataset-provided/runtime-compatible `head_pitch`, `head_yaw`, and `head_roll` in degrees.
Hand, phone, gaze, pupil, and unconfirmed frame-size-relative features remain excluded.

A real Random Forest pipeline was trained after duplicate removal and a stratified 80/20 holdout.
It was selected over Logistic Regression by macro-F1/balanced accuracy. The saved internal metrics
are processed-feature metrics only and do not demonstrate classroom-video generalization.

MediaPipe 1.2.3 and OpenCV 5.0.0 are installed. The official Face Landmarker task asset is present
locally. The blank-video end-to-end smoke test passes, but no consented labelled classroom MP4 is
present yet, so the local validation/calibration and final MVP acceptance gates remain open.

## Next action

1. Obtain consented local classroom-style footage and create separate validation and final-test
   annotations.
2. Calibrate quality/confidence thresholds on validation only.
3. Run `scripts/run_video_analysis.py` on the frozen final-test clip.
4. Verify the browser flow after the UI refresh and confirm all four required output groups.
5. Complete the final QA gate and document evidence.

## Implementation evidence — 2026-11-13

- Dataset source: Mendeley V3 public CSV `attention_detection_dataset_v3.csv`; SHA-256 is recorded by the download check and the audit source is documented in `data/manifests/mendeley_audit.json`.
- Feature contract: `src/data/feature_contract.py` and `data/manifests/feature_contract.json`; human-readable dataset audit: `reports/data_audit.md`.
- Model artifact: `models/attentiveness_pipeline.joblib`; metadata: `models/model_metadata.json`.
- Historical 13-feature internal metrics: Random Forest selected with accuracy `0.7150`, balanced
  accuracy `0.7140`, and macro-F1 `0.7141` on the stratified holdout after removing one duplicate.
- Video artifacts: `src/pipeline/video_processor.py` and `scripts/run_video_analysis.py` write a full-duration annotated MP4, browser-safe preview PNG, face-level prediction CSV, time-window summary CSV, per-face summary CSV, overall summary JSON, and manifest.
- Overlay contract: every sampled visible face receives a temporary `Face N` label, bounding box, state, confidence estimate, and uncertainty reason when applicable; short-term IoU matching keeps labels stable within the current uploaded video only.
- UI: `app.py` invokes the real processor, displays upload metadata and processing progress, shows overall distribution versus reliable-only rate and coverage, renders timeline charts, shows per-face summaries with a privacy warning, and provides downloads for all required artifacts.
- Verification: `python -m pytest -q` → 16 passed; `python -m ruff check .` → all checks passed; compileall passed; Streamlit AppTest passed with `run(timeout=30)`; blank-MP4 no-face and positive-path pipeline smoke tests passed; valid-face extractor and diagnostic head-pose tests passed.

## Supplied-video implementation run — 2026-11-13

- Input discovered at `data/raw/WIN_20250927_16_12_59_Pro.mp4` (the requested
  `data/raw/sample_video` directory was not present). OpenCV metadata: 1280×720, 105 frames,
  approximately 30.09 FPS, and 3.49 seconds.
- Offline run command: `python scripts/run_video_analysis.py data/raw/WIN_20250927_16_12_59_Pro.mp4 --output-dir reports/runs/sample_video`.
- Default runtime settings: 2 FPS sampling, 0.60 confidence threshold, and 0.50 minimum
  face-quality score.
- Saved artifacts: `reports/runs/sample_video/annotated.mp4`, `preview.png`, `predictions.csv`,
  `window_summary.csv`, `face_summary.csv`, `summary.json`, and `manifest.json`.
- Observed manifest: 105 frames processed, 7 sampled, 11 face observations, 6 valid predictions,
  5 uncertain observations, 54.5% coverage, 54.5% attentive across all observations, 45.5%
  uncertain across all observations, 100.0% attentive among accepted predictions, and 0.0%
  inattentive among accepted predictions. These are model outputs for this clip, not accuracy
  metrics, because the clip has no ground-truth labels.
- Summary values: average 1.57 visible faces per sampled frame, maximum 2, two temporary face
  tracks, average face quality 0.728, and 57.1% of sampled frames containing multiple faces.
- The prediction CSV includes timestamps, temporary face IDs, bounding boxes, both class
  probabilities, confidence, prediction, quality score, uncertainty reason, and aggregate inclusion.
- The time-window CSV includes all-observation class distribution, reliable-only attentive rate,
  coverage, visible-face count, confidence, and quality. For this 3.49-second clip the single
  5-second window covers the complete video.

## Streamlit import incident — 2026-11-13

- Symptom: the browser showed `ImportError: cannot import name 'read_video_metadata' from
  src.pipeline.video_processor` even though the source file contained the function.
- Diagnosis: a long-running Streamlit process from before the reporting changes was still bound to
  port 8503 and repeatedly reused stale imported modules. A fresh shell import succeeded, while
  the server log also showed the same stale-cache symptom for `classify_probability_with_reason`.
- Fix: stopped the exact stale Python listener on port 8503, started a clean server with
  `python -m streamlit run app.py --server.headless true --server.port 8503`, and verified the
  local endpoint returned HTTP 200 with Streamlit content.

## Mobile live-camera HTTPS fix — 2026-11-13

- Symptom: the phone reported `navigate.mediaDevices is undefined` because the live-camera page
  was opened over plain HTTP. Mobile browsers require a secure context for camera access.
- Implementation: added `scripts/create_local_tls_cert.py`, ignored `.streamlit/certs/`, documented
  the HTTPS launch command, and added the `cryptography` runtime dependency used by the local
  certificate helper.
- Certificate: generated a 30-day self-signed certificate for LAN IP `192.168.100.233`.
- Runtime: restarted Streamlit with `--server.sslCertFile` and `--server.sslKeyFile`; the local
  HTTPS endpoint returned HTTP 200 when checked with an unverified TLS client.
- User action: open `https://192.168.100.233:8503` on the phone, accept the local certificate
  warning, open **Live Camera**, and grant camera permission. The phone and laptop must remain on
  the same Wi-Fi network.

## Live webcam performance and recording — 2026-11-13

- Added `live` settings in `config/settings.yaml`: 30 FPS inference, 640-pixel inference width,
  10 maximum faces, 5 FPS recording, one pending video frame, and a one-second latency target.
- `src/live_camera/processor.py` now keeps MediaPipe and the trained model loaded for the session,
  resizes only inference copies, batches all valid face features into one `predict_proba` call per
  inference frame, runs inference in a bounded latest-only worker, reuses the latest annotations on
  skipped frames, converts stale results to `Uncertain`, and records incoming/inference FPS,
  latency, skipped frames, and dropped-frame count.
- `pages/2_Live_Camera.py` bounds the WebRTC receiver queue with `video_receiver_size=1`, exposes
  the performance metrics, and provides an optional annotated MP4 recording mode. The recording
  is finalized by the webcam-ended callback and becomes downloadable after the user stops.
- Live overlays are intentionally compact (`Face N: State confidence`) to keep the output
  responsive. No identity recognition or cross-session identity persistence was added.
- Verification at that implementation stage: 22 tests passed; Ruff and compileall passed; the live processor unit test confirms two
  faces are predicted in one batch and an immediately following frame is skipped.
- Streamlit verification: the uploaded file completed the Analyze Video flow and the Results view
  displayed the annotated preview and anonymous prediction records. The browser could not play the
  locally encoded OpenCV `mp4v` video element, so `app.py` now includes a browser-safe `preview.png`
  fallback while retaining the annotated MP4 for download/use outside the browser. The UI session
  also retained an earlier high-threshold run (2.5 FPS / 0.80 / 0.80); the authoritative default-
  settings result is the saved CLI manifest above.

## Remaining external gate

The supplied clip now demonstrates real-video inference and the UI path, but it is not labelled in
the workspace and its classroom consent/context has not been documented. It is therefore not valid
evidence for local calibration, accuracy, external-video performance, or final MVP acceptance. The
next safe action is to add separately labelled validation and final-test footage under the git-ignored
data directories, create annotations according to `docs/labeling_guidelines.md`, and run the
calibration and final-test protocol.

## Model A 16-feature upgrade — 2026-11-13

- Updated `src/data/feature_contract.py` so Mendeley training, recorded-video inference, live
  inference, metadata, and tests share the exact ordered 16-feature schema.
- Added Mendeley `head_pitch`, `head_yaw`, and `head_roll` numeric columns without zero-filling
  missing values. Runtime extraction passes the existing OpenCV `solvePnP` result into the feature
  row, records a diagnostic when pose estimation is unavailable, and preserves the three values as
  NaN on failure.
- Documented the solvePnP degree units and pitch/yaw/roll sign convention in
  `src/vision/head_pose.py`. No second head-pose implementation was introduced.
- Updated training metadata with raw/usable row counts, class distribution, split sizes, exact
  feature count, source hash, library versions, pose note, and known limitations. Model writes are
  staged so a failed training/serialization step does not remove the previous model artifact.
- Retrained from `data/external/attention_detection_dataset_v3.csv` after removing one exact
  duplicate. Random Forest remained selected by macro-F1, then balanced accuracy.
- Updated `README.md`, `decision or assumption.md`, `TASK_LEDGER.md`, the feature manifest, and
  the dataset audit. The saved baseline remains subject to domain shift and is not classroom-domain
  validation evidence.

- Final quality checks → `python -m ruff check .` passed, `python -m pytest -q` passed with 28
  tests, `python -m compileall -q app.py pages src tests scripts` passed, direct model prediction
  returned two probabilities summing to 1.0, and the running HTTPS Streamlit endpoint returned
  HTTP 200.

## Live 16-feature schema and responsiveness fix — 2026-11-14

- Symptom: the live page reported that `head_pitch`, `head_yaw`, and `head_roll` were missing from
  the prediction DataFrame, so no live analytics were produced.
- Cause: the running WebRTC process was stale relative to the upgraded 16-feature model, and the
  live callback had no explicit model-schema guard. A fresh processor must now reject a mismatched
  loaded model immediately and build its DataFrame from the exact 16 ordered feature names.
- Fix: added strict schema validation and moved inference to a daemon worker with one pending frame.
  `recv()` remains responsive, replaces stale pending frames, records drops/skips, and reuses the
  most recent annotations while MediaPipe/model inference runs.
- Live target changed from 5 FPS to 30 FPS in `config/settings.yaml`; recording remains 5 FPS.
- Real smoke test on a supplied video frame: 2 faces detected, 1 inference completed, and no live
  processor error.

## Live prediction calibration note — 2026-11-14

- A live frame was reported as `Inattentive` while the face was visible and camera-facing.
- Class mapping was verified as `0 = Attentive`, `1 = Inattentive`; it was not reversed.
- Investigation found the solvePnP Euler decomposition could return the equivalent 180-degree
  pitch branch for a front-facing head (for example, about `173°`). That value was outside the
  normal front-facing range and could influence a borderline prediction.
- Fixed the runtime pose branch by normalizing pitch to `[-90°, 90°]`, with tests and a real
  processor smoke check. The prediction remains a probabilistic baseline output; facing the camera
  alone is not ground-truth attentiveness, and local labelled calibration is still required.

## Completion standard

The implementation output gate is satisfied when a real recorded video passes through the saved
trained model and the Streamlit app shows the annotated full-duration video, overall summary,
time-based charts, per-face anonymous predictions, `Attentive`/`Inattentive`/`Uncertain` results,
coverage, and downloadable CSV/JSON artifacts. Final MVP acceptance additionally requires labelled
validation/test evidence; the supplied clip does not provide that evidence.

## Native header logo update — 2026-12-06

- Added the supplied `cm-logo.png` as the native Streamlit header logo.
- Removed the `CM` text prefix from the centered `Classroom Monitor AI` header label.
- Positioned the logo inside the existing Streamlit header and set it to approximately 1.3rem,
  slightly taller than the header text without introducing a second navigation bar.
- Hid the sidebar copy of the Streamlit logo so branding remains in the requested top header only.
- Reworked the logo as a header background asset with a tighter logo/title gap and increased it to
  approximately 1.55rem so it remains visible when the sidebar is expanded.
- Combined the logo and title into one centered header unit with a controlled 0.65rem gap, matching
  the visual spacing used between title words.
- Added vertical padding to the combined header unit so the 1.55rem logo is not clipped by the
  shorter title line box.
- Verification: Ruff passed and the full test suite passed with 67 tests.
