# Implementation Task Ledger

**Status snapshot:** 2026-12-03. The current model contract has 29 features; the local automated
suite passes 46 tests. Internal holdout metrics must not be presented as online-class video results.
The short local labeled clip is not sufficient for external acceptance. Refer to
`docs/limitations.md` for the validation/deployment boundaries. Older verification entries below
are retained as history and are not the current status.

| ID | Phase | Task | Status | Evidence | Next action |
|---|---|---|---|---|---|
| P0-001 | 0 | Create repository structure and control files | Complete | `README.md`, `requirements.txt`, `pyproject.toml`, config, ignore rules, and package layout | Maintain as later phases add artifacts |
| P0-002 | 0 | Create runnable Streamlit shell | Complete | `python -m streamlit run app.py` starts successfully | Keep UI claims aligned with artifacts |
| P0-003 | 0 | Add privacy-safe prediction and aggregation contracts | Complete | Unit-tested `src/ml/predict.py` and `src/analytics/aggregator.py` | Reuse in offline and Streamlit inference |
| P1-001 | 1 | Acquire and audit official Mendeley CSV data | Complete | V3 CSV, `scripts/audit_dataset.py`, `data/manifests/mendeley_audit.json` | Preserve audit citation and source hash |
| P2-001 | 2 | Freeze compatible feature contract | Complete | `src/data/feature_contract.py`; exact ordered 29-feature contract | Preserve training/runtime parity |
| P3-001 | 3 | Implement multi-modal MediaPipe/OpenCV extraction | Complete in code | Face, hand, object, iris/gaze, pose, quality, and association modules | Validate on a longer consented recording |
| P4-001 | 4 | Train and save real classifier | Complete | 29-feature Random Forest pipeline, metadata, internal metrics; 91.75% accuracy and 0.9174 macro-F1 on holdout | Keep internal and external results separate |
| P5-001 | 5 | Validate and calibrate on local footage | In progress / not accepted | Local video and labels exist; labels cover 0–5,900 ms; no local run output found | Collect and annotate longer independent validation/test clips |
| P6-001 | 6 | Build offline video inference | Implemented; prior smoke evidence is historical | CLI and processor generate annotated video, prediction CSV, window/per-face summaries, JSON summary, preview, and manifest; no current run output is present under `reports/runs/` | Re-run and retain a sample manifest, then repeat on labeled footage |
| P7-001 | 7 | Connect Streamlit to real inference | Implemented in code; previous UI smoke evidence is historical | Upload metadata/progress, Results summary, timeline charts, per-face table, privacy warning, evaluation view, and artifact downloads | Re-run the UI flow in the current environment |
| P7-002 | 7 | Add separate live webcam analyzer | Implemented in code | `src/live_camera/processor.py`, `pages/2_Live_Camera.py`, shared 29-feature model, temporary tracking, performance counters, optional recording | Run browser/camera and hosted-network smoke tests |
| P7-003 | 7 | Add behavioral logic and pipeline parity | Implemented in code | Shared tracking, blink state, neutral calibration, 2D gaze, blur quality check, and prediction rules | Validate behavior on independent labeled footage |
| P7-004 | 7 | Option A MediaPipe Multi-Modal Expansion (29 Features) | Complete | Expanded contract (`src/data/feature_contract.py`) to 29 features adding iris pupils (`468, 473`), `gaze_on_screen`, `HandLandmarker` (`hand_landmarker.task`), and `ObjectDetector` (`efficientdet_lite0.tflite`); multi-face hand/phone association; benchmarked LR + RF + HistGB; RF improved to 91.75% accuracy / 0.9174 Macro-F1 (92.20% at 98.56% coverage with `C_th=0.60`); 46 pytest tests pass | Evaluate on labelled multi-student recordings |
| P8-001 | 8 | Final QA and MVP gate | Open | Unit tests pass; external validation, public deployment, camera/network testing, and final deliverable exports remain unverified | Complete external evaluation and environment-specific acceptance |

## Current verified snapshot

- Model: `RandomForestClassifier` selected from Logistic Regression, Random Forest, and
  HistGradientBoosting; current contract contains 29 ordered features.
- Internal holdout (1,249 rows): accuracy 0.9175, balanced accuracy 0.9177, macro-F1 0.9174,
  ROC-AUC 0.9254, PR-AUC 0.8910, Brier 0.0784, log loss 0.3002.
- Internal confidence-threshold sweep: at threshold 0.60, accuracy 0.9220, macro-F1 0.9219,
  coverage 0.9856 (1,231/1,249). This uses the Mendeley holdout, not local footage.
- Local test run on 2026-12-03: `.\.venv\Scripts\python.exe -m pytest -q` → 46 passed.
- Evaluation plotting script and four figure files exist locally in `reports/figures/`; generated
  figures are ignored by Git and can be recreated with `python scripts/generate_evaluation_figures.py`.
- Bootstrap downloads/verifies missing assets and trains/retrains a missing or incompatible model.
  Public cloud deployment is not confirmed by repository evidence.
- The Markdown report and slide-deck content exist. PDF/PPTX exports and a demo video/link were not
  found in the repository tree.

## Historical verification log

The entries below record earlier implementation milestones and may describe older feature counts,
test totals, or artifacts. Use the status snapshot above for current state.

### Historical verification entries

- `python -m pytest -q` → 28 passed after the 16-feature upgrade and parity tests.
- `python -m ruff check .` → all checks passed.
- `python -m compileall -q app.py src scripts tests` → passed.
- `python -m streamlit run app.py --server.headless true --server.port 8501` → server started.
- Blank MP4 → no-face path completed and wrote annotated video, CSV, and manifest.
- Real Mendeley V3 CSV → audit and model training completed.
- Human-readable audit → `reports/data_audit.md`.
- Asset reproducibility → `python scripts/download_assets.py` verifies both public assets.
- Supplied-video CLI run → default settings produced `reports/runs/sample_video/manifest.json` with
  105 processed frames, 7 sampled frames, 11 detections, 6 accepted predictions, 5 uncertain
  predictions, and 54.5% coverage.
- Supplied-video UI run → Streamlit upload and analysis completed; Results rendered the annotated
  preview. Chrome could not play the OpenCV `mp4v` element, so the UI provides `preview.png` as a
  browser-safe inspection fallback.
- Output-contract verification → prediction CSV contains required face-level fields; window CSV,
  face CSV, and summary JSON are generated; preview shows boxes, `Face N`, state, confidence, and
  uncertainty reason; all-observation percentages and reliable-only rate are separate.
- Streamlit import incident → stale Python listener on port 8503 was stopped and the app was
  restarted cleanly; `Invoke-WebRequest http://localhost:8503` returned HTTP 200.
- Mobile camera security → HTTPS certificate helper added and Streamlit restarted at
  `https://192.168.100.233:8503`; fresh Python HTTPS request returned HTTP 200; 18 tests and
  Streamlit AppTest pass.
- Live webcam performance → configurable 30 FPS inference, 640-pixel resize, bounded one-frame
  latest-only worker, compact latest-result overlays, performance counters, and optional annotated
  MP4 recording implemented; live decimation/batching/recording tests pass.
- Live 16-feature fix → the processor now validates the loaded model schema and constructs every
  prediction DataFrame from all 16 `FEATURE_NAMES`, preventing the missing head-pose-column error.
  A real processor smoke test completed with 2 detected faces, 1 inference frame, and no error.
- Live prediction calibration fix → corrected the OpenCV solvePnP 180-degree pitch branch for
  front-facing heads. Runtime pitch is now normalized to the physically plausible [-90, 90] degree
  interval before it reaches the model; a regression test covers the branch normalization.
- Live-camera module verification → `python -m ruff check src/live_camera pages/2_Live_Camera.py tests/test_live_camera.py`
  passed; live statistics tests passed. A real WebRTC webcam smoke test remains pending because
  it requires a camera-enabled browser session; the installed `streamlit-webrtc` and `av` imports
  are available for execution.
- Model A 16-feature upgrade → Mendeley adapter and runtime extractor now return the exact frozen
  schema with `head_pitch`, `head_yaw`, and `head_roll` in degrees; pose failures remain NaN and
  are recorded in observation diagnostics. The model was retrained only after the fitted pipeline,
  metadata, and two-class probability smoke checks succeeded.
- 16-feature training command → `python scripts/train_model.py data/external/attention_detection_dataset_v3.csv`
  with model, metadata, and metrics output paths. The upgraded model selected Random Forest and
  wrote `models/attentiveness_pipeline.joblib`, `models/model_metadata.json`, and
  `reports/metrics/internal_metrics.json`.
- 16-feature verification → feature-contract, synthetic runtime head-pose, training metadata,
  direct model prediction, full recorded-video smoke test, Ruff, pytest, and compileall checks
  completed successfully. The recorded-video output includes the annotated MP4 and all summary
  artifacts under `reports/runs/sample_video/`. Final suite result: 28 passed.
- 16-feature evaluation → raw rows `6244`, one duplicate removed, usable rows `6243`, deduplicated
  class distribution `0:3244` / `1:2999`, stratified train/test sizes `4994/1249`, Random Forest
  selected. Accuracy `0.7870`, balanced accuracy `0.7867`, macro-F1 `0.7867`, attentive
  precision/recall `0.7951/0.7951`, inattentive precision/recall `0.7783/0.7783`, confusion
  matrix `[[516,133],[133,467]]`, Brier `0.1545`, and log loss `0.4800` on the internal holdout.
- Recorded-video smoke test → `data/raw/WIN_20250927_16_12_59_Pro.mp4` opened successfully;
  105 frames were processed, 7 sampled, 11 faces detected, and runtime pose values were observed
  in the 16-feature rows. The annotated output and summary artifacts were regenerated under
  `reports/runs/sample_video/`; predictions were 2 Inattentive and 9 Uncertain. This is output
  behavior, not accuracy evidence, because the clip is unlabelled.
- Behavioral & Attention Logic Upgrade (Phase 1B) →
  1. `src/vision/feature_extractor.py`: Added 2D iris gaze tracking (`compute_iris_gaze_2d`) computing vertical iris-to-eyelid displacement ratio alongside horizontal ratio.
  2. `src/vision/quality.py`: Added Laplacian variance blur detection (`face_motion_blurred`) for non-uniform image crops with `min_sharpness=20.0`.
  3. `src/analytics/tracking.py`: Implemented unified `FaceTracker` handling IoU matching, temporal blink state machine ($t_{\text{closed}} < 450$ms vs sustained $\ge 1200$ms), running 20-sample median auto-calibration ($\Delta\text{pitch}, \Delta\text{yaw}$), eye distance scaling, and probability smoothing.
  4. `src/ml/predict.py`: Refined `classify_probability_with_reason` to support neutral baseline subtraction, transient blink retention, sustained drowsiness override, 2D vertical gaze overrides, and continuous linear transitions across yaw/pitch deadbands.
  5. Pipeline parity: Both `video_processor.py` and `live_camera/processor.py` now share `FaceTracker` and identical multi-modal decision logic.
  6. Verification: 43 passing unit tests (`pytest`), zero linting errors (`ruff check .`), zero compilation issues (`compileall`), and end-to-end integration smoke runs on both offline video and live camera processor.
