# Implementation Task Ledger

| ID | Phase | Task | Status | Evidence | Next action |
|---|---|---|---|---|---|
| P0-001 | 0 | Create repository structure and control files | Complete | `README.md`, `requirements.txt`, `pyproject.toml`, config, ignore rules, and package layout | Maintain as later phases add artifacts |
| P0-002 | 0 | Create runnable Streamlit shell | Complete | `python -m streamlit run app.py` starts successfully | Keep UI claims aligned with artifacts |
| P0-003 | 0 | Add privacy-safe prediction and aggregation contracts | Complete | Unit-tested `src/ml/predict.py` and `src/analytics/aggregator.py` | Reuse in offline and Streamlit inference |
| P1-001 | 1 | Acquire and audit official Mendeley CSV data | Complete | V3 CSV, `scripts/audit_dataset.py`, `data/manifests/mendeley_audit.json` | Preserve audit citation and source hash |
| P2-001 | 2 | Freeze compatible feature contract | Complete | `src/data/feature_contract.py`; exact 16-feature contract with pitch/yaw/roll | Validate against runtime landmarks |
| P3-001 | 3 | Implement MediaPipe/OpenCV extractor | Complete | Landmarker wrapper, quality gate, normalized contract, degree-valued solvePnP pitch/yaw/roll, NaN failure handling, task asset | Validate on consented classroom video |
| P4-001 | 4 | Train and save real classifier | Complete | Retrained 16-feature joblib pipeline, versioned metadata, internal metrics; Random Forest selected | Calibrate on labelled local validation footage |
| P5-001 | 5 | Local validation and uncertainty calibration | Blocked on labelled local footage | Supplied clip has no ground-truth annotations; no calibration claim made | Obtain separate validation and final-test footage |
| P6-001 | 6 | Build offline video inference | Complete on supplied real MP4 | `reports/runs/sample_video/` contains full-duration annotated MP4, preview PNG, face-level CSV, window summary CSV, per-face CSV, summary JSON, and manifest; default run processed 105 frames and detected 11 face observations | Preserve artifact and repeat on labelled final-test clip |
| P7-001 | 7 | Connect Streamlit to real inference | Verified in code and AppTest; real UI path previously verified on supplied MP4 | Upload metadata/progress, Results summary, timeline charts, per-face table, privacy warning, and downloads for all required artifacts | Re-run browser flow after hot reload if manual UI evidence is needed |
| P7-002 | 7 | Add separate live webcam analyzer | Implemented `src/live_camera/processor.py`, `pages/2_Live_Camera.py`, shared 16-feature model/contract, anonymous temporary tracking, live confidence/uncertainty summary | Run a real webcam smoke test when a camera-enabled browser session is available |
| P7-003 | 7 | Multi-modal attention logic & pipeline parity | Complete | `src/analytics/tracking.py`, updated `predict.py` with temporal blink state machine and continuous transitions, 2D iris gaze in `feature_extractor.py`, Laplacian sharpness check in `quality.py`, unified `video_processor.py` and `live_camera/processor.py`; 43 pytest unit tests pass | Deploy to cloud & record validation clip |
| P7-004 | 7 | Option A MediaPipe Multi-Modal Expansion (29 Features) | Complete | Expanded contract (`src/data/feature_contract.py`) to 29 features adding iris pupils (`468, 473`), `gaze_on_screen`, `HandLandmarker` (`hand_landmarker.task`), and `ObjectDetector` (`efficientdet_lite0.tflite`); multi-face hand/phone association; benchmarked LR + RF + HistGB; RF improved to 91.75% accuracy / 0.9174 Macro-F1 (92.20% at 98.56% coverage with `C_th=0.60`); 46 pytest tests pass | Evaluate on labelled multi-student recordings |
| P8-001 | 8 | Final QA and MVP gate | Blocked on labelled validation/test evidence | Automated suite passes and supplied-video inference is evidenced; no accuracy/generalization claim | Add consent/context and annotations, then run final QA |

## Verification log

Commands and results are recorded here after each implementation loop. Internal metrics are
reported separately from classroom-video validation and must not be conflated.

### Current verification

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
