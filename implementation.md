# Online-Class Attentiveness Detection System — Master Implementation Guide

> **Target Audience:** All coding agents, LLMs, and human developers contributing to this repository.  
> **Authority Level:** Mandatory reference document for completing, evaluating, and demonstrating the final project.  
> **Course:** AI2002: Artificial Intelligence — FAST-NUCES Islamabad, Fall 2026.  
> **Path Trajectory:** Path A — Software-Based Project (Mandatory ML/Neural Network Core).  
> **Operational Scope:** Online classes analyzed from recorded webcam/video-call footage or a connected browser webcam. The app does not integrate directly with conferencing platforms. After validating this scope, extend to hybrid classrooms and then physical classrooms, with separate validation at each stage.
> **Team Members:** Eshal Fatima (24I-3152), Muhammad Bilal (24I-3168), Hanan Shafique (24I-3169).  

---

## 1. Document Purpose & Agent Operating Directives

This document is the single authoritative engineering specification and progress roadmap for the **AI-Based Student Attentiveness Detection System**. Any AI coding agent, LLM, or software engineer working on this repository must read and adhere to this file before creating or modifying code.

### Instructions for Coding Agents:
1. **No Hallucinations or Fabricated Metrics:** Never report fictional model accuracy or synthesize test metrics without real data. If ground truth is missing, report the blocker explicitly.
2. **Strict Privacy Boundary:** Never implement face recognition, student naming, biometric enrollment, or persistent cross-session tracking. All facial detections must remain anonymous temporary processing indexes (`Face 0`, `Face 1`).
3. **Preserve Both Feature Schemas:** The runtime extractor emits the ordered 29-feature schema (`FEATURE_NAMES`); the public-data classifier consumes the ordered 11-feature subset (`MODEL_FEATURE_NAMES`). Keep both adapters, model validation, tests, and documentation aligned when changing either schema.
4. **Defensive Error Handling:** Ensure all video decoders, landmark extractors, and WebRTC streams handle corrupted frames, missing faces, and extreme poses gracefully without crashing Streamlit.
5. **Comply with Course Rubrics:** Every phase of work must directly satisfy the 135-mark rubric defined in `Rubrics_SoftwareCategory.md` and avoid the fatal penalty deductions outlined in `AI_Project_Statement.md`.

---

## 2. Project Statement & Compliance Hierarchy

The project adheres to **Path A (Software-Based Project)** of the AI2002 Semester Project.

### 2.1 The Real-World Problem & Justification
- **Current Problem Scope:** In online classes, instructors may find it difficult to gauge observable visual behavior across webcam or video-call feeds while teaching.
- **The AI Solution:** A non-invasive, anonymous computer-vision and machine-learning system that analyzes recorded online-class webcam/video-call footage or a connected browser webcam and classifies observable behavior as `Attentive`, `Inattentive`, or `Uncertain`. The app does not integrate directly with conferencing platforms.
- **Intended Use Case:** Aggregate visual-behavior analytics over time windows (e.g., 5-second intervals) to help instructors reflect on pacing during online classes.
- **Future Extensions:** Hybrid classrooms are the next domain after online-class validation; physical classrooms follow. Treat each as a separate domain requiring representative data and independent validation.
- **Ethical & Operational Disclaimer:** The system measures *observable visual proxy behaviors*, not internal cognitive attention. It must never be used for disciplinary actions, grading, attendance tracking, or individual student surveillance.

### 2.2 Authority & Instruction Hierarchy
When instructions or specifications conflict, resolve them using this strict precedence:
1. Active User Request.
2. Mandatory Course Requirements in `AI_Project_Statement.md`.
3. Evaluation Checkpoints in `Rubrics_SoftwareCategory.md`.
4. Decisions recorded in `decision or assumption.md`.
5. This document (`implementation.md`).
6. Technical library documentation (MediaPipe, Scikit-Learn, Streamlit, OpenCV).

---

## 3. Current Progress & Rubric Evidence (135 Marks)

This status snapshot reflects the repository workspace on 2026-12-04. It is an engineering status,
not an official score prediction; only course evaluators can assign rubric marks. Check
`TASK_LEDGER.md` for current verification and `docs/limitations.md` for acceptance gaps.

### 3.1 Rubric-by-Rubric Scorecard

| Rubric Dimension | Max Marks | Repository Evidence | Remaining evidence or action |
| :--- | :---: | :--- | :--- |
| **1. Problem Definition** | 6 | Problem context and requirements are documented. | Final wording and evaluator score are outside this repository audit. |
| **2. Dataset & Preprocessing** | 8 | Audited 6,244-row V3 CSV; one duplicate removed; stratified 70/15/15 split and train-fitted imputation. | Reproduce on each submission environment. |
| **3. Algorithm Understanding** | 20 | Three model candidates benchmarked; technical rationale in report and viva guide. | Each member must demonstrate individual understanding. |
| **4. Model Implementation** | 15 | Trained Random Forest pipeline with an 11-feature public-data classifier schema and shared runtime transform. | Validate feature semantics on consented independent footage when available. |
| **5. Model Evaluation** | 12 | Separate validation/test metrics and generated figures exist; RF locked-test macro-F1 is 0.8396 on accepted rows at 83.56% coverage. | No independent online-class video performance result is established. |
| **6. Streamlit Application** | 20 | Recorded-video application, live WebRTC page, exports, and bootstrap are implemented. | Public deployment and hosted WebRTC operation are unverified. |
| **7. Testing & Reliability** | 12 | 67 automated tests pass; Ruff and compileall pass. | Camera/network and multi-environment acceptance remain. |
| **8–9. Viva & Live Modification** | 20 | Preparation guide and drills exist. | Rehearsal is a team activity; no completion evidence is stored. |
| **10. Report, Code & Presentation** | 12 | Report and 15-slide content exist in Markdown with exported PDF artifacts; source and supporting docs are present. | Final submission ZIP and live demonstration evidence remain. |
| **11. Technical Demonstration** | 10 | Offline and live application paths are implemented; the group reports successful multi-laptop checks. | Final classroom demonstration and public deployment evidence remain. |

### 3.2 Critical Penalty Traps in Course Policy
The course policy enforces severe automatic deductions:
- The attached project statement requires a single ZIP containing the Path A source code, report,
  presentation, demonstration readiness, and ML evaluation evidence. It does not itself require
  a Path A video link; verify any additional video requirement against the separate official rubric.
- **Application is not working live:** **Minus 20%** (If camera permissions fail or model is missing on demo day).
- **Multi-Laptop Rule:** *"For the project demo; each member of the group must bring a laptop with the project running in parallel, if not then there will be a 20% deduction."* All 3 members must have a tested local clone running.
- **Unjustified Scope / Use Case:** **Minus 30%** (Claiming the system "reads minds" or performs "biometric surveillance" violates ethical AI guidelines).

---

## 4. Current Limitations & Previously Identified Defects

These items were originally recorded as deficiencies. Their status is updated below: several
engineering changes are implemented, while independent validation and deployment remain open.

### Limitation 1: Online-Class Validation and Future Domain Extensions
- **Status: Open.** Mendeley V3 is processed online-learning data; this does not establish accuracy on online-class video-call grids. Hybrid rooms and physical lecture halls are future domains, with additional camera, scale, lighting, and occlusion differences.
- **Next action:** Keep online classes as the current target and validate on independent, labeled online-class recordings. Evaluate hybrid and physical settings separately before extending claims.

### Limitation 2: Ground-Truth Validation on Online-Class Footage
- **Status: Open.** The public-data branch does not use participant recordings. Mendeley provides processed features but no raw video or participant/session identifiers; its row-wise locked test does not establish camera-domain performance.
- **Next action:** When consented data becomes available, record and annotate online-class webcam/video-call footage, group partitions by participant/session, and keep calibration and final-test sessions separate.

### Limitation 3: Missing Visual Evaluation Artifacts
- **Status: Implemented.** `scripts/generate_evaluation_figures.py` creates confusion-matrix, ROC/PR, feature-importance, and model-comparison figures. Four PNGs are present locally; Git ignores these generated figures.
- **Next action:** Regenerate after model/metric changes and attach them to the deliverable package if required.

### Limitation 4: Absence of Streamlit Community Cloud Deployment
- **Status: Not verified.** Headless OpenCV, verified asset bootstrap, and Google STUN configuration are present. No public deployment URL or hosted smoke-test evidence is stored here.
- **Next action:** Deploy, test main-page startup and live connectivity, and record the URL and verification date. STUN does not guarantee connection through all networks.

### Limitation 5: Unauthored Formal Deliverables
- **Status: Partially complete.** Report and 15-slide presentation content are authored as Markdown in `docs/Project_Report.md` and `docs/Presentation_Slides.md`. No PDF/DOCX/PPTX export or recorded demo link was found in the repository.
- **Next action:** Export/format required submission files and produce a demo video with its approved link.

### Limitation 6: Git-Ignored Binary Assets on Fresh Clones
- **Status: Implemented in code; fresh-clone verification remains.** `src/bootstrap.py` checks model compatibility, downloads missing verified assets, and trains when the model is missing or incompatible. Reproduction commands are documented in `README.md`.
- **Next action:** Test the documented flow on team machines and the intended deployment target; preserve visible errors if downloads or training fail.

### Limitation 7: Mendeley Training vs. 3D Pose Domain Shift
- **Status: Partially mitigated, not resolved by validation.** `FaceTracker` calibrates a neutral pose after at least five qualifying samples (up to 20) and scales eye distance. `predict.py` adds behavioral gates. These changes do not demonstrate numerical parity or generalization on labeled classroom data.
- **Next action:** Validate calibrated inputs and error modes on independent video; retain this limitation until measured.

### Limitation 8: Instantaneous Blink Penalty in Eye Aspect Ratio (EAR)
- **Status: Temporal state is implemented, behavior still needs validation.** A closure below 450 ms preserves an existing class when one exists; the predictor uses a 1,200 ms sustained-closure threshold. A closure between these boundaries can fall through to the generic inattentive override; no separate uncertain band matching the earlier proposal exists.
- **Next action:** Review the policy against labeled blink/eye-closure data before changing thresholds.

### Limitation 9: Architectural Disparity Between Live Camera and Video Processor
- **Status: Shared code is implemented.** Live and offline inference use shared tracking and behavioral prediction logic. This is code-level parity, not a measured guarantee that outputs match across live and offline runs.
- **Next action:** Compare both paths on the same recorded inputs and document expected timing/sampling differences.

### Limitation 10: Face Quality Proxy Based Solely on Bounding Box Area
- **Status: Partially implemented.** `assess_face_quality()` evaluates landmark validity, bounding-box area, and Laplacian variance on a face crop resized to a 256-pixel longest edge. The default cutoff of 20 is experimental and can be adjusted per run; the score is not a validated blur or image-quality guarantee. Exposure/backlighting and calibrated MediaPipe confidence are not comprehensively measured.
- **Next action:** Treat the score as a limited input-quality proxy; add and validate additional signals only if required.

---

## 5. Technical Architecture & System Specifications

```
                                 [Input Source]
                     Recorded Video File (MP4/AVI/MKV)
                                     OR
                      Live WebRTC Camera Stream
                                     │
                                     ▼
                     [OpenCV Frame Sampling & Decode]
                        (Configured Sampling FPS)
                                     │
                                     ▼
                       [MediaPipe Face Landmarker]
                       (468 3D Normalized Landmarks)
                                     │
                                     ▼
                          [Face Quality Gate]
              (Detection Confidence, Bounding Box Size, Blur)
                                     │
                                     ▼
                         [OpenCV solvePnP Estimator]
                   (Calculates 3D Head Pitch, Yaw, Roll)
                                     │
                                     ▼
                     [29-Feature Contract Adapter]
         (Face geometry, pose, iris/gaze, hands, phone cues)
                                     │
                                     ▼
                     [Scikit-Learn ML Pipeline]
                   SimpleImputer(strategy="median")
                                     │
                                     ▼
                        RandomForestClassifier
                   (Outputs Class Probabilities)
                                     │
                                     ▼
                     [Confidence & Quality Gate]
       Quality < min_quality_score  --> "Uncertain" (Low Quality)
       Confidence < threshold       --> "Uncertain" (Low Confidence)
       Otherwise                    --> "Attentive" or "Inattentive"
                                     │
                                     ▼
                     [Anonymous Temporal Aggregator]
       (Window-based metrics, coverage, reliable-only rate, timeline)
                                     │
                                     ▼
                         [Streamlit Web Application]
        (Video player, annotated preview, interactive charts, CSV exports)
```

### 5.1 Runtime Extraction and Public-Data Classifier Schemas
The runtime extractor emits 29 features in strict order (`FEATURE_NAMES`). The classifier uses 11:
`face_present`, `no_of_face`, eye-centered `nose_tip` and `mouth` coordinates,
`nose_mouth_distance_rel`, and four eye-centered pupil coordinates (`MODEL_FEATURE_NAMES`).
Pose, face-box geometry, screen gaze, hand, interaction, and phone cues remain runtime-only because
source/runtime parity is unverified. Both data adapters use an eye-line coordinate frame, orient
its perpendicular axis toward the nose, and normalize by inter-eye distance. MediaPipe runtime
execution uses `FaceLandmarkerRunner`, `HandLandmarkerRunner`, and `ObjectDetectorRunner`.

### 5.2 solvePnP 3D Head Pose Normalization
Head pose is derived using OpenCV's `solvePnP` with a 3D canonical facial model and 6 facial landmarks (nose tip, chin, left eye corner, right eye corner, left mouth corner, right mouth corner).
- **Euler Angle Normalization:** Pitch is normalized to the physical interval $[-90^\circ, +90^\circ]$ to prevent 180-degree mathematical ambiguities from falsely classifying camera-facing students as inattentive.
- **Missing Pose Handling:** If pose computation fails due to occlusion, runtime pose remains unavailable for behavioral rules. Pose is not an input to the public-data classifier; missing pupil inputs remain missing and are handled by the fitted pipeline imputer.

### 5.3 Uncertainty & Confidence Decision Logic
The application enforces a dual-condition rejection gate:
```python
confidence = max(attentive_probability, 1 - attentive_probability)

if quality_score < min_quality_score:
    return "Uncertain", confidence, "Face quality below minimum threshold"
elif confidence < confidence_threshold:
    return "Uncertain", confidence, "Probability below confidence threshold"
elif attentive_probability >= 0.5:
    return "Attentive", confidence, ""
else:
    return "Inattentive", confidence, ""
```
- `Uncertain` is an **application-level rejection state**, not a trained ML class.
- Uncertain observations are **never** counted as inattentive.
- Attentive Rate is reported in two ways:
  1. **All Observations:** $\frac{\text{Attentive Count}}{\text{Total Detections}}$
  2. **Reliable Predictions Only:** $\frac{\text{Attentive Count}}{\text{Attentive Count} + \text{Inattentive Count}}$
- **Prediction Coverage:** $\frac{\text{Reliable Predictions}}{\text{Total Detections}}$

### 5.4 Multi-Modal Attention Logic & Behavioral Fusion Specifications
The current implementation uses explicit behavioral gates and adjusts the model probability; it
does **not** implement the weighted scalar $S_{\text{att}}$ proposed in an earlier design.

- **Quality and confidence:** Observations below the configured face-quality score are rejected.
  The model's effective probability is then checked against the configured confidence threshold;
  rejected observations become `Uncertain`.
- **Blink state:** `FaceTracker` tracks closure duration. A sub-450 ms closure preserves a prior
  `Attentive` or `Inattentive` class at 0.80 confidence. The predictor uses 1,200 ms as its
  sustained-closure threshold.
  If the eye remains closed between these conditions, the current predictor can fall through to
  the generic inattentive override; it does not have a dedicated uncertain middle band.
- **Neutral calibration:** Up to 20 qualifying samples are retained per temporary track; medians
  are available after at least five samples. Pose baselines are subtracted and eye-distance scale
  is adjusted. This is not a substitute for labeled external validation.
- **Pose and gaze:** The predictor applies explicit yaw/pitch rules and transitional probability
  decay. `compute_iris_gaze_2d()` estimates horizontal and vertical ratios from iris and eye
  landmarks; out-of-range gaze can trigger behavioral overrides.
- **Phone cue:** A detected phone with confidence at least 0.60 produces an inattentive override.
- **Image quality:** The quality function checks landmark count/validity and face area, then
  optionally checks normalized Laplacian variance on textured crops (256-pixel longest edge;
  experimental default cutoff 20.0, adjustable in the UI).

The implementation thresholds describe code behavior, not empirically validated classroom
decision boundaries. Do not present them as proven indicators of attention.

---

## 6. Remaining Work and Acceptance Roadmap

Any coding agent should execute tasks in this sequence:

```
[Implemented: Runtime extraction and public-data classifier baseline]
  └── 29 runtime features / 11 model inputs -> offline video -> live WebRTC -> 67 passing tests -> figures
[Open: External validation]
  └── When consented recordings are available, group by participant/session -> analyze -> report coverage and errors
[Open: Deployment and demonstration]
  └── Public deployment and hosted WebRTC remain; local multi-laptop rehearsal is reported complete
[Open: Submission packaging]
  └── Export report/slides -> create demo recording/link -> verify required bundle
```

### Phase 1: Online-Class Video Validation (Open)
1. **Record Video:** No participant-recorded footage is used in this public-data branch. When consent and data are available, capture a longer online-class session (e.g., recorded video-call tiles or webcam footage) with observable behavior:
   - *Attentive:* Facing the screen/camera, taking notes, or looking at the shared lecture content.
   - *Inattentive:* Sustained looking down at a mobile phone, looking away completely, or sleeping.
2. **Annotate:** Create an annotation file using `[timestamp_ms, temporary_face_index, ground_truth]`. Keep final-test footage separate from calibration data and split by participant/session.
3. **Execute Analysis:**
   ```powershell
   python scripts/run_video_analysis.py data/raw/online_validation.mp4 --output-dir reports/runs/online_validation
   ```
4. **Calibrate:** Only after validating prediction/label alignment, and only with the external validation split. The current public-data confidence calibration uses Mendeley validation rows and does not calibrate runtime face quality.
   ```powershell
   python scripts/calibrate_thresholds.py reports/runs/online_validation/predictions.csv --output config/calibration.json
   ```
5. **Future-Domain Stress Test (Optional):** Hybrid or physical-classroom clips may be explored only as separate future-domain studies. Do not claim support or that the uncertainty gate guarantees safe rejection without labeled measurements.

### Phase 1B: Behavioral Logic & Pipeline Parity (Implemented; Validate on Data)
Blink state, adaptive calibration, 2D iris gaze, shared live/offline tracking and prediction, and a
Laplacian blur check are implemented. The current thresholds are described in Section 5.4. The
earlier weighted-score proposal is not implemented; change code or revise that proposal only after
the desired behavior is decided and tested.

### Phase 2: Evaluation Visualizations Suite (Implemented)
`scripts/generate_evaluation_figures.py` produces validation confusion matrices, ROC/PR, feature
importance for the 11-feature classifier, and candidate model comparison. Generated PNGs are ignored by Git;
regenerate them from current metrics/model before packaging.

### Phase 3: Streamlit Community Cloud Deployment (Not Verified)
1. **Dynamic Asset Loading:** Startup already calls `src/bootstrap.py`, which downloads missing verified assets and trains a missing/incompatible model.
2. **WebRTC Settings:** `pages/2_Live_Camera.py` already configures public STUN servers:
   ```python
   RTC_CONFIGURATION = {
       "iceServers": [{"urls": ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"]}]
   }
   ```
3. **Deploy and verify:** Connect the repository to Streamlit Community Cloud, verify app startup, then separately test WebRTC through representative networks. Store the verified public URL and date; do not describe code configuration as a completed deployment.

### Phase 4: Deliverables Production (Markdown Drafts Exist)
1. **Formal Project Report:** Markdown draft exists at `docs/Project_Report.md`; review, export to required format, and verify figures and citations:
   - Abstract & Introduction.
   - Real-World Justification & Stakeholder Analysis.
   - Dataset Audit (Mendeley V3, 6,244 instances, data limitations).
   - System Architecture & Pipeline Workflow Diagram.
   - Methodology (Feature extraction, solvePnP pose, Scikit-Learn pipeline).
   - Experimental Results (public processed-feature validation/test; camera validation remains future work).
   - Ethical Considerations, Privacy Guarantees & Limitations.
   - Conclusion & Future Work.
2. **Presentation Slides:** Fifteen-slide Markdown draft exists at `docs/Presentation_Slides.md`; export to required format and verify content:
   - Title & Team (Eshal Fatima, Muhammad Bilal, Hanan Shafique).
   - Problem Statement & Practical Need.
   - Privacy-First Design Boundary.
   - Dataset Audit & Preprocessing.
   - 29-Feature Contract & 3D Pose Geometry.
   - ML Algorithm Selection & Hyperparameter Rationale.
   - Evaluation Metrics (Holdout vs. Video).
   - Live Demo & Streamlit UI Walkthrough.
   - Limitations & Future Roadmap.
3. **Pre-recorded Demonstration Video:** Record a 3–5 minute walkthrough only after local-video and live-camera behavior have been verified; store the approved link.

### Phase 5: Multi-Laptop Setup & Viva / Live Modification Prep
1. **Multi-Laptop Verification:** To prevent the **-20% deduction**, execute setup on all 3 members' laptops:
   ```powershell
   git clone <repo-url>
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   python scripts/download_assets.py
   python scripts/train_model.py data/external/attention_detection_dataset_v3.csv
   python -m pytest -q
   streamlit run app.py
   ```
2. **Live Modification Rehearsal (Rubric Item 9 — 10 Marks):** Practice these exact code edits:
   - Change `confidence_threshold` default from `0.60` to `0.75` in `config/settings.yaml`.
   - Modify overlay text color for `Inattentive` from Red `(0, 0, 255)` to Orange `(0, 165, 255)` in `src/pipeline/video_processor.py`.
   - Add a metric in Streamlit for "Percentage of frames with >2 faces".
3. **Viva Technical Questions (Rubric Item 8 — 10 Marks):**
   - *Why did you choose Random Forest over Logistic Regression?* (On the 11-feature public-data classifier schema, Random Forest achieved validation macro-F1 0.8116 versus 0.7005 for Logistic Regression. Selection uses validation, and the locked test macro-F1 is 0.8396 on accepted rows at 83.56% coverage. These are processed-feature results, not online-class video performance.)
   - *How do you prevent data leakage?* (The stratified train/validation/test split is created before fitting; candidates and imputers fit on training rows only, validation is used for model/threshold selection, and test rows are reserved for final evaluation.)
   - *How does your system handle extreme head turns?* (The quality gate can reject technically poor faces. When pose is available, `predict.py` applies yaw/pitch behavioral rules and may classify an observation as inattentive. These thresholds have not been independently validated on classroom footage.)
   - *Why target online classes first?* (Mendeley V3 is processed online-learning data, so online webcam/video-call footage is the closest intended use. This does not prove a 1:1 match or accuracy. Hybrid and physical classrooms introduce different camera and visibility conditions and require separate validation before they become supported targets.)

---

## 7. Directory & File Reference Map

```
Class_Monitoring_System/
├── .streamlit/
│   ├── config.toml                     # Streamlit theme and server configuration
│   └── certs/                          # Local TLS certificates for HTTPS mobile testing
├── config/
│   ├── settings.yaml                   # Global runtime, live, and privacy settings
│   └── calibration.json                # Mendeley validation confidence calibration; no quality calibration
├── data/
│   ├── external/                       # Audited Mendeley V3 CSV dataset (git-ignored)
│   ├── manifests/                      # Audited metadata and frozen feature contracts
│   │   ├── feature_contract.json       # Runtime and classifier feature schemas
│   │   └── mendeley_audit.json         # Mendeley dataset cryptographic & statistical audit
│   ├── processed/                      # Intermediate processed training splits
│   └── raw/                            # Optional user-provided recordings; not used by this branch
├── docs/
│   ├── architecture.md                 # System dataflow and pipeline architecture
│   ├── labeling_guidelines.md          # Ground-truth behavioral annotation protocol
│   ├── limitations.md                  # Known ethical, technical, and domain limitations
│   ├── methodology.md                  # Machine learning and feature extraction methodology
│   ├── test_protocol.md                # Automated test execution and manual testing checklist
│   ├── Project_Report.md               # Detailed report draft (Markdown)
│   ├── Presentation_Slides.md          # Fifteen-slide presentation content (Markdown)
│   └── Viva_And_Live_Modification_Guide.md # Viva preparation and modification drills
├── models/
│   ├── attentiveness_pipeline.joblib   # Serialized Scikit-Learn Random Forest pipeline
│   ├── face_landmarker.task            # Official MediaPipe Face Landmarker model binary
│   ├── hand_landmarker.task            # MediaPipe Hand Landmarker model binary
│   ├── efficientdet_lite0.tflite         # MediaPipe cell-phone Object Detector model
│   └── model_metadata.json             # Model training metadata, versions, and internal metrics
├── pages/
│   └── 2_Live_Camera.py                # Streamlit WebRTC live webcam streaming interface
├── reports/
│   ├── data_audit.md                   # Human-readable summary of Mendeley V3 dataset
│   ├── figures/                        # Locally generated, git-ignored evaluation plots
│   ├── metrics/                        # Validation selection and locked-test JSON metrics
│   └── runs/                           # Ignored run outputs; currently only placeholder is present
├── scripts/
│   ├── audit_dataset.py                # Audits Mendeley dataset integrity and column schemas
│   ├── calibrate_model_thresholds.py   # Evaluates confidence rejection thresholds
│   ├── calibrate_thresholds.py         # Calibrates confidence thresholds on labelled validation data
│   ├── create_local_tls_cert.py        # Generates self-signed TLS cert for mobile camera testing
│   ├── download_assets.py              # Downloads Mendeley dataset and MediaPipe task model
│   ├── generate_evaluation_figures.py  # Generates validation evaluation plots
│   ├── generate_validation_video.py    # Builds a local sample/validation video
│   ├── run_video_analysis.py           # CLI runner for offline recorded video inference
│   └── train_model.py                  # Trains and serializes Random Forest pipeline
├── src/
│   ├── analytics/
│   │   ├── aggregator.py               # Anonymous temporal window aggregation logic
│   │   └── tracking.py                 # Short-lived anonymous tracking and calibration
│   ├── data/
│   │   └── feature_contract.py         # 29-feature runtime and 11-feature classifier schemas
│   ├── live_camera/
│   │   └── processor.py                # WebRTC video frame processor, queue manager, and recorder
│   ├── ml/
│   │   ├── calibrate.py                # Threshold calibration optimization routines
│   │   ├── predict.py                  # Stable prediction record schema and uncertainty rejection
│   │   └── training.py                 # Train/validation/test pipeline and model selection
│   ├── pipeline/
│   │   └── video_processor.py          # Recorded MP4 decoding, inference loop, overlays, and CSV export
│   └── vision/
│       ├── feature_extractor.py        # Extracts multi-modal feature row from MediaPipe landmarks
│       ├── head_pose.py                # OpenCV solvePnP 3D pose estimator and Euler angles
│       ├── landmarker.py               # MediaPipe Face Landmarker runner wrapper
│       └── quality.py                  # Face bounding box, blur, and landmark quality scoring
│   ├── bootstrap.py                    # Verified asset/model bootstrap for app startup
│   └── config.py                       # Runtime configuration loader and validation
├── tests/                              # Automated pytest suite (54 tests pass in this workspace)
├── app.py                              # Main Streamlit web application entrypoint
├── AI_Project_Statement.md             # Official FAST-NUCES semester project statement
├── Rubrics_SoftwareCategory.md         # Official 135-mark evaluation rubric
├── TASK_LEDGER.md                      # Implementation task tracking ledger
├── MVP_Agentic_Development_Plan.md     # Detailed phase-by-phase development specifications
├── decision or assumption.md           # Engineering decision log (D-001 through D-011)
├── agentic.md                          # Historical agent execution log
└── implementation.md                   # This document: Master Engineering & Agent Guide
```

---

## 8. Verification Commands & Testing Playbook

Before committing code or submitting any phase, every agent must run these commands:

```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Run automated test suite
python -m pytest -q

# 3. Check linting and code formatting
python -m ruff check .

# 4. Verify syntax compilation across all packages
python -m compileall -q app.py pages src scripts tests

# 5. Verify local Streamlit application starts cleanly
python -m streamlit run app.py --server.headless true --server.port 8501
```
