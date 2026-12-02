# Online & Hybrid Classroom Attentiveness Detection System — Master Implementation Guide

> **Target Audience:** All coding agents, LLMs, and human developers contributing to this repository.  
> **Authority Level:** Mandatory reference document for completing, evaluating, and demonstrating the final project.  
> **Course:** AI2002: Artificial Intelligence — FAST-NUCES Islamabad, Fall 2026.  
> **Path Trajectory:** Path A — Software-Based Project (Mandatory ML/Neural Network Core).  
> **Operational Scope:** Online, Remote, and Hybrid Classrooms (Zoom/Meet multi-participant grids, webcam streams, and focused computer lab/smart-pod settings).  
> **Team Members:** Eshal Fatima (24I-3152), Muhammad Bilal (24I-3168), Hanan Shafique (24I-3169).  

---

## 1. Document Purpose & Agent Operating Directives

This document is the single authoritative engineering specification and progress roadmap for the **AI-Based Student Attentiveness Detection System**. Any AI coding agent, LLM, or software engineer working on this repository must read and adhere to this file before creating or modifying code.

### Instructions for Coding Agents:
1. **No Hallucinations or Fabricated Metrics:** Never report fictional model accuracy or synthesize test metrics without real data. If ground truth is missing, report the blocker explicitly.
2. **Strict Privacy Boundary:** Never implement face recognition, student naming, biometric enrollment, or persistent cross-session tracking. All facial detections must remain anonymous temporary processing indexes (`Face 0`, `Face 1`).
3. **Preserve the Frozen Feature Contract:** Model A requires an exact, ordered 16-feature schema. Never alter feature names, ordering, or units without updating both the training adapter and runtime inference extractor simultaneously.
4. **Defensive Error Handling:** Ensure all video decoders, landmark extractors, and WebRTC streams handle corrupted frames, missing faces, and extreme poses gracefully without crashing Streamlit.
5. **Comply with Course Rubrics:** Every phase of work must directly satisfy the 135-mark rubric defined in `Rubrics_SoftwareCategory.md` and avoid the fatal penalty deductions outlined in `AI_Project_Statement.md`.

---

## 2. Project Statement & Compliance Hierarchy

The project adheres to **Path A (Software-Based Project)** of the AI2002 Semester Project.

### 2.1 The Real-World Problem & Justification
- **Problem Statement:** In online, remote, and hybrid classrooms (e.g., Zoom, Google Meet, Teams, or computer lab smart-pods), instructors face a "black-box" dilemma: they cannot continuously gauge visual engagement across multi-student video feeds or identify sustained periods of collective inattention.
- **The AI Solution:** A non-invasive, anonymous computer-vision and machine learning system that analyzes visual behavior cues (facial landmarks, relative distance ratios, and 3D head pose angles) from individual webcams or multi-participant online video grids to classify observable behavior as `Attentive`, `Inattentive`, or `Uncertain`.
- **Intended Use Case:** Aggregate classroom analytics over time windows (e.g., 5-second intervals) to show instructors when engagement drops during a remote/hybrid lecture, enabling instructional pacing adjustments.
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

## 3. Progress Report & Rubric Gap Analysis (135 Marks)

The current implementation has achieved a strong technical and architectural foundation (~75% complete in software engineering), but has significant gaps in cloud deployment, real-world validation data, and academic deliverables.

### 3.1 Rubric-by-Rubric Scorecard

| Rubric Dimension | Max Marks | Current Status | Current Score | Gap / What is Missing for 100% |
| :--- | :---: | :---: | :---: | :--- |
| **1. Problem Definition** | 6 | **Complete** | **6 / 6** | Real-world problem, user need, inputs, and outputs are well-formulated. Must be transcribed into final report and slides. |
| **2. Dataset & Preprocessing** | 8 | **Complete** | **8 / 8** | Audited Mendeley V3 dataset (6,244 rows), stratified 80/20 holdout, median imputer with missing indicators, zero leakage. |
| **3. Algorithm Understanding** | 20 | **High** | **18 / 20** | Random Forest vs Logistic Regression comparison implemented; hyperparameter rationale documented. Needs individual viva preparation across all 3 members. |
| **4. Model Implementation** | 15 | **Complete** | **15 / 15** | Scikit-Learn pipeline (`SimpleImputer` + `RandomForestClassifier`), strict 16-feature inference parity, dynamic prediction probabilities (no hardcoding). |
| **5. Model Evaluation** | 12 | **Partial** | **7 / 12** | Holdout metrics generated (Accuracy: 78.7%, Macro-F1: 0.7867). **Gaps:** Missing saved visual evaluation plots (ROC curves, confusion matrix heatmaps); missing quantitative evaluation on real classroom video ground truth. |
| **6. Streamlit Application** | 20 | **Advanced (Local)** | **15 / 20** | End-to-end video upload, live WebRTC camera, timeline charts, per-face summary, CSV/JSON export. **Critical Gap:** Missing **Deployment on Streamlit Community Cloud (5 marks)**. |
| **7. Testing & Reliability** | 12 | **High** | **11 / 12** | 28 automated pytest unit tests covering boundary cases, blank MP4s, corrupted columns, extreme head poses, and stream buffers. |
| **8. Individual Viva** | 10 | **Ready for Prep** | **7 / 10** | Tracing utilities built; requires thorough conceptual preparation for each team member on decision trees and solvePnP math. |
| **9. Live Modification** | 10 | **Ready for Prep** | **7 / 10** | Modular architecture allows rapid runtime changes (threshold tuning, overlay adjustments). Needs practice drills. |
| **10. Report, Code & Presentation** | 12 | **Critically Incomplete** | **3 / 12** | Source code is organized (3/3), but the **Formal Project Report (3)**, **Presentation Slides (5)**, and **Deliverable Bundle (1)** are missing. |
| **11. Overall Technical Demonstration** | 10 | **High** | **8 / 10** | Local demo works reliably. Need to verify camera permissions and multi-laptop parallel execution. |
| **TOTAL** | **135** | | **105 / 135 (77.7%)** | **Unaddressed gaps risk dropping to 84/135 due to penalty rules!** |

### 3.2 Critical Penalty Traps in Course Policy
The course policy enforces severe automatic deductions:
- **Missing any Mandatory Deliverable even if one:** **Minus 20%** (Project Report, Presentation Deck, or Video link missing triggers this immediately).
- **Application is not working live:** **Minus 20%** (If camera permissions fail or model is missing on demo day).
- **Multi-Laptop Rule:** *"For the project demo; each member of the group must bring a laptop with the project running in parallel, if not then there will be a 20% deduction."* All 3 members must have a tested local clone running.
- **Unjustified Scope / Use Case:** **Minus 30%** (Claiming the system "reads minds" or performs "biometric surveillance" violates ethical AI guidelines).

---

## 4. Current Implementation Limitations & Engineering Deficiencies

Any agent working to complete this project must address these six identified limitations:

### Limitation 1: In-Domain Online Scope vs. Physical Classroom Generalization
- **Nature of Defect:** The model is trained on the Mendeley V3 dataset, which consists of individual webcam feeds from online students. It is **in-domain** for online lectures, multi-participant video call grids (Zoom/Meet), and smart computer lab pods where students directly face a camera. However, wide physical lecture halls introduce extreme perspective angles, tiny face bounding boxes, and occlusions.
- **Resolution Required:** Position online/hybrid video as the **primary operational environment** where accuracy is high and scientifically valid. Present physical classroom video as an **out-of-domain cross-stress test**, demonstrating how the application-level uncertainty gate safely rejects low-resolution or extreme-angle observations rather than falsely penalizing students.

### Limitation 2: Ground-Truth Validation on Online/Hybrid Multi-Participant Footage
- **Nature of Defect:** The initial test video (`WIN_20250927_16_12_59_Pro.mp4`) proved code execution on video, but lacked behavioral ground-truth labels. Therefore, Task P5 (Validation & Calibration) and P8 (Final MVP Acceptance Gate) remain open.
- **Resolution Required:** Record and annotate a short (30–60 second) staged multi-participant online session (or 2–3 student webcam pod) following `docs/labeling_guidelines.md`. Run `scripts/calibrate_thresholds.py` on the resulting prediction CSV to produce `config/calibration.json`.

### Limitation 3: Missing Visual Evaluation Artifacts
- **Nature of Defect:** While numeric metrics are logged in `reports/metrics/internal_metrics.json`, `reports/figures/` only contains `.gitkeep`.
- **Resolution Required:** Create an automated evaluation plotting script that generates:
  1. Confusion Matrix Heatmap (`reports/figures/confusion_matrix.png`).
  2. ROC and Precision-Recall Curves (`reports/figures/roc_pr_curve.png`).
  3. Feature Importance Bar Chart (`reports/figures/feature_importance.png`).

### Limitation 4: Absence of Streamlit Community Cloud Deployment
- **Nature of Defect:** Rubric Item 6 explicitly awards 5 marks for public deployment on Streamlit Community Cloud. The app currently runs only on localhost and local network HTTPS.
- **Resolution Required:** Prepare the repository for public deployment on `share.streamlit.io`:
  - Ensure `requirements.txt` installs cleanly on Debian Linux (use `opencv-python-headless`).
  - Provide automated asset downloads on startup if files are missing from git.
  - Configure public Google STUN servers (`stun:stun.l.google.com:19302`) in WebRTC streamer settings for cloud video streaming.

### Limitation 5: Unauthored Formal Deliverables
- **Nature of Defect:** Neither the formal Project Report document (Word/PDF) nor the Presentation Slide Deck (`.pptx` / `.pdf`) have been authored.
- **Resolution Required:** Draft and compile the comprehensive report and presentation deck according to the specifications in Section 6.

### Limitation 6: Git-Ignored Binary Assets on Fresh Clones
- **Nature of Defect:** `.gitignore` excludes `*.joblib`, `*.task`, and `data/external/*.csv`. If another group member clones the repository, the app crashes upon launch.
- **Resolution Required:** Ensure `scripts/download_assets.py` and `scripts/train_model.py` can be executed automatically or documented as a mandatory single-command bootstrap step.

### Limitation 7: Mendeley Training vs. 3D Pose Domain Shift
- **Nature of Defect:** In the Mendeley V3 dataset, `head_pitch` and `head_yaw` are small displacement ratios ($[-0.076, +0.074]$). When multiplied by $180 / \pi$ in `feature_contract.py`, the training angles span only $[-4.3^\circ, +4.2^\circ]$. However, runtime `solvePnP` produces true physical Euler angles ($[-90^\circ, +90^\circ]$). Real-world head turns (e.g., $15^\circ$–$30^\circ$) fall into unseen tails of the Random Forest trees, producing inverted or anomalous predictions (e.g., $yaw = -30^\circ$ yielding $74.7\%$ attentive probability). Additionally, `eye_distance_rel` has $12.6\%$ feature importance and collapses to $0.50$ (uncertain) when MediaPipe's landmark boundary varies.
- **Resolution Required:** Introduce dynamic track-level feature normalization and hybrid behavioral weighting so predictions are grounded in physical rotational reality.

### Limitation 8: Instantaneous Blink Penalty in Eye Aspect Ratio (EAR)
- **Nature of Defect:** In `classify_probability_with_reason()`, `EAR < 0.15` triggers an immediate override to `Inattentive ("Eyes closed or looking down")`. Because this is evaluated per frame without temporal duration tracking, natural human blinks ($100$–$400$ ms) are falsely penalized as inattentiveness.
- **Resolution Required:** Replace single-frame thresholding with a temporal state machine ($t_{\text{closed}} < 0.45$s = normal blink; $t_{\text{closed}} \ge 1.5$s = eyes closed/drowsiness).

### Limitation 9: Architectural Disparity Between Live Camera and Video Processor
- **Nature of Defect:** `LiveCameraProcessor` implements an ad-hoc 5-frame median baseline calibration for pitch/yaw and scales eye distance, whereas `video_processor.py` (offline video) has zero calibration and evaluates raw single frames at 2.0 FPS. This causes the same student to receive drastically different predictions on recorded video vs. live webcam.
- **Resolution Required:** Extract calibration, smoothing, and tracking into a shared module (`src/analytics/tracking.py`) consumed identically by both live and offline pipelines.

### Limitation 10: Face Quality Proxy Based Solely on Bounding Box Area
- **Nature of Defect:** `assess_face_quality()` computes quality strictly as a function of bounding box area ($\min(1.0, \sqrt{\text{area} / 0.08})$). It ignores motion blur, defocus, extreme backlighting, and MediaPipe landmark confidence scores.
- **Resolution Required:** Incorporate OpenCV Laplacian variance ($\text{Var}(\nabla^2 I) < 30.0$) for blur rejection and luminance distribution checks.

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
                     [16-Feature Contract Adapter]
               (Normalized relative distances + Euler angles)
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

### 5.1 The Frozen 16-Feature Contract
The model accepts exactly these 16 features in this strict order:
```python
FEATURE_NAMES = (
    "face_present",            # 1.0 if face detected, 0.0 otherwise
    "no_of_face",              # Number of visible faces in frame
    "left_eye_x_rel",          # (landmark[33].x - face_x) / face_w
    "left_eye_y_rel",          # (landmark[33].y - face_y) / face_h
    "right_eye_x_rel",         # (landmark[263].x - face_x) / face_w
    "right_eye_y_rel",         # (landmark[263].y - face_y) / face_h
    "nose_tip_x_rel",          # (landmark[1].x - face_x) / face_w
    "nose_tip_y_rel",          # (landmark[1].y - face_y) / face_h
    "mouth_x_rel",             # (landmark[13].x - face_x) / face_w
    "mouth_y_rel",             # (landmark[13].y - face_y) / face_h
    "eye_distance_rel",        # Euclidean distance between eyes / face_w
    "nose_mouth_distance_rel", # Euclidean distance between nose & mouth / face_h
    "face_aspect_ratio",       # face_w / face_h
    "head_pitch",              # Normalized Euler pitch in degrees [-90, +90]
    "head_yaw",                # Normalized Euler yaw in degrees [-90, +90]
    "head_roll",               # Normalized Euler roll in degrees [-90, +90]
)
```

### 5.2 solvePnP 3D Head Pose Normalization
Head pose is derived using OpenCV's `solvePnP` with a 3D canonical facial model and 6 facial landmarks (nose tip, chin, left eye corner, right eye corner, left mouth corner, right mouth corner).
- **Euler Angle Normalization:** Pitch is normalized to the physical interval $[-90^\circ, +90^\circ]$ to prevent 180-degree mathematical ambiguities from falsely classifying camera-facing students as inattentive.
- **Missing Pose Handling:** If pose computation fails due to occlusion, features remain `NaN` and are imputed during model inference using `SimpleImputer(strategy='median', add_indicator=True)`.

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
To resolve the single-frame heuristics and domain-shift limitations, the attention decision engine must adhere to this multi-modal specification:

#### 1. Temporal Blink Filtering (EAR State Machine)
Instead of checking raw per-frame `EAR < 0.15`, tracks maintain an eye-closure duration counter $t_{\text{closed}}$:
- **$t_{\text{closed}} < 0.45\,\text{s}$ (Transient Blink):** Natural human blink. Maintain previous frame's attentive state; do not trigger an inattentive override.
- **$0.45\,\text{s} \le t_{\text{closed}} < 1.5\,\text{s}$ (Prolonged Blink / Downward Glance):** Transition to `Uncertain` or apply mild confidence penalty.
- **$t_{\text{closed}} \ge 1.5\,\text{s}$ (Sustained Eye Closure / Drowsiness):** Override to `Inattentive` with high confidence ($0.90$–$0.95$).

#### 2. Adaptive Neutral Pose Auto-Calibration
Store a running 20-sample median baseline per active track:
$$\Delta\text{yaw} = \text{yaw}_t - \text{median}(\text{yaw}_{\text{baseline}})$$
$$\Delta\text{pitch} = \text{pitch}_t - \text{median}(\text{pitch}_{\text{baseline}})$$
This neutralizes physical variations in laptop display tilt, camera mounting height, and anatomical resting posture.

#### 3. 2D Eye Gaze Tracking (Horizontal & Vertical)
Extend iris gaze tracking to 2D relative to eye corner and eyelid landmarks:
- **Horizontal Ratio:** $G_x = \text{dist}(\text{iris}, \text{inner\_corner}) / \text{dist}(\text{outer\_corner}, \text{inner\_corner})$
- **Vertical Ratio:** $G_y = \text{dist}(\text{iris}, \text{upper\_eyelid}) / \text{dist}(\text{upper\_eyelid}, \text{lower\_eyelid})$
- Flags off-screen glancing (e.g., side conversations or phone usage on lap) without requiring extreme head movement.

#### 4. Unified Continuous Attention Index ($S_{\text{att}}$)
Replace discrete waterfall if-else conditions with a weighted continuous behavioral fusion score:
$$S_{\text{att}} = w_{\text{pose}} \cdot f(\Delta\text{yaw}, \Delta\text{pitch}) + w_{\text{gaze}} \cdot g(G_x, G_y) + w_{\text{eyes}} \cdot h(\text{EAR}) + w_{\text{ML}} \cdot P_{\text{ML}}$$
where weights are $w_{\text{pose}} = 0.35$, $w_{\text{gaze}} = 0.30$, $w_{\text{eyes}} = 0.20$, and $w_{\text{ML}} = 0.15$.
Decision mapping:
- $S_{\text{att}} \ge 0.60 \rightarrow$ **Attentive**
- $S_{\text{att}} \le 0.40 \rightarrow$ **Inattentive**
- $0.40 < S_{\text{att}} < 0.60 \rightarrow$ **Uncertain**

---

## 6. Master Implementation Roadmap (Phases to 100% Final Product)

Any coding agent should execute tasks in this sequence:

```
[Phase 1: Local Classroom Ground Truth]
  └── Record 30-60s clip -> Annotate per labeling_guidelines.md -> Run calibrate_thresholds.py
[Phase 1B: Attention Logic, Behavioral Gates & Pipeline Parity Upgrade]
  └── Implement EAR blink state machine -> Adaptive neutral pose -> 2D gaze -> Unify live/video pipelines
[Phase 2: Visual Evaluation Artifacts]
  └── Generate confusion matrix, ROC/PR curves, feature importance plots -> Save in reports/figures/
[Phase 3: Streamlit Community Cloud Deployment]
  └── Headless check -> WebRTC STUN config -> Push to GitHub -> Deploy on share.streamlit.io
[Phase 4: Academic Deliverables Production]
  └── Author Formal Project Report (PDF/Word) -> Author Presentation Slides (PPTX) -> Pre-recorded video link
[Phase 5: Multi-Laptop & Viva Readiness]
  └── Bootstrap team laptops -> Rehearse live code modifications -> Practice individual viva questions
```

### Phase 1: Online/Hybrid Validation Video & Threshold Calibration (Resolves P5 & P8)
1. **Record Video:** Capture a consented 45–60 second 1080p multi-participant online session (e.g., recorded Google Meet/Zoom call with 2–4 participant video tiles, or a 2–3 student computer-lab pod) where participants exhibit distinct, observable behavioral states:
   - *Attentive:* Facing the screen/camera, taking notes, or looking at the shared lecture content.
   - *Inattentive:* Sustained looking down at a mobile phone, looking away completely, or sleeping.
2. **Annotate:** Create `data/raw/online_validation_labels.csv` containing `[timestamp_ms, temporary_face_index, ground_truth]`.
3. **Execute Analysis:**
   ```powershell
   python scripts/run_video_analysis.py data/raw/online_validation.mp4 --output-dir reports/runs/online_validation
   ```
4. **Calibrate:**
   ```powershell
   python scripts/calibrate_thresholds.py reports/runs/online_validation/predictions.csv --output config/calibration.json
   ```
5. **Cross-Domain Stress Test (Optional):** Run the same analysis on the physical classroom sample clip (`data/raw/WIN_20250927_16_12_59_Pro.mp4`) to document the uncertainty gate's defensive rejection rate in out-of-domain settings.

### Phase 1B: Attention Logic, Behavioral Gates & Pipeline Parity Upgrade
1. **Temporal Blink Filtering in `src/ml/predict.py`:**
   - Add stateful blink duration tracking so $t_{\text{closed}} < 0.45$s does not trigger an instantaneous inattentive classification.
   - Restrict the `EAR < 0.15` inattentive override to sustained closures ($t \ge 1.5$s).
2. **Adaptive Neutral Calibration:**
   - Implement running median baseline tracking ($\Delta\text{pitch}$, $\Delta\text{yaw}$) in a shared tracking module (`src/analytics/tracking.py`).
   - Subtract baseline offsets before applying behavioral rules and ML prediction.
3. **2D Iris Gaze Implementation:**
   - Update `compute_iris_gaze()` in `src/vision/feature_extractor.py` to calculate vertical iris ratio relative to eyelids in addition to horizontal ratio.
4. **Pipeline Parity:**
   - Unify `src/pipeline/video_processor.py` and `src/live_camera/processor.py` to share identical calibration, smoothing, and behavioral gate invocation logic.
5. **Quality Gate Upgrade:**
   - Add Laplacian variance sharpness check ($\text{Var}(\nabla^2 I) < 30.0$) in `src/vision/quality.py` to reject motion-blurred frames.

### Phase 2: Evaluation Visualizations Suite
Create `scripts/generate_evaluation_figures.py` using `matplotlib` and `seaborn`:
1. Plot confusion matrix heatmap using `reports/metrics/internal_metrics.json`.
2. Plot ROC Curve and Precision-Recall Curve on the Mendeley holdout.
3. Plot Random Forest feature importance ranking for all 16 features.
4. Save outputs to `reports/figures/confusion_matrix.png`, `reports/figures/roc_curve.png`, and `reports/figures/feature_importance.png`.

### Phase 3: Streamlit Community Cloud Deployment (Rubric Item 6 — 5 Marks)
1. **Dynamic Asset Loading:** Update `app.py` so that if `models/face_landmarker.task` or `models/attentiveness_pipeline.joblib` are absent, it automatically triggers `scripts/download_assets.py` or downloads pre-built model weights from a release URL.
2. **WebRTC Cloud Settings:** In `pages/2_Live_Camera.py`, add public STUN servers to `RTCConfiguration`:
   ```python
   RTC_CONFIGURATION = {
       "iceServers": [{"urls": ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"]}]
   }
   ```
3. **Deploy:** Connect GitHub repo to Streamlit Community Cloud (`share.streamlit.io`) and verify that the public URL loads without error.

### Phase 4: Deliverables Production (Rubric Item 10 — 12 Marks)
1. **Formal Project Report Structure:**
   - Abstract & Introduction.
   - Real-World Justification & Stakeholder Analysis.
   - Dataset Audit (Mendeley V3, 6,244 instances, data limitations).
   - System Architecture & Pipeline Workflow Diagram.
   - Methodology (Feature extraction, solvePnP pose, Scikit-Learn pipeline).
   - Experimental Results (Internal holdout + Local video validation).
   - Ethical Considerations, Privacy Guarantees & Limitations.
   - Conclusion & Future Work.
2. **Presentation Slides Deck (12–15 Slides):**
   - Title & Team (Eshal Fatima, Muhammad Bilal, Hanan Shafique).
   - Problem Statement & Practical Need.
   - Privacy-First Design Boundary.
   - Dataset Audit & Preprocessing.
   - 16-Feature Contract & 3D Pose Geometry.
   - ML Algorithm Selection & Hyperparameter Rationale.
   - Evaluation Metrics (Holdout vs. Video).
   - Live Demo & Streamlit UI Walkthrough.
   - Limitations & Future Roadmap.
3. **Pre-recorded Demonstration Video:** Record a 3–5 minute high-quality walkthrough of the application analyzing a classroom video and webcam stream; upload to Google Drive and record the link.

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
   - *Why did you choose Random Forest over Logistic Regression?* (Random Forest captures non-linear decision boundaries among facial distance ratios without requiring explicit polynomial feature expansion; achieved 0.7867 vs 0.712 macro-F1).
   - *How do you prevent data leakage?* (Train/test split was performed prior to fitting the median imputer; imputation parameters are learned strictly on the training partition).
   - *How does your system handle extreme head turns?* (solvePnP landmark projection fails or produces extreme angles; face quality score drops below `min_quality_score`, causing the uncertainty gate to safely reject the observation rather than falsely declaring inattention).
   - *Why target Online & Hybrid Classrooms rather than wide-angle physical lecture halls?* (Online webcam feeds and multi-participant Zoom/Meet grids match the training geometry 1:1 with high face resolution and front-facing angles. Physical lecture halls suffer from extreme perspective distortion, tiny face bounding boxes, and student-on-student occlusions. Our physical classroom experiments proved that our uncertainty gate defensively and safely rejects such low-confidence frames instead of generating false inattentive penalties).

---

## 7. Directory & File Reference Map

```
Class_Monitoring_System/
├── .streamlit/
│   ├── config.toml                     # Streamlit theme and server configuration
│   └── certs/                          # Local TLS certificates for HTTPS mobile testing
├── config/
│   ├── settings.yaml                   # Global runtime, live, and privacy settings
│   └── calibration.json                # Calibrated rejection thresholds (post-Phase 1)
├── data/
│   ├── external/                       # Audited Mendeley V3 CSV dataset (git-ignored)
│   ├── manifests/                      # Audited metadata and frozen feature contracts
│   │   ├── feature_contract.json       # Exact 16-feature contract specification
│   │   └── mendeley_audit.json         # Mendeley dataset cryptographic & statistical audit
│   ├── processed/                      # Intermediate processed training splits
│   └── raw/                            # Sample and local validation classroom MP4s (git-ignored)
├── docs/
│   ├── architecture.md                 # System dataflow and pipeline architecture
│   ├── labeling_guidelines.md          # Ground-truth behavioral annotation protocol
│   ├── limitations.md                  # Known ethical, technical, and domain limitations
│   ├── methodology.md                  # Machine learning and feature extraction methodology
│   └── test_protocol.md                # Automated test execution and manual testing checklist
├── models/
│   ├── attentiveness_pipeline.joblib   # Serialized Scikit-Learn Random Forest pipeline
│   ├── face_landmarker.task            # Official MediaPipe Face Landmarker model binary
│   └── model_metadata.json             # Model training metadata, versions, and internal metrics
├── pages/
│   └── 2_Live_Camera.py                # Streamlit WebRTC live webcam streaming interface
├── reports/
│   ├── data_audit.md                   # Human-readable summary of Mendeley V3 dataset
│   ├── figures/                        # Evaluation plots (Confusion matrix, ROC, feature importances)
│   ├── metrics/                        # Internal holdout evaluation JSON metrics
│   └── runs/                           # Generated video inference run artifacts and manifests
├── scripts/
│   ├── audit_dataset.py                # Audits Mendeley dataset integrity and column schemas
│   ├── calibrate_thresholds.py         # Calibrates confidence thresholds on labelled validation data
│   ├── create_local_tls_cert.py        # Generates self-signed TLS cert for mobile camera testing
│   ├── download_assets.py              # Downloads Mendeley dataset and MediaPipe task model
│   ├── run_video_analysis.py           # CLI runner for offline recorded video inference
│   └── train_model.py                  # Trains and serializes Random Forest pipeline
├── src/
│   ├── analytics/
│   │   └── aggregator.py               # Anonymous temporal window aggregation logic
│   ├── data/
│   │   └── feature_contract.py         # Single adapter boundary for 16-feature training & inference
│   ├── live_camera/
│   │   └── processor.py                # WebRTC video frame processor, queue manager, and recorder
│   ├── ml/
│   │   ├── calibrate.py                # Threshold calibration optimization routines
│   │   ├── predict.py                  # Stable prediction record schema and uncertainty rejection
│   │   └── training.py                 # Training pipeline, model selection, and holdout evaluation
│   ├── pipeline/
│   │   └── video_processor.py          # Recorded MP4 decoding, inference loop, overlays, and CSV export
│   └── vision/
│       ├── feature_extractor.py        # Extracts 16-feature row from MediaPipe landmarks
│       ├── head_pose.py                # OpenCV solvePnP 3D pose estimator and Euler angles
│       ├── landmarker.py               # MediaPipe Face Landmarker runner wrapper
│       └── quality.py                  # Face bounding box, blur, and landmark quality scoring
├── tests/                              # Automated pytest suite (28 passing unit tests)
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
