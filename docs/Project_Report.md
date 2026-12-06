# AI-Based Student Attentiveness Detection System
## Comprehensive Formal Project Report — Semester Project Fall 2026

**Course:** AI2002: Artificial Intelligence  
**Institution:** National University of Computer and Emerging Sciences (FAST-NUCES), Islamabad Campus  
**Department:** School of Computing  
**Project Category:** Path A — Software-Based Project (Mandatory Machine Learning Core)  
**Current Target Domain:** Online classes viewed through webcam or video-call footage (recorded uploads or a connected browser webcam). After online-class validation, hybrid classrooms are the next extension and physical classrooms follow; each requires separate validation.

**Artifact status:** This Markdown source is accompanied by exported PDF and DOCX submission
artifacts in the project deliverables directory. The live demonstration and external camera
validation remain environment-dependent acceptance gates.

### Group Details
- **Eshal Fatima** (Roll No: 24I-3152) — School of Computing, FAST-NUCES Islamabad
- **Muhammad Bilal** (Roll No: 24I-3168) — School of Computing, FAST-NUCES Islamabad
- **Hanan Shafique** (Roll No: 24I-3169) — School of Computing, FAST-NUCES Islamabad

---

## Executive Summary & Abstract

In online higher-education classes, instructors may find it difficult to gauge observable visual behavior across webcam or video-call feeds while teaching. To address this challenge, we have engineered the **AI-Based Student Attentiveness Detection System**, a privacy-first, non-invasive computer vision and machine learning solution for analyzing online-class webcam/video-call footage. The current app accepts recorded video and a connected browser webcam; it does not integrate directly with conferencing platforms.

The runtime extracts facial geometry, iris/pupil cues, head pose, hand positions, and phone detections using MediaPipe and OpenCV. The classifier is a balanced Scikit-Learn **Random Forest** trained on the public Mendeley Students Attention Detection Dataset V3. The runtime extractor exposes 29 features, while the public-data classifier uses a conservative 11-feature subset: face presence/count and eye-centered nose, mouth, and pupil geometry. Pose, gaze, hand, interaction, and phone features are excluded from classifier inputs because source/runtime parity is unverified. The pipeline separately retains runtime behavior logic, including quality checks and temporal state.

Model selection and confidence calibration use a stratified validation split; the selected model is evaluated once on a separate test split. The latest locked-test result is **0.8396 macro-F1 at 83.56% coverage** for accepted rows. These are row-wise processed-feature results, not online-class video results: the dataset has no participant/session IDs or raw video. The repository implements recorded-video analysis and a WebRTC camera page; public hosting and remote camera operation have not been verified. Processing is anonymous and does not perform face recognition, biometric enrollment, or cross-session identity tracking.

---

## 1. Problem Definition & Real-World Justification

### 1.1 The Specific Real-World Problem
During online lectures, instructors may be presented with many video tiles while simultaneously delivering technical material. Manually monitoring every tile competes with teaching and can make aggregate visual trends difficult to assess:
1. **Cognitive Overload on Instructors:** Monitoring many video streams while simultaneously delivering technical lecture material is difficult.
2. **Delayed Pedagogical Feedback:** Instructors only realize students were disengaged after poor quiz performance or assignment failure, precluding real-time pedagogical adjustments.
3. **Pervasive Digital Distractions:** Online learners face non-instructional browser tabs, smartphones, and domestic distractions, resulting in silent disengagement.

### 1.2 Identified Users & Practical Need
- **Primary Stakeholders:** University professors, secondary school teachers, and teaching assistants delivering online lectures.
- **Secondary Stakeholders:** Educational researchers and curriculum designers analyzing instructional engagement curves.
- **Practical Need:** An aggregate, anonymized analytics dashboard displaying temporal visual-behavior trends in non-overlapping 5-second windows from online-class footage to help instructors reflect on lecture pacing. The output is an observational proxy, not a measure of internal attention or an individual assessment.

### 1.3 System Inputs, Outputs & Core Objectives
- **System Inputs:** Recorded online-class webcam/video-call footage (MP4, AVI, MKV) or a live webcam stream through the browser via WebRTC. Hybrid and physical-classroom inputs are outside the current scope; consider them only in that order after separate validation.
- **System Outputs:** 
  1. Annotated video playback with anonymous bounding boxes (`Face 1`, `Face 2`), visual state tags (`Attentive`, `Inattentive`, `Uncertain`), and confidence metrics.
  2. Temporal window analytics CSV/JSON exports reporting coverage, reliable attentiveness rates, and visible student counts over time.
  3. Interactive Streamlit timeline charts and downloadable analytical reports.
- **Core Objectives:**
  -   Configurable live inference target (30 FPS); achieved throughput depends on hardware and network.
  - High behavioral classification accuracy ($\ge 75\%$ Macro-F1).
  - Explicit uncertainty rejection (uncertain observations are never counted as inattentive).
  - Zero privacy violation (strict anonymity without facial identification).

### 1.4 Ethical Boundary & Disclaimer
The system measures **observable visual proxy behaviors** (eye aspect ratio, head orientation, and iris gaze direction). It does **not** measure internal neurological or cognitive attention. The system is strictly designed for **aggregate lecture pacing insights** and must **never** be used for student surveillance, attendance grading, academic discipline, or automated performance ranking.

---

## 2. Dataset Description & Preprocessing Pipeline

### 2.1 Dataset Source & Provenance
The machine learning pipeline is trained on the official **Students Attention Detection Dataset, Version 3**, published on Mendeley Data (DOI: `10.17632/smzggbnkd2.3`, licensed under Creative Commons Attribution 4.0 International).
- **Dataset Size:** 6,244 tabular records across 38 raw feature columns.
- **Source Context:** Real online learning webcam sessions capturing students engaged in attentive and inattentive learning tasks.
- **Cryptographic Verification:** SHA-256 digest `b577cb262d35f8b4b31db3bcb4132e82ed09aca0514f430178f3d3959154e685`.

### 2.2 Feature Understanding & Target Definition
- **Target Variable (`label`):** Binary operational behavior:
  - `0 = Attentive`: Facing instructional content, active viewing, note-taking.
  - `1 = Inattentive`: Turning away, head tilted down at mobile phone, closed eyes/drowsiness.
- **Class Balance:** 3,244 Attentive instances (51.9%) and 3,000 Inattentive instances (48.1%). Following deduplication (1 exact duplicate removed), 6,243 usable instances remain.
- **Feature Exclusions:** External modules present in the Mendeley file (such as proprietary YOLO phone bounding boxes, hand tracking coordinates, and categorical gaze strings) were audited and excluded because they cannot be reproduced with exact numerical parity on local edge devices.

### 2.3 Shared Runtime Contract and Conservative Classifier Schema
The runtime extractor retains a 29-feature output contract, but the classifier uses only 11 features that share a mathematical transformation between the public-data and runtime adapters:

| Index | Feature Group | Exact Columns | Physical Semantics |
| :---: | :--- | :--- | :--- |
| 1–2 | Face presence | `face_present`, `no_of_face` | Visible-face indicator and detected face count |
| 3–6 | Face landmarks | `nose_tip_{x,y}_rel`, `mouth_{x,y}_rel` | Eye-centered local coordinates, scaled by inter-eye distance |
| 7 | Face geometry | `nose_mouth_distance_rel` | Nose-to-mouth distance divided by inter-eye distance |
| 8–11 | Pupil geometry | `pupil_left_{x,y}_rel`, `pupil_right_{x,y}_rel` | Eye-centered pupil locations, ordered by local x; missing values remain `NaN` |

Both adapters use the eye line as the x-axis, orient the perpendicular y-axis toward the nose, and
scale by inter-eye distance. Runtime MediaPipe coordinates are converted to frame pixels before
normalization. This aligns the mathematical transform, not the upstream estimators or camera
distributions. The remaining 18 extracted features are excluded from classifier inputs because
source/runtime definitions are not established as equivalent; see `docs/feature_compatibility.md`.

### 2.4 Data Leakage Prevention & Preprocessing
To strictly prevent data leakage:
1. **Partitioning:** Stratified row-wise split: 70% training (4,370 rows), 15% validation (936 rows), and 15% test (937 rows), with fixed random states 42 and 43. Candidates and the final saved model are fitted on training rows; validation is used for model selection and confidence calibration; test rows are kept untouched until final evaluation.
2. **Imputation:** Imputation parameters are learned inside the training pipeline using Scikit-Learn's `SimpleImputer(strategy="median", add_indicator=True)`. Missing landmark values remain missing and are handled by the fitted imputer.
3. **Grouping limitation:** The public CSV has no participant/session identifiers. The row-wise split therefore cannot establish performance on unseen people or sessions.

---

## 3. System Architecture & Complete Pipeline Workflow

```
                                 [Input Stream]
                         Recorded Video (MP4/AVI/MKV)
                                       OR
                         WebRTC Webcam Stream (configurable 30 FPS target)
                                       │
                                       ▼
                       [Frame Sampling & Video Decode]
                                       │
                                       ▼
                         [MediaPipe Face Landmarker]
                       (478 3D Normalized Coordinates)
                                       │
                    ┌──────────────────┴──────────────────┐
                    ▼                                     ▼
          [Laplacian Blur Gate]                 [solvePnP 3D Estimator]
        Sharpness = Var(∇² I_crop)            (Computes Pitch, Yaw, Roll)
        Rejects motion-blurred faces                      │
                    │                                     │
                    └──────────────────┬──────────────────┘
                                       ▼
                       [Feature Contract Transformation]
              (29 Runtime Features -> 11 Model Inputs)
                                       │
                                       ▼
                     [Anonymous FaceTracker Engine]
            ┌──────────────────────────┴──────────────────────────┐
            ▼                                                     ▼
  [Blink Duration Tracker]                              [Running Neutral Calibration]
  - t_closed < 450ms: Transient Blink                   - Baseline Yaw & Pitch Tracking
  - t_closed ≥ 1200ms: Drowsiness                       - Eye Distance Scaling
            │                                                     │
            └──────────────────────────┬──────────────────────────┘
                                       ▼
                     [Scikit-Learn ML Classification]
                         RandomForestClassifier
                     P(Attentive), P(Inattentive)
                                       │
                                       ▼
                [Multi-Modal Behavioral Overrides & Fusion]
               - Gaze Overrides (Horizontal & Vertical)
               - Extreme Head Turn Overrides (|Yaw| > 18°)
               - Smooth Transitional Deadband Interpolation
                                       │
                                       ▼
                  [Uncertainty & Quality Rejection Gate]
        Quality < min_quality  ──► "Uncertain" (Low Quality)
        Confidence < threshold ──► "Uncertain" (Low Confidence)
        Otherwise              ──► "Attentive" or "Inattentive"
                                       │
                                       ▼
                       [Temporal Window Aggregator]
                  (Window summaries, reliable-only rate)
                                       │
                                       ▼
                       [Streamlit Web Application]
            (Video player, live preview, timeline charts, CSV/JSON)
```

---

## 4. Algorithm Selection, Architecture & Mathematical Foundations

### 4.1 Algorithm Comparison & Justification
Three candidate algorithms are compared on the same validation partition using the 11-feature public-data classifier schema:

| Algorithm Candidate | Accuracy | Balanced Accuracy | Macro-F1 | ROC-AUC | PR-AUC | Brier Score | Log Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 71.37% | 70.67% | 0.7005 | 0.7913 | 0.8087 | 0.1780 | 0.5304 |
| **HistGradientBoosting** | 79.59% | 79.37% | 0.7943 | 0.8647 | 0.8631 | **0.1450** | 0.4634 |
| **Random Forest (Selected)** | **81.41%** | **81.09%** | **0.8116** | **0.8700** | **0.8708** | 0.1427 | **0.4512** |

#### Why Random Forest Was Selected:
1. **Validation-based selection:** Random Forest has the best validation macro-F1 (**0.8116**) and balanced accuracy (**0.8109**) among the compared candidates.
2. **Scope-aware features:** The classifier uses face presence/count and harmonized eye-centered geometry. Other visual cues remain outside the trained classifier until their source/runtime definitions can be validated.
3. **Hyperparameter Architecture:**
   - Estimators: $N_{\text{trees}} = 300$, `max_depth=16`, `min_samples_leaf=2`, `min_samples_split=4`
   - Splitting Criterion: Gini Impurity: $I_G(p) = 1 - \sum_{k=0}^1 p_k^2$
   - Class Balancing: `class_weight="balanced"` to prevent bias.

### 4.2 OpenCV solvePnP 3D Head Pose Mathematics
Head orientation is solved using the **Perspective-n-Point (PnP)** problem. Six canonical 3D facial landmarks are mapped to 2D image coordinates:
- 3D Model Points: Nose tip $(0,0,0)$, Chin $(0, -63.6, -12.5)$, Left eye outer corner $(-43.3, 32.7, -26.0)$, Right eye outer corner $(43.3, 32.7, -26.0)$, Left mouth corner $(-28.9, -28.9, -24.1)$, Right mouth corner $(28.9, -28.9, -24.1)$.
- Camera Matrix $\mathbf{K}$ with focal length $f = \text{width}$:
  $$\mathbf{K} = \begin{bmatrix} f & 0 & c_x \\ 0 & f & c_y \\ 0 & 0 & 1 \end{bmatrix}, \quad c_x = \frac{w}{2}, \; c_y = \frac{h}{2}$$
- `cv2.solvePnP` computes rotation vector $\mathbf{r}$ and translation $\mathbf{t}$. Using Rodrigues' formula $\mathbf{R} = \text{Rodrigues}(\mathbf{r})$, Euler angles are decomposed:
  $$\text{pitch} = \text{atan2}(R_{2,1}, R_{2,2}), \quad \text{yaw} = \text{atan2}(-R_{2,0}, \sqrt{R_{0,0}^2 + R_{1,0}^2}), \quad \text{roll} = \text{atan2}(R_{1,0}, R_{0,0})$$
- **Physical Angle Normalization:** Pitch is normalized to the physical $[-90^\circ, +90^\circ]$ interval to resolve front-facing 180-degree branch ambiguity.

### 4.3 2D Iris Gaze Mathematics
Using MediaPipe Face Mesh's 478 dense landmarks, iris center landmarks (468 left, 473 right) are tracked relative to the eye bounding corners and eyelids:
- **Horizontal Ratio ($G_x$):**
  $$G_x = \frac{1}{2} \left( \frac{\|p_{468} - p_{133}\|_2}{\|p_{33} - p_{133}\|_2} + \frac{\|p_{473} - p_{362}\|_2}{\|p_{263} - p_{362}\|_2} \right)$$
  $G_x \approx 0.50$ indicates centered gaze. $G_x < 0.28$ or $G_x > 0.72$ triggers off-screen horizontal gaze.
- **Vertical Ratio ($G_y$):**
  $$G_y = \frac{1}{2} \left( \frac{y_{468} - y_{159}}{y_{145} - y_{159} + \epsilon} + \frac{y_{473} - y_{386}}{y_{374} - y_{386} + \epsilon} \right)$$
  $G_y > 0.75$ detects reading a phone or looking down at desk without tilting the head.

---

## 5. Multi-Modal Attention Logic & Pipeline Parity

### 5.1 Temporal Blink State Machine
Single-frame Eye Aspect Ratio ($\text{EAR} = \frac{\|p_{159} - p_{145}\|_2}{\|p_{33} - p_{133}\|_2} < 0.15$) falsely classifies natural human blinks ($100$–$400$ ms) as inattention. The upgraded `FaceTracker` tracks eye closure duration $t_{\text{closed}}$:
- **$t_{\text{closed}} < 450\,\text{ms}$ (Transient Blink):** If a prior `Attentive` or `Inattentive` prediction exists, the current predictor preserves that class at 0.80 confidence; this is not an unchanged-confidence or zero-penalty path.
- **$450\,\text{ms} \le t_{\text{closed}} < 1200\,\text{ms}$:** The current classifier's closed-eye branch falls through to the generic `"Eyes closed or looking down"` inattentive override; it does not implement a separate uncertain/mild-penalty band.
- **$t_{\text{closed}} \ge 1200\,\text{ms}$ (Sustained Eye Closure / Drowsiness):** Deterministic override to `Inattentive` ($0.95$ confidence) with reason `"Eyes closed / drowsiness (sustained)"`.

### 5.2 Adaptive Neutral Pose Auto-Calibration
Physical setups vary. The tracker collects up to 20 qualifying front-facing observations and sets its median baseline after at least five samples:
$$\Delta\text{pitch} = \text{pitch}_t - \text{median}(\text{pitch}_{\text{baseline}}), \quad \Delta\text{yaw} = \text{yaw}_t - \text{median}(\text{yaw}_{\text{baseline}})$$
$$\text{scale} = \frac{0.425}{\text{median}(\text{eye\_dist}_{\text{baseline}})}, \quad \text{eye\_distance\_rel} \leftarrow \text{eye\_distance\_rel} \times \text{scale}$$
This is runtime-only calibration for behavioral logic; `eye_distance_rel` is not a classifier input.
It is intended to mitigate individual pose and camera mounting offsets, but labeled external
validation has not established how well it does so.

### 5.3 Continuous Deadband Transitions
Instead of rigid if-else cliffs between $12^\circ$ (attentive) and $18^\circ$ (inattentive) yaw, the decision engine applies smooth linear attenuation:
$$\text{factor}_{\text{yaw}} = \frac{18.0 - |\Delta\text{yaw}|}{6.0}, \quad P_{\text{effective}} = 0.50 + (P_{\text{attentive}} - 0.50) \cdot \max(0, \text{factor}_{\text{yaw}})$$

---

## 6. Experimental Results & Performance Evaluation

### 6.1 Validation-Based Model Selection and Locked Test

The three candidates are compared on the 936-row validation partition. Random Forest is selected
by macro-F1, with balanced accuracy as a tie-breaker.

| Candidate | Validation accuracy | Balanced accuracy | Macro-F1 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 71.37% | 70.67% | 0.7005 | 0.7913 | 0.8087 |
| HistGradientBoosting | 79.59% | 79.37% | 0.7943 | 0.8647 | 0.8631 |
| **Random Forest (selected)** | **81.41%** | **81.09%** | **0.8116** | **0.8700** | **0.8708** |

The selected Random Forest is evaluated once on the 937-row untouched test partition:

| Test view | Accuracy | Balanced accuracy | Macro-F1 | ROC-AUC | Coverage |
|---|---:|---:|---:|---:|---:|
| All rows, 0.50 decision boundary | 80.04% | 79.92% | 0.7997 | 0.8657 | 100% |
| Accepted rows, validation-calibrated 0.60 confidence threshold | 84.04% | 83.90% | 0.8396 | Not reported on the accepted subset | 83.56% |

These are row-wise processed-feature results. The dataset provides neither participant/session
IDs nor raw webcam video, so they do not establish generalization to unseen people or online-class
camera footage.

### 6.2 Confidence Calibration

The confidence threshold is selected on validation predictions only, maximizing macro-F1 and
balanced accuracy subject to at least 80% coverage. This selects $C_{\text{th}}=0.60$, with
validation macro-F1 0.8533 and coverage 81.94%. The locked test split then reaches 83.56% coverage
and accepted-row macro-F1 0.8396. The runtime face-quality threshold remains configured separately:
the processed CSV has no equivalent quality score, so it is not calibrated here.

### 6.3 Evaluation Figures
All figures are saved at 300 DPI in `reports/figures/`:
1. **Confusion Matrix Heatmap (`reports/figures/confusion_matrix.png`):** Compares candidate confusion matrices on validation data.
2. **ROC & PR Curves (`reports/figures/roc_pr_curve.png`):** Compares candidate models on the same validation partition.
3. **Feature Importance Ranking (`reports/figures/feature_importance.png`):** Ranks only the 11 classifier inputs.
4. **Candidate Comparison (`reports/figures/model_comparison.png`):** Compares Logistic Regression, Random Forest, and HistGradientBoosting validation metrics.

---

## 7. Streamlit Application & Cloud Deployment

### 7.1 Architecture & Features
- **Main Page (`app.py`):** Video upload interface with progress bar, annotated video player, preview image inspector, timeline area charts, and 5 separate CSV/JSON artifact downloads.
- **Live Camera Page (`pages/2_Live_Camera.py`):** WebRTC camera feed with live bounding box overlays, inference FPS counter, latency tracker, and optional annotated MP4 session recorder. The configured 30 FPS is a target, not a guaranteed achieved rate.
- **Asset bootstrap (`src/bootstrap.py`):** Application startup checks model compatibility and required assets, downloads verified public assets when absent, and trains the model when missing or incompatible. This code path does not itself prove a successful hosted deployment.
- **WebRTC STUN configuration:** Google STUN servers are configured in `rtc_configuration` to assist ICE connectivity. STUN does not guarantee connections through every firewall/NAT; hosted operation remains to be tested.

---

## 8. Verification & Reliability Suite

The repository includes an automated test suite for training/evaluation splits, feature adaptation,
runtime behavior, and application boundaries. The test count and latest run are maintained by CI
rather than copied into this report:
- **Feature Contract:** Tests the 29-field extractor schema, 11-field classifier schema, shared synthetic coordinate transformation, zero-pupil missingness, and multi-face hand/phone association.
- **Boundary & Malformed Inputs:** Tests empty videos, corrupted columns, missing face observations, and extreme head poses.
- **Behavioral Logic Verification:** Unit tests for blink preservation, sustained drowsiness detection, cell-phone override, vertical gaze down/up, and neutral pose auto-calibration.
- **Quality & Sharpness Verification:** Unit tests verify fixed-scale Laplacian sharpness behavior across resized inputs and rejection below the experimental cutoff; this proxy does not identify motion blur specifically.
- **Ruff & Static Analysis:** 100% compliance with strict formatting rules (`python -m ruff check .` returns 0 errors).
- **Bytecode Compilation:** Verified via `python -m compileall -q app.py pages src scripts tests`.

---

## 9. Conclusion & Future Roadmap

The project delivers a working local application and a reproducible public-data processed-feature
baseline for its current online-class target. The selected model's locked-test macro-F1 is **0.8396
on accepted rows at 83.56% coverage**; all-row macro-F1 at the default decision boundary is 0.7997.
These are not webcam-video or unseen-participant results. Independent camera validation and public
deployment remain open. Alerts are future work; hybrid and physical classrooms require separate
validation.

### Future Work:
1. **Lightweight Temporal GRU/LSTM:** Training a temporal sequence model directly on sliding landmark windows to capture multi-second behavioral dynamics.
2. **Online-Class Instructor Support:** Explore a browser extension for Zoom/Google Meet that surfaces subtle notifications when aggregate visual-behavior estimates drop below a defined threshold for consecutive windows.

---
*Report submitted in fulfillment of the requirements for AI2002: Artificial Intelligence, FAST-NUCES Islamabad, Fall 2026.*
