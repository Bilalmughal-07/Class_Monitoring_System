# AI-Based Student Attentiveness Detection System
## Technical Presentation Slide Deck (15 Slides)

**Artifact status:** This is the slide content in Markdown, not an exported `.pptx` or `.pdf`.
Internal holdout metrics below are not evidence of online-class video performance. The current
target is online classes; hybrid and physical classrooms are future extensions requiring separate
validation. The project has not verified a public Streamlit deployment.

**Course:** AI2002: Artificial Intelligence — Fall 2026  
**Institution:** FAST-NUCES, Islamabad Campus  
**Project Path:** Path A — Software-Based Project (Mandatory Machine Learning Core)  
**Team Members:**  
- Eshal Fatima (24I-3152)  
- Muhammad Bilal (24I-3168)  
- Hanan Shafique (24I-3169)  

---

### Slide 1: Title Slide
- **Header:** AI-Based Student Attentiveness Detection System
- **Subtitle:** Anonymous Visual-Behavior Analysis for Online Classes
- **Course:** AI2002 — Artificial Intelligence (Fall 2026)
- **Institution:** National University of Computer & Emerging Sciences (FAST-NUCES), Islamabad
- **Team Members:**
  - Eshal Fatima (24I-3152)
  - Muhammad Bilal (24I-3168)
  - Hanan Shafique (24I-3169)
- **Presenter Note:** "Good morning respected evaluators. Today, we present our semester project on anonymous AI-based student attentiveness detection."

---

### Slide 2: The Real-World Problem & Motivation
- **The Black-Box Dilemma in Online Teaching:**
  - Instructors lecturing over Zoom, Google Meet, or Teams cannot gauge whether students are visually engaged across dozens of video tiles.
  - Traditional monitoring causes cognitive overload; instructors cannot lecture and monitor 30+ streams simultaneously.
  - Feedback is delayed until exams or assignments, preventing real-time pacing adjustments.
- **The Solution:**
  - An automated, non-invasive computer vision & machine learning system that aggregates observable visual engagement cues over time windows (e.g., 5 seconds) to give instructors actionable pacing feedback.

---

### Slide 3: Ethical AI & Privacy Boundary (Non-Negotiable)
- **Zero Face Recognition:** The system detects faces anonymously. No student names, facial identification, or biometric templates are stored.
- **Temporary Ephemeral Identifiers:** Faces are indexed purely for short-term frame tracking (`Face 1`, `Face 2`) within an active video session.
- **Behavioral Proxies vs. Mind-Reading:**
  - We measure *observable visual proxy cues* (head pose, eye aspect ratio, iris gaze).
  - We do *not* claim to measure internal cognitive attention or mental states.
- **Strictly Non-Disciplinary:** Intended solely for aggregate lecture pacing insights; never for grading, attendance, or disciplinary action.

---

### Slide 4: Current Scope & Future Extensions
- **Current Target: Online Classes**
  - The app analyzes recorded online-class webcam/video-call footage or a connected browser webcam. It does not connect directly to Zoom, Google Meet, or other conferencing platforms.
  - The Mendeley dataset is from an online-learning context, making online webcam footage the closest intended use; exact feature-semantic and performance parity remains unvalidated.
- **Future Extensions, Not Current Claims**
  - After online-class validation, hybrid classrooms are the next extension; first define the camera setup and validate on representative, consented recordings.
  - Physical classrooms follow as a later extension: wide views can introduce perspective distortion, small faces, and occlusion. Performance must be independently validated before any such use.

---

### Slide 5: Audited Training Dataset (Mendeley V3)
- **Dataset DOI:** `10.17632/smzggbnkd2.3` (CC BY 4.0 International)
- **Sample Count:** 6,244 raw instances $\rightarrow$ 6,243 deduplicated usable records.
- **Target Variable (`label`):**
  - `0 = Attentive`: 3,244 instances (51.9%)
  - `1 = Inattentive`: 2,999 instances (48.1%)
- **Data Quality & Leakage Prevention:**
  - 1 exact duplicate row pruned before splitting.
  - Stratified 80/20 train/test holdout (4,994 training rows, 1,249 holdout test rows).
  - Scikit-Learn `SimpleImputer(strategy="median", add_indicator=True)` fitted strictly on training partition.

---

### Slide 6: The Frozen 29-Feature Multi-Modal Contract (Option A)
- **Maximizing Accuracy Without Training-Serving Skew:**
  - Upgraded from the 16-feature baseline (**79.26%**) to a **29-feature MediaPipe multi-modal contract**:
    - **1–16 (Core Face & Pose):** Presence, count, relative eye/nose/mouth coordinates, `eye_distance_rel`, `nose_mouth_distance_rel`, `face_aspect_ratio`, 3D `head_pitch/yaw/roll`.
    - **17–21 (Iris & Gaze):** `pupil_left_{x,y}_rel`, `pupil_right_{x,y}_rel` (landmarks 468 & 473), and `gaze_on_screen`.
    - **22–26 (Hands):** `hand_count`, `left_hand_{x,y}`, `right_hand_{x,y}` via `HandLandmarker`.
    - **27–29 (Phone Distraction):** `hand_obj_interaction`, `phone_present`, `phone_conf` via `ObjectDetector` (`efficientdet_lite0`).

---

### Slide 7: Computer Vision Extraction Pipeline
- **MediaPipe Face Landmarker:**
  - Detects 478 3D normalized landmarks per visible face.
- **OpenCV solvePnP Head Pose:**
  - Maps 6 canonical 3D facial points (nose, chin, eyes, mouth) to 2D image coordinates.
  - Solves the Perspective-n-Point problem via iterative Levenberg-Marquardt optimization.
  - Decomposes Rodrigues rotation matrix into true physical Euler angles (pitch, yaw, roll).
  - Normalizes pitch to $[-90^\circ, +90^\circ]$ to eliminate 180° front-facing ambiguities.
- **Laplacian Variance Blur Gate:**
  - Evaluates image sharpness: $\sigma^2 = \text{Var}(\nabla^2 I_{\text{crop}})$.
  - Rejects motion-blurred frames ($\sigma^2 < 20.0$) as `Uncertain`.

---

### Slide 8: Machine Learning Core — Model Selection
- **Three-Way Multi-Modal Benchmark (29 Features):**
  - Attentiveness exhibits strong non-linear cross-modal dependencies (gaze center, pupil location, hand-phone proximity, and 3D pose).
- **Selected Model Parameters (`RandomForestClassifier`):**
  - 300 balanced decision trees (`class_weight="balanced"`, `max_depth=16`, `min_samples_leaf=2`).
  - Gini impurity criterion capturing cross-modal splits cleanly.
- **Benchmark Results on Internal Holdout:**
  - **Random Forest (Selected):** **91.75% Accuracy**, **0.9174 Macro-F1** (+12.49% vs. 16-feature model).
  - **HistGradientBoosting:** **91.59% Accuracy**, **0.9158 Macro-F1**.
  - **Logistic Regression:** **89.03% Accuracy**, **0.8897 Macro-F1**.

---

### Slide 9: Root Cause Bottleneck — The Domain Shift Disconnect
- **The Empirical Discovery:**
  - In the Mendeley dataset, `head_pitch` and `head_yaw` were small displacement ratios ($[-0.076, +0.074]$), which converted to only $[-4.3^\circ, +4.2^\circ]$.
  - At runtime, `solvePnP` produces true physical angles ($-35^\circ$ to $+35^\circ$).
  - Decision trees had never seen angles $>4.2^\circ$, causing inverted predictions on real heads (e.g., yaw $-30^\circ$ output $74.7\%$ attentive!).
- **The Solution — Adaptive Neutral Calibration:**
  - `FaceTracker` collects up to 20 qualifying samples and computes a baseline after at least five:
    $$\Delta\text{yaw} = \text{yaw}_t - \text{median}(\text{yaw}_{\text{baseline}}), \quad \Delta\text{pitch} = \text{pitch}_t - \text{median}(\text{pitch}_{\text{baseline}})$$
  - Intended to mitigate pose/camera offsets; external validation is still required.

---

### Slide 10: Multi-Modal Behavioral Logic Upgrades
- **1. Temporal Blink State Machine:**
  - Single-frame $\text{EAR} < 0.15$ previously penalized natural $200$ms blinks.
  - **Current Rule:** For a closure under 450ms, an existing `Attentive` or `Inattentive` prediction is retained at 0.80 confidence. At 1,200ms or longer, sustained closure triggers the drowsiness override (0.95 confidence). Between those cases, the current code can use its generic closed-eye inattentive override.
- **2. 2D Iris Gaze Tracking (Horizontal & Vertical):**
  - Added vertical gaze ratio ($G_y$) relative to eyelids.
  - $G_y > 0.75$ flags downward phone/desk reading without requiring head movement.
- **3. Continuous Deadband Transitions:**
  - Linear decay between $12^\circ$ and $18^\circ$ yaw eliminates abrupt classification cliffs.

---

### Slide 11: Quantitative Holdout Results & ROC Analysis
- **Option A Metrics Summary (Internal 20% Holdout, n = 1,249):**
  - **Accuracy:** **91.75%** (up from 79.26%)
  - **Balanced Accuracy:** **91.77%**
  - **Macro-F1:** **0.9174**
  - **Attentive F1:** **0.9201** (Precision: 92.7%, Recall: 91.4%)
  - **Inattentive F1:** **0.9148** (Precision: 90.8%, Recall: 92.2%)
  - **Brier Score Loss:** **0.0784** (down 50.5% from 0.1583) | **Log Loss:** **0.3002**
- **Separation Quality:**
  - **ROC-AUC:** **0.9254** (up from 0.8519).
  - **PR-AUC:** **0.8910** (Baseline chance: 0.480).

---

### Slide 12: Empirical Rejection Threshold Calibration
- **Rejection Gate Sweep (`config/calibration.json`):**
  - `Uncertain` is an application-level rejection state, not counted as inattentive.
  - **At $C_{\text{th}} = 0.60$ (Configured Default):**
    - **Accuracy: 92.20%** | **Macro-F1: 0.9219**
    - **Coverage: 98.56%** (1,231 of 1,249 Mendeley internal holdout samples retained; not local-video validation).
  - **At $C_{\text{th}} = 0.80$:**
    - **Accuracy: 92.69%** | **Macro-F1: 0.9267** | **Coverage: 89.75%**.

---

### Slide 13: Interactive Streamlit Application & Cloud Deployment
- **End-to-End Workflow:**
  - **Recorded Video Processing:** Upload lecture videos $\rightarrow$ Progress tracking $\rightarrow$ Annotated video playback $\rightarrow$ Window summary timeline $\rightarrow$ Per-face breakdown $\rightarrow$ CSV/JSON export.
  - **Live WebRTC Camera:** Configurable target of 30 FPS with bounding box overlays, latency tracker, and optional annotated MP4 session recorder; achieved rate depends on hardware and network and is not a guaranteed 30 FPS.
- **Deployment Readiness (not deployment evidence):**
  - **Asset Bootstrap (`src/bootstrap.py`):** Checks/downloads assets and trains a missing or incompatible model at app startup.
  - **Google STUN Configuration:** Public STUN servers are configured to assist WebRTC connectivity; they do not guarantee connectivity. A public hosted deployment has not been verified.

---

### Slide 14: Testing, Reliability & Verification
- **Automated Testing Suite (46 tests passed in this workspace on 2026-12-03):**
  - `test_behavioral_calibration.py` (16 tests): Blink state machine, drowsiness, cell-phone override, 2D gaze, neutral auto-calibration, Laplacian blur rejection.
  - `test_feature_contract.py` (9 tests): Strict 29-feature schema ordering, missing pose & zero-pupil NaN preservation.
  - `test_feature_extractor.py` (3 tests): Head pose emission and multi-face spatial hand/phone assignment.
  - `test_live_camera.py` (6 tests): Frame batching, decimation, recording state.
  - `test_video_pipeline.py` (2 tests): Blank video handling, pipeline CSV export.
  - Quality, head pose, bootstrap, calibration, and training tests.
- **Static Code Analysis:** `ruff check .` passes with **0 errors**; clean bytecode compilation via `compileall`.

---

### Slide 15: Conclusion & Future Roadmap
- **Project Achievements:**
  - Delivered a complete, working, privacy-safe attentiveness detection system.
  - Upgraded to Option A multi-modal MediaPipe vision (`Face` + `Hand` + `Object`), raising accuracy from **79.26% to 91.75%** (**92.20% at 98.56% coverage**).
  - Implemented pose calibration and temporal blink handling to mitigate known failure modes; their effect on independent online-class footage remains unvalidated.
- **Future Enhancements:**
  - Validate a clearly defined hybrid-classroom setup, then physical classrooms, as separate future domains.
  - Sequence-to-sequence temporal modeling (GRU/LSTM) on sliding window landmarks.
  - Zoom/Teams browser extension for subtle instructor alerts.
- **Thank you! We welcome your questions.**
