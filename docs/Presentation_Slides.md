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
  - Stratified 70/15/15 row-wise split: 4,370 train, 936 validation, 937 test rows.
  - Candidates and imputer fit on training rows; validation selects the model and confidence threshold; test is reserved for final evaluation.
  - No participant/session IDs are available, so this is not unseen-person evaluation.

---

### Slide 6: Runtime Extraction and Public-Data Model Features
- **29 runtime outputs; conservative 11-feature classifier:**
  - Classifier uses face presence/count, nose/mouth geometry, nose-to-mouth distance, and four pupil coordinates.
  - Landmark coordinates use a shared eye-centered frame, oriented toward the nose and normalized by inter-eye distance.
  - Pose, screen gaze, hand, interaction, phone, and face-box signals remain runtime-only because source/runtime parity is unverified.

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
  - Measures Laplacian sharpness after resizing each face crop to a 256-pixel longest edge.
  - An experimental, user-adjustable cutoff can reject low-sharpness frames as `Uncertain`.

---

### Slide 8: Machine Learning Core — Model Selection
- **Three-Way Benchmark (11 Classifier Features):**
  - Candidate choice is based on validation macro-F1, then balanced accuracy.
- **Selected Model Parameters (`RandomForestClassifier`):**
  - 300 balanced decision trees (`class_weight="balanced"`, `max_depth=16`, `min_samples_leaf=2`).
  - Gini impurity criterion captures non-linear interactions among the selected facial geometry features.
- **Validation Results:**
  - **Random Forest (Selected):** **81.41% Accuracy**, **0.8116 Macro-F1**.
  - **HistGradientBoosting:** **79.59% Accuracy**, **0.7943 Macro-F1**.
  - **Logistic Regression:** **71.37% Accuracy**, **0.7005 Macro-F1**.

---

### Slide 9: Feature Compatibility and Domain-Shift Limits
- **The audit finding:**
  - Matching names and units did not prove that source pose, gaze, hand, and phone values matched runtime detector outputs.
  - Mendeley provides processed features but no raw video or participant/session identifiers.
- **The response:**
  - Exclude unverified modalities from classifier input; use a shared eye-centered transform for the 11 retained face/iris features.
  - Synthetic tests verify transformation consistency, not real-camera parity or performance.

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

### Slide 11: Validation and Locked Test Results
- **Selected Random Forest:**
  - Validation default-boundary macro-F1: **0.8116**.
  - Locked test all-row macro-F1: **0.7997**; ROC-AUC: **0.8657**.
  - At the validation-calibrated confidence threshold, accepted test macro-F1: **0.8396** at **83.56% coverage**.
- **Interpretation:** Processed-feature results only; the row-wise split cannot establish unseen-person or webcam-video generalization.

---

### Slide 12: Validation-Only Confidence Calibration
- **Calibration (`config/calibration.json`):**
  - `Uncertain` is an application-level rejection state, not counted as inattentive.
  - Threshold selected on validation: **0.60**, with **0.8533 macro-F1** and **81.94% coverage**.
  - Selection requires at least 80% validation coverage; runtime face-quality threshold is not calibrated from this CSV.

---

### Slide 13: Interactive Streamlit Application & Deployment Readiness
- **End-to-End Workflow:**
  - **Recorded Video Processing:** Upload lecture videos $\rightarrow$ Progress tracking $\rightarrow$ Annotated video playback $\rightarrow$ Window summary timeline $\rightarrow$ Per-face breakdown $\rightarrow$ CSV/JSON export.
  - **Live WebRTC Camera:** Configurable target of 30 FPS with bounding box overlays, latency tracker, and optional annotated MP4 session recorder; achieved rate depends on hardware and network and is not a guaranteed 30 FPS.
- **Deployment Readiness (not deployment evidence):**
  - **Asset Bootstrap (`src/bootstrap.py`):** Checks/downloads assets and trains a missing or incompatible model at app startup.
  - **Google STUN Configuration:** Public STUN servers are configured to assist WebRTC connectivity; they do not guarantee connectivity. A public hosted deployment has not been verified.

---

### Slide 14: Testing, Reliability & Verification
- **Automated Testing Suite (67 tests passed in this workspace):**
  - `test_behavioral_calibration.py` (16 tests): Blink state machine, drowsiness, cell-phone override, 2D gaze, neutral auto-calibration, Laplacian blur rejection.
  - `test_feature_contract.py`: Strict runtime schema ordering, 11-feature model parity, shared coordinate transform, and missing pupil handling.
  - `test_feature_extractor.py` (3 tests): Head pose emission and multi-face spatial hand/phone assignment.
  - `test_live_camera.py` (6 tests): Frame batching, decimation, recording state.
  - `test_video_pipeline.py` (2 tests): Blank video handling, pipeline CSV export.
  - Quality, head pose, bootstrap, calibration, and training tests.
- **Static Code Analysis:** `ruff check .` passes with **0 errors**; clean bytecode compilation via `compileall`.

---

### Slide 15: Conclusion & Future Roadmap
- **Project Achievements:**
  - Delivered a complete, working, privacy-safe attentiveness detection system.
  - Established a public-data baseline with independent validation-based selection and a locked row-wise test split.
  - Kept 29 runtime features, but limited classifier inputs to 11 harmonized face/iris features.
  - Locked test macro-F1 is **0.8396 on accepted rows at 83.56% coverage**; this is not webcam-video performance.
  - Implemented pose calibration and temporal blink handling to mitigate known failure modes; their effect on independent online-class footage remains unvalidated.
- **Future Enhancements:**
  - Validate a clearly defined hybrid-classroom setup, then physical classrooms, as separate future domains.
  - Sequence-to-sequence temporal modeling (GRU/LSTM) on sliding window landmarks.
  - Zoom/Teams browser extension for subtle instructor alerts.
- **Thank you! We welcome your questions.**
