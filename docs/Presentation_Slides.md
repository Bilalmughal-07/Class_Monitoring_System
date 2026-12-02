# AI-Based Student Attentiveness Detection System
## Technical Presentation Slide Deck (15 Slides)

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
- **Subtitle:** Anonymous Real-Time Visual Behavior Analysis for Online and Hybrid Classrooms
- **Course:** AI2002 — Artificial Intelligence (Fall 2026)
- **Institution:** National University of Computer & Emerging Sciences (FAST-NUCES), Islamabad
- **Team Members:**
  - Eshal Fatima (24I-3152)
  - Muhammad Bilal (24I-3168)
  - Hanan Shafique (24I-3169)
- **Presenter Note:** "Good morning respected evaluators. Today, we present our semester project on anonymous AI-based student attentiveness detection."

---

### Slide 2: The Real-World Problem & Motivation
- **The Black-Box Dilemma in Online/Hybrid Teaching:**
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

### Slide 4: Operational Scope & In-Domain Context
- **Why Online & Hybrid Classrooms?**
  - **In-Domain Focus:** Webcams, Zoom/Meet grid video tiles, and smart computer labs provide high-resolution, front-facing facial observations that match the training geometry 1:1.
  - **Why Not Wide Physical Lecture Halls?**
    - Physical lecture halls introduce extreme perspective distortion, tiny face bounding boxes ($<1\%$ image area), and student-on-student occlusions.
    - Our experiments prove that our uncertainty gate defensively and safely rejects such low-confidence observations rather than falsely declaring inattention.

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

### Slide 6: The Frozen 16-Feature Contract
- **Ensuring Zero Training-Serving Skew:**
  - The model accepts exactly 16 derived features in strict order:
    1. `face_present` (1.0)
    2. `no_of_face` (Count)
    3–6. Relative Eye Coordinates (`left_eye_x_rel`, `left_eye_y_rel`, `right_eye_x_rel`, `right_eye_y_rel`)
    7–8. Relative Nose Coordinates (`nose_tip_x_rel`, `nose_tip_y_rel`)
    9–10. Relative Mouth Coordinates (`mouth_x_rel`, `mouth_y_rel`)
    11. `eye_distance_rel` (Normalized inter-ocular distance)
    12. `nose_mouth_distance_rel` (Normalized vertical face ratio)
    13. `face_aspect_ratio` (Width / Height)
    14–16. 3D Pose Angles: `head_pitch`, `head_yaw`, `head_roll` (in degrees)
  - Features based on pixel dimensions or camera resolution are excluded for scale invariance.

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
- **Random Forest Classifier vs. Logistic Regression:**
  - Attentiveness features exhibit non-linear geometric dependencies (e.g., small eye distance + downward pitch = sleeping/note-taking; small eye distance + upright pitch = distant student).
  - Decision trees capture these interaction thresholds naturally.
- **Model Parameters:**
  - 100 balanced decision trees (`class_weight="balanced"`).
  - Gini impurity criterion with square-root feature subsampling ($\sqrt{16} = 4$).
- **Benchmark Results on Internal Holdout:**
  - Random Forest achieved **79.26% Accuracy** and **0.7922 Macro-F1**, outperforming Logistic Regression (62.61% Accuracy, 0.6213 F1) by **+16.65%**.

---

### Slide 9: Root Cause Bottleneck — The Domain Shift Disconnect
- **The Empirical Discovery:**
  - In the Mendeley dataset, `head_pitch` and `head_yaw` were small displacement ratios ($[-0.076, +0.074]$), which converted to only $[-4.3^\circ, +4.2^\circ]$.
  - At runtime, `solvePnP` produces true physical angles ($-35^\circ$ to $+35^\circ$).
  - Decision trees had never seen angles $>4.2^\circ$, causing inverted predictions on real heads (e.g., yaw $-30^\circ$ output $74.7\%$ attentive!).
- **The Solution — Adaptive Neutral Calibration:**
  - `FaceTracker` computes a running 20-sample median baseline per active track:
    $$\Delta\text{yaw} = \text{yaw}_t - \text{median}(\text{yaw}_{\text{baseline}}), \quad \Delta\text{pitch} = \text{pitch}_t - \text{median}(\text{pitch}_{\text{baseline}})$$
  - Normalizes camera angle, laptop tilt, and natural individual resting posture.

---

### Slide 10: Multi-Modal Behavioral Logic Upgrades
- **1. Temporal Blink State Machine:**
  - Single-frame $\text{EAR} < 0.15$ previously penalized natural $200$ms blinks.
  - **New Rule:** $t_{\text{closed}} < 450$ms maintains attentive state (0 penalty). Only sustained eye closure ($t \ge 1200$ms) triggers drowsiness override ($0.95$ confidence).
- **2. 2D Iris Gaze Tracking (Horizontal & Vertical):**
  - Added vertical gaze ratio ($G_y$) relative to eyelids.
  - $G_y > 0.75$ flags downward phone/desk reading without requiring head movement.
- **3. Continuous Deadband Transitions:**
  - Linear decay between $12^\circ$ and $18^\circ$ yaw eliminates abrupt classification cliffs.

---

### Slide 11: Quantitative Holdout Results & ROC Analysis
- **Key Metrics Summary (Internal 20% Holdout):**
  - **Accuracy:** 79.26%
  - **Balanced Accuracy:** 79.21%
  - **Macro-F1:** 0.7922
  - **Attentive F1:** 0.8015 (Precision: 79.7%, Recall: 80.6%)
  - **Inattentive F1:** 0.7829 (Precision: 78.8%, Recall: 77.8%)
  - **Brier Score Loss:** 0.1583 | **Log Loss:** 0.4884
- **Separation Quality:**
  - **ROC-AUC:** **0.865** (Strong true positive vs. false positive separation).
  - **PR-AUC:** **0.849** (Baseline chance: 0.480).

---

### Slide 12: Empirical Rejection Threshold Calibration
- **Rejection Gate Sweep (`config/calibration.json`):**
  - `Uncertain` is an application-level rejection state, not counted as inattentive.
  - At $C_{\text{th}} = 0.52$: Accuracy 79.8%, Coverage 96.3%.
  - **At $C_{\text{th}} = 0.60$ (Optimal Operational Point):**
    - **Accuracy: 83.05%**
    - **Macro-F1: 0.8302**
    - **Coverage: 80.78%** (1,009 of 1,249 validation samples retained).
  - Successfully filters ambiguous, low-confidence frames while retaining over 80% of classroom observations.

---

### Slide 13: Interactive Streamlit Application & Cloud Deployment
- **End-to-End Workflow:**
  - **Recorded Video Processing:** Upload lecture videos $\rightarrow$ Progress tracking $\rightarrow$ Annotated video playback $\rightarrow$ Window summary timeline $\rightarrow$ Per-face breakdown $\rightarrow$ CSV/JSON export.
  - **Live WebRTC Camera:** Real-time webcam processing at 30 FPS with bounding box overlays, latency tracker, and optional annotated MP4 session recorder.
- **Cloud Deployment Engineering:**
  - **Self-Healing Bootstrap (`src/bootstrap.py`):** Automatically downloads MediaPipe assets and trains model on cloud startup.
  - **Google STUN Server Integration:** Public STUN servers in `RTCConfiguration` ensure peer connection across NAT and mobile networks.

---

### Slide 14: Testing, Reliability & Verification
- **Automated Testing Suite (43 Passed Unit Tests):**
  - `test_behavioral_calibration.py` (15 tests): Blink state machine, drowsiness, 2D gaze, neutral auto-calibration, Laplacian blur rejection.
  - `test_feature_contract.py` (8 tests): Strict schema ordering, missing value preservation.
  - `test_live_camera.py` (6 tests): Frame batching, decimation, recording state.
  - `test_video_pipeline.py` (2 tests): Blank video handling, pipeline CSV export.
  - Quality, head pose, bootstrap, and training tests.
- **Static Code Analysis:** `ruff check .` passes with **0 errors**; clean bytecode compilation via `compileall`.

---

### Slide 15: Conclusion & Future Roadmap
- **Project Achievements:**
  - Delivered a complete, working, privacy-safe attentiveness detection system.
  - Fixed major training-to-serving 3D pose domain shift and single-frame blink false penalties.
  - Achieved **83.0% calibrated Macro-F1** and deployed on Streamlit with WebRTC live camera support.
- **Future Enhancements:**
  - Sequence-to-sequence temporal modeling (GRU/LSTM) on sliding window landmarks.
  - Zoom/Teams browser extension for subtle instructor alerts.
- **Thank you! We welcome your questions.**
