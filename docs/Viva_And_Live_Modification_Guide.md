# Viva Preparation & Live Modification Playbook
## AI2002: Semester Project Fall 2026 — FAST-NUCES Islamabad

**Group Members:**
1. **Eshal Fatima (24I-3152)**
2. **Muhammad Bilal (24I-3168)**
3. **Hanan Shafique (24I-3169)**

---

## 1. Multi-Laptop Parallel Setup Checklist (Avoids -20% Deduction)

> [!CAUTION] Course Policy Penalty Rule:
> *"For the project demo; each member of the group must bring a laptop with the project running in parallel, if not then there will be a 20% deduction."*

Each member must have a tested local clone running before entering the evaluation room. Follow this exact single-terminal setup on every laptop:

```powershell
# 1. Clone repository
git clone <repository-url> Class_Monitoring_System
cd Class_Monitoring_System

# 2. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install validated dependencies
pip install -r requirements.txt

# 4. Bootstrap assets and train model pipeline
python scripts/download_assets.py
python scripts/train_model.py data/external/attention_detection_dataset_v3.csv

# 5. Run test verification (all 46 tests must pass)
python -m pytest -q

# 6. Launch Streamlit Web Application
streamlit run app.py
```

---

## 2. Individual Viva Questions & Tailored Answers (10 Marks)

The viva evaluates individual algorithmic and implementation understanding across three core dimensions:

---

### Member 1: Eshal Fatima (24I-3152) — Data Engineering & Feature Contract
**Focus Areas:** Dataset Audit, Feature Contract, Missing Data Imputation, Leakage Prevention.

#### Q1: "Where does your training data come from, and how did you prevent data leakage?"
- **Answer:** 
  "Our model is trained on the peer-reviewed **Mendeley Students Attention Detection Dataset V3** (DOI: `10.17632/smzggbnkd2.3`, CC BY 4.0), comprising 6,244 real webcam instances from online learning sessions. 
  To prevent data leakage, we performed a stratified 80/20 train/test split **before** applying any data transformations. Our missing-value imputer (`SimpleImputer(strategy='median', add_indicator=True)`) is fitted strictly on the training partition (`X_train`) and only transforms the holdout test set (`X_test`). Imputation parameters are never learned on the full dataset."

#### Q2: "What is your Frozen 29-Feature Contract and why are raw pixel dimensions excluded?"
- **Answer:**
  "Our upgraded Option A contract enforces 29 scale-invariant features in strict order: 16 facial geometry & 3D pose features (`face_present`, `no_of_face`, normalized eye/nose/mouth coordinates, inter-ocular & nose-mouth distances, `face_aspect_ratio`, `head_pitch/yaw/roll`), plus 4 normalized iris/pupil coordinates (`468`, `473`), `gaze_on_screen`, 5 hand tracking features (`hand_count`, `left/right_hand_{x,y}`), `hand_obj_interaction`, and 2 phone cues (`phone_present`, `phone_conf`).
  We still exclude raw frame pixel locations (`gazePoint_x/y`, `phone_loc_x/y`) and face area dimensions because raw pixel coordinates break when moving from 1280x720 to 640x480 webcams. All retained coordinates are normalized either to the face bounding box or to `[0, 1]` image space."

#### Q3: "How does your system handle missing landmarks or pose failures?"
- **Answer:**
  "If a student's face is partially occluded or turned away, `solvePnP` cannot solve the pose vector. Rather than silently coercing missing angles to zero (which would falsely represent a student looking dead straight ahead), our adapter records `np.nan`. During inference, our Scikit-Learn pipeline's `SimpleImputer` replaces `NaN` with the training median and activates an explicit binary missingness indicator column (`missingindicator_head_pitch`)."

---

### Member 2: Muhammad Bilal (24I-3168) — Machine Learning & Model Evaluation
**Focus Areas:** Algorithm Selection, Random Forest Architecture, Loss Functions, Threshold Calibration.

#### Q1: "Why did you select Random Forest over Logistic Regression or Gradient Boosting?"
- **Answer:**
  "We benchmarked Logistic Regression, Random Forest, and HistGradientBoosting on the exact same 29-feature holdout partition. Logistic Regression achieved 89.03% Accuracy (0.8897 Macro-F1), HistGradientBoosting achieved 91.59% (0.9158 Macro-F1), and our balanced Random Forest reached **91.75% Accuracy, 0.9174 Macro-F1, and 0.9254 ROC-AUC** (upgraded from 79.26% on the earlier 16-feature contract). Random Forest cleanly captures non-linear interactions across pose, gaze, hands, and phone cues with lower Log Loss (0.3002 vs 0.3284) and sub-millisecond CPU inference without GPU dependencies."

#### Q2: "What hyperparameters govern your Random Forest model?"
- **Answer:**
  "Our Random Forest pipeline uses:
  - `n_estimators = 300`, `max_depth = 16`, `min_samples_leaf = 2`, `min_samples_split = 4`: 300 regularized trees to lower variance while avoiding leaf overfitting.
  - `criterion = 'gini'`: Gini Impurity $I_G(p) = 1 - \sum p_k^2$ to measure split purity.
  - `class_weight = 'balanced'`: Automatically weights inverse class frequencies to prevent bias."

#### Q3: "Explain your Brier Score and how you calibrated the rejection threshold."
- **Answer:**
  "The Brier score measures probabilistic calibration error: $\text{Brier} = \frac{1}{N} \sum (p_i - y_i)^2$. Our Option A Random Forest achieved a Brier score of **0.0784** (cut by over 50% from 0.1583 on the 16-feature model, and down from 0.0940 for Logistic Regression), showing sharp, well-calibrated probabilities. 
  In `config/calibration.json`, we ran a grid search sweeping confidence rejection thresholds. At the configured default of $C_{\text{th}} = 0.60$ and $Q_{\text{min}} = 0.50$, our model reaches **92.20% Accuracy and 0.9219 Macro-F1 while retaining 98.56% of classroom observations** (and 92.69% Accuracy / 89.75% Coverage at $C_{\text{th}} = 0.80$). Ambiguous low-confidence frames are routed to `Uncertain` rather than falsely penalizing students."

---

### Member 3: Hanan Shafique (24I-3169) — Computer Vision & Live Engineering
**Focus Areas:** MediaPipe, OpenCV solvePnP, 2D Iris Gaze, Temporal Blink Tracking, WebRTC.

#### Q1: "How do you calculate 3D head pose from a 2D webcam image using solvePnP?"
- **Answer:**
  "We define a 3D canonical facial model containing 6 landmark points: nose tip $(0,0,0)$, chin $(0, -63.6, -12.5)$, outer eye corners $(\pm 43.3, 32.7, -26.0)$, and mouth corners $(\pm 28.9, -28.9, -24.1)$. MediaPipe extracts their corresponding 2D coordinates. 
  Using camera matrix $\mathbf{K}$ with focal length equal to frame width, `cv2.solvePnP` solves the rotation vector $\mathbf{r}$ and translation vector $\mathbf{t}$ via iterative Levenberg-Marquardt optimization. We convert $\mathbf{r}$ to rotation matrix $\mathbf{R}$ using Rodrigues' formula and decompose Euler angles: $\text{pitch} = \text{atan2}(R_{2,1}, R_{2,2})$, $\text{yaw} = \text{atan2}(-R_{2,0}, \sqrt{R_{0,0}^2 + R_{1,0}^2})$, and $\text{roll} = \text{atan2}(R_{1,0}, R_{0,0})$. We normalize pitch to $[-90^\circ, +90^\circ]$ to eliminate front-facing 180° mathematical ambiguities."

#### Q2: "How does your system distinguish between a natural blink and a sleeping student?"
- **Answer:**
  "Single-frame Eye Aspect Ratio ($\text{EAR} < 0.15$) falsely flags natural blinks as inattention. In `src/analytics/tracking.py`, our `FaceTracker` implements a temporal blink state machine:
  - A natural human blink lasts **100 to 400 milliseconds**. When $t_{\text{closed}} < 450\,\text{ms}$, the system preserves the previous attentive state with 0 penalty.
  - If eye closure persists for **$t_{\text{closed}} \ge 1200\,\text{ms}$ (1.2 seconds)**, the state machine triggers a deterministic override to `Inattentive` ($0.95$ confidence) with reason `'Eyes closed / drowsiness (sustained)'`."

#### Q3: "What domain shift did you discover between Mendeley training and real-world 3D pose, and how did you resolve it?"
- **Answer:**
  "We discovered that Mendeley's raw `head_pitch` and `head_yaw` columns were small displacement ratios ($[-0.076, +0.074]$), which converted to only $[-4.3^\circ, +4.2^\circ]$. However, runtime `solvePnP` produces true physical Euler angles spanning $[-35^\circ, +35^\circ]$. Real head turns landed in unseen tails of the decision trees, causing inverted predictions.
  We resolved this by building **Adaptive Neutral Pose Calibration** in `FaceTracker`: during the first 20 front-facing observations of a track, we compute running medians ($\Delta\text{yaw} = \text{yaw}_t - \text{median}(\text{yaw}_{\text{baseline}})$) and scale `eye_distance_rel` ($0.425 / \text{baseline\_eye\_dist}$). This eliminates individual anatomical variation and laptop camera tilt biases."

---

## 3. End-to-End Input-to-Prediction Code Tracing

When asked to trace an input in code:
```
Camera Frame (BGR Image)
   │
   ├─► [src/vision/landmarker.py: Face + Hand + ObjectDetector Runners]
   │   └─ Extracts 478 face landmarks (incl. iris 468/473), hands, and cell phones
   │
   ├─► [src/vision/quality.py: assess_face_quality()]
   │   └─ Evaluates BBox area and Laplacian variance: Var(∇² I_crop) < 20.0 (blur check)
   │
   ├─► [src/vision/head_pose.py: estimate_head_pose()]
   │   └─ solvePnP computes normalized Pitch, Yaw, Roll in degrees
   │
   ├─► [src/vision/feature_extractor.py: compute_iris_gaze_2d() & associate_hands_and_phones()]
   │   └─ Computes 2D iris ratios (Gx, Gy) and assigns hands/phones to nearest face
   │
   ├─► [src/data/feature_contract.py: adapt_runtime_landmarks()]
   │   └─ Maps multimodal signals into exact 29-feature dictionary
   │
   ├─► [src/analytics/tracking.py: FaceTracker]
   │   ├─ assign_tracks(): Matches bounding boxes via IoU ≥ 0.20
   │   ├─ update_track_behavior(): Tracks blink duration t_closed and running medians
   │   ├─ get_calibrated_features(): Subtracts baseline pose and scales eye distance
   │   └─ smooth_probability(): 5-frame running moving average
   │
   ├─► [models/attentiveness_pipeline.joblib: predict_proba()]
   │   └─ SimpleImputer -> RandomForestClassifier -> Outputs [P(Attentive), P(Inattentive)]
   │
   ├─► [src/ml/predict.py: classify_probability_with_reason()]
   │   ├─ Evaluates blink state: t_closed < 450ms (preserve attentive) vs ≥ 1200ms (drowsy)
   │   ├─ Evaluates extreme pose: |Δyaw| > 18° or Δpitch < -14° (Inattentive)
   │   ├─ Evaluates 2D gaze: Gy > 0.75 (downward phone gaze)
   │   ├─ Applies linear transitional decay between 12° and 18° yaw
   │   └─ Uncertainty rejection: Confidence < 0.60 or Quality < 0.50 -> "Uncertain"
   │
   └─► [Streamlit UI: app.py & pages/2_Live_Camera.py]
       └─ Renders bounding box, class label, confidence %, and window timeline
```

---

## 4. Live Modification Drills (Rubric Item 9 — 10 Marks)

The examiner will ask you to make a live change to the running code. Practice these four exact modifications:

### Drill 1: Change the Confidence Threshold in Settings
- **Task:** "Increase the system confidence threshold from 0.60 to 0.75."
- **File:** `config/settings.yaml` (Line 6)
- **Edit:**
  ```yaml
  runtime:
    confidence_threshold: 0.75  # Changed from 0.60
  ```
- **Verification:** Refresh Streamlit; observe the threshold metric updates to `0.75` on the UI.

---

### Drill 2: Modify Overlay Box Color for Inattentive Students
- **Task:** "Change the live annotation color for Inattentive from Red to Orange or Yellow."
- **File:** `src/live_camera/processor.py` (Line 295) and `src/pipeline/video_processor.py` (Line 120)
- **Edit:**
  ```python
  # In _color() / color mapping dictionary:
  "Inattentive": (0, 165, 255),  # BGR format for Orange (was Red: 40, 40, 220)
  ```
- **Verification:** Run webcam; tilted head shows an Orange bounding box instead of Red.

---

### Drill 3: Add a Custom Metric to the Streamlit Live Dashboard
- **Task:** "Display the total number of frames received on the live dashboard."
- **File:** `pages/2_Live_Camera.py` (Line 122 in `render_live_summary`)
- **Edit:**
  ```python
  performance_columns = st.columns(6) # Increase columns from 5 to 6
  performance_columns[5].metric("Total Received", snapshot.frames_received)
  ```
- **Verification:** Refresh page; a 6th metric card appears displaying total frames received.

---

### Drill 4: Adjust the Blink Duration Drowsiness Threshold
- **Task:** "Make the system more lenient on closed eyes: increase drowsiness threshold from 1.2s to 2.0s."
- **File:** `src/analytics/tracking.py` (Line 137) and `src/ml/predict.py` (Line 50)
- **Edit:**
  ```python
  # Change 1200ms to 2000ms:
  track.is_drowsy = track.closed_duration_ms >= 2000
  ```
  ```python
  # In src/ml/predict.py:
  if is_drowsy or eye_closed_duration_ms >= 2000:
      return "Inattentive", 0.95, "Eyes closed / drowsiness (sustained)"
  ```
- **Verification:** Run `python -m pytest tests/test_behavioral_calibration.py`; all tests adapt cleanly.
