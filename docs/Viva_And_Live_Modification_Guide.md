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

# 5. Run test verification (all 43 tests must pass)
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

#### Q2: "What is your Frozen 16-Feature Contract and why are raw pixel dimensions excluded?"
- **Answer:**
  "Our model accepts exactly 16 derived features in strict order: `face_present`, `no_of_face`, normalized relative $(x, y)$ coordinates for left eye, right eye, nose tip, and mouth, normalized `eye_distance_rel`, `nose_mouth_distance_rel`, `face_aspect_ratio`, and 3D Euler angles (`head_pitch`, `head_yaw`, `head_roll`). 
  We deliberately exclude raw pixel coordinates ($x, y, w, h$) and face bounding box area because raw dimensions depend on the camera's sensor resolution and distance. Normalizing coordinates relative to the face bounding box makes our feature schema scale-invariant and resolution-independent."

#### Q3: "How does your system handle missing landmarks or pose failures?"
- **Answer:**
  "If a student's face is partially occluded or turned away, `solvePnP` cannot solve the pose vector. Rather than silently coercing missing angles to zero (which would falsely represent a student looking dead straight ahead), our adapter records `np.nan`. During inference, our Scikit-Learn pipeline's `SimpleImputer` replaces `NaN` with the training median and activates an explicit binary missingness indicator column (`missingindicator_head_pitch`)."

---

### Member 2: Muhammad Bilal (24I-3168) — Machine Learning & Model Evaluation
**Focus Areas:** Algorithm Selection, Random Forest Architecture, Loss Functions, Threshold Calibration.

#### Q1: "Why did you select Random Forest over Logistic Regression or Deep Neural Networks?"
- **Answer:**
  "We benchmarked balanced Logistic Regression against a balanced Random Forest on the identical holdout partition. Logistic Regression achieved only 62.6% accuracy and 0.6213 Macro-F1 because facial attentiveness is governed by non-linear geometric interactions—for example, small eye distance combined with downward pitch indicates note-taking or sleeping, whereas small eye distance with upright pitch indicates a distant student. 
  Random Forest naturally captures these high-order multi-feature decision splits without requiring manual polynomial feature engineering. It achieved **79.26% Accuracy, 0.7922 Macro-F1, and an ROC-AUC of 0.865**, outperforming Logistic Regression by +16.65%. A heavy deep neural network was rejected because tabular geometric features train in seconds and run at sub-millisecond inference speeds on standard CPU hardware without GPU requirements."

#### Q2: "What hyperparameters govern your Random Forest model?"
- **Answer:**
  "Our Random Forest pipeline uses:
  - `n_estimators = 100`: 100 bagged decision trees to minimize prediction variance.
  - `criterion = 'gini'`: Gini Impurity $I_G(p) = 1 - \sum p_k^2$ to measure split purity.
  - `max_features = 'sqrt'`: $\sqrt{16} = 4$ randomly sampled features per split to decorrelate individual trees.
  - `class_weight = 'balanced'`: Automatically weights inverse class frequencies to prevent bias toward the majority class."

#### Q3: "Explain your Brier Score and how you calibrated the rejection threshold."
- **Answer:**
  "The Brier score measures probabilistic calibration error: $\text{Brier} = \frac{1}{N} \sum (p_i - y_i)^2$. Our Random Forest achieved an outstanding Brier score of **0.1583** (compared to 0.2251 for Logistic Regression), proving reliable probability calibration. 
  In `config/calibration.json`, we ran a grid search sweeping confidence rejection thresholds. At the optimal operating threshold of $C_{\text{th}} = 0.60$ and $Q_{\text{min}} = 0.50$, our model reaches **83.05% Accuracy and 0.8302 Macro-F1 while retaining 80.8% of all classroom observations**. Ambiguous frames with probabilities between 0.40 and 0.60 are rejected as `Uncertain` rather than penalizing students."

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
   ├─► [src/vision/landmarker.py: FaceLandmarkerRunner.detect()]
   │   └─ Returns 478 3D normalized landmarks
   │
   ├─► [src/vision/quality.py: assess_face_quality()]
   │   └─ Evaluates BBox area and Laplacian variance: Var(∇² I_crop) < 20.0 (blur check)
   │
   ├─► [src/vision/head_pose.py: estimate_head_pose()]
   │   └─ solvePnP computes normalized Pitch, Yaw, Roll in degrees
   │
   ├─► [src/vision/feature_extractor.py: compute_iris_gaze_2d()]
   │   └─ Computes horizontal ratio Gx and vertical eyelid ratio Gy
   │
   ├─► [src/data/feature_contract.py: adapt_runtime_landmarks()]
   │   └─ Maps landmarks into exact 16-feature dictionary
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
- **Task:** "Increase the system confidence threshold from 0.52 to 0.70."
- **File:** `config/settings.yaml` (Line 6)
- **Edit:**
  ```yaml
  runtime:
    confidence_threshold: 0.70  # Changed from 0.52
  ```
- **Verification:** Refresh Streamlit; observe the threshold metric updates to `0.70` on the UI.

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
