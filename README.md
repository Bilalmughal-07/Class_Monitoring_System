# AI-Based Student Attentiveness Detection

An AI2002 Path A MVP for anonymous analysis of observable visual behavior in online classes, using recorded webcam/video-call footage or a connected browser webcam.

The current target is online classes. If that scope is validated, hybrid classrooms are the next
extension and physical classrooms follow; each requires separate data collection and validation.
The app does not integrate directly with Zoom, Google Meet, or another conferencing platform.

The project reports `Attentive`, `Inattentive`, or `Uncertain`. These are proxy labels for visible behavior, not proof of internal cognitive attention. The application does not perform face recognition, student naming, biometric enrollment, or persistent identity tracking.

## Current status

The repository implements recorded-video inference and a separate live WebRTC camera page. The
offline run can produce an annotated video, face-level predictions, time-window and per-face
summaries, a JSON summary, and a manifest. The model uses a frozen 29-feature contract and the
current local automated suite reports 46 passing tests.

The saved classifier scores 91.75% accuracy and 0.9174 macro-F1 on the internal Mendeley
processed-feature holdout. These are not online-class video results. A short local video/label sample
exists in this workspace, but its labels cover only 0–5.9 seconds; the calibration JSON was
generated from the Mendeley holdout. Independent local validation and final-test acceptance remain
open. Asset bootstrap and WebRTC STUN configuration exist, but public Streamlit deployment and
hosted live-camera operation have not been verified.

See [TASK_LEDGER.md](TASK_LEDGER.md) for implementation status and [MVP_Agentic_Development_Plan.md](MVP_Agentic_Development_Plan.md) for the acceptance gates.

## Clone and reproduce

```powershell
git clone https://github.com/Bilalmughal-07/Class_Monitoring_System.git
cd Class_Monitoring_System
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/download_assets.py
python scripts/train_model.py data/external/attention_detection_dataset_v3.csv `
  --model models/attentiveness_pipeline.joblib `
  --metadata models/model_metadata.json `
  --metrics reports/metrics/internal_metrics.json
```

The repository intentionally excludes raw videos, the downloaded CSV, the MediaPipe task binary,
the trained joblib model, TLS certificates, and generated run artifacts. The commands above
download or regenerate those local artifacts without committing them.

## Model A feature contract

Model A uses exactly these 29 features, in the frozen order defined by
`src/data/feature_contract.py`:

```text
face_present, no_of_face,
left_eye_x_rel, left_eye_y_rel, right_eye_x_rel, right_eye_y_rel,
nose_tip_x_rel, nose_tip_y_rel, mouth_x_rel, mouth_y_rel,
eye_distance_rel, nose_mouth_distance_rel, face_aspect_ratio,
head_pitch, head_yaw, head_roll,
pupil_left_x_rel, pupil_left_y_rel, pupil_right_x_rel, pupil_right_y_rel,
gaze_on_screen, hand_count, left_hand_x, left_hand_y, right_hand_x, right_hand_y,
hand_obj_interaction, phone_present, phone_conf
```

The contract includes normalized face geometry, degree-valued pitch/yaw/roll, iris coordinates,
screen-gaze signal, hand features, and phone/hand interaction signals. MediaPipe Face, Hand, and
Object Detector runners supply runtime signals; OpenCV `solvePnP` estimates pose. Mendeley source
fields are adapted to the same ordered names. Missing estimates remain missing for pipeline
imputation. Raw pixel coordinates, face width/height/area, and unaligned categorical source fields
are excluded.

Retrain Model A with:

```powershell
python scripts/train_model.py data/external/attention_detection_dataset_v3.csv `
  --model models/attentiveness_pipeline.joblib `
  --metadata models/model_metadata.json `
  --metrics reports/metrics/internal_metrics.json
```

The saved model and metadata are under `models/`; internal evaluation metrics are written to
`reports/metrics/internal_metrics.json`. Current selected-model holdout results are accuracy
0.9175, balanced accuracy 0.9177, macro-F1 0.9174, ROC-AUC 0.9254, PR-AUC 0.8910, Brier score
0.0784, and log loss 0.3002. They describe processed-feature holdout performance only.

## Setup

The validated workspace runtime is Python 3.14 on Windows. Python 3.11–3.14 is allowed by the project metadata, but the exact pins below are the versions verified in this workspace.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Download and verify the public dataset and MediaPipe Face Landmarker task asset:

```powershell
python scripts/download_assets.py
```

## Run tests and checks

```powershell
python -m pytest -q
python -m ruff check .
python -m compileall -q app.py pages src scripts tests
```

## Run the app

```powershell
streamlit run app.py
```

The app accepts MP4, AVI, MOV, and MKV uploads, displays video metadata and progress, and exposes
Results, Timeline, Model Evaluation, and Limitations views. Results include the annotated video or
preview fallback, separate all-observation percentages and reliable-only rates, coverage, per-face
tables, and downloads for the generated artifacts.

The **Live Camera** page keeps the camera output responsive by targeting a configurable 30 FPS
inference rate, resizing inference frames to 640 pixels, using a one-frame latest-only worker, and
reusing the latest annotation between inference frames. Slow inference drops stale frames instead
of blocking the camera or building delay. It displays incoming FPS, inference FPS, latency,
skipped/dropped frames, and result age. Enable **Record annotated video** before starting the
camera; stop the webcam to finalize and download the annotated MP4.

For mobile live-camera testing on the same Wi-Fi network, generate a local certificate for the
laptop's LAN IP and start Streamlit over HTTPS:

```powershell
python scripts/create_local_tls_cert.py --ip 192.168.100.233
python -m streamlit run app.py --server.headless true --server.port 8503 `
  --server.sslCertFile .streamlit/certs/localhost-cert.pem `
  --server.sslKeyFile .streamlit/certs/localhost-key.pem
```

Open `https://192.168.100.233:8503` on the phone, accept the local certificate warning, open
**Live Camera**, and grant camera permission. The phone must be on the same Wi-Fi network and the
Windows firewall must allow port 8503. The certificate is local-only and expires after 30 days.

The live webcam analyzer is available as a separate Streamlit page after installing the full
requirements. Open the `Live Camera` page, allow browser camera access, and start the stream. It
reuses the saved classifier and runtime feature contract, draws anonymous temporary face labels,
and reports Attentive, Inattentive, Uncertain, confidence, and coverage values. It does not perform
face recognition or persistent identity tracking.

For a command-line run:

```powershell
python scripts/run_video_analysis.py data/raw/your_video.mp4 --output-dir reports/runs/your_run
```

## Documentation map

| Document | What it contains |
|---|---|
| [implementation.md](implementation.md) | Current system specification, verified status, architecture, and remaining work |
| [TASK_LEDGER.md](TASK_LEDGER.md) | Evidence-based task status and latest verification |
| [MVP_Agentic_Development_Plan.md](MVP_Agentic_Development_Plan.md) | Original MVP requirements, acceptance gates, and implementation plan |
| [decision or assumption.md](<decision or assumption.md>) | Decisions, assumptions, and superseding feature-contract decisions |
| [agentic.md](agentic.md) | Historical implementation log; not the source of current status |
| [docs/architecture.md](docs/architecture.md) | Recorded/live data flow and component responsibilities |
| [docs/methodology.md](docs/methodology.md) | Dataset, feature contract, training, metrics, and runtime decision logic |
| [docs/limitations.md](docs/limitations.md) | Ethical, technical, validation, and deployment limitations |
| [docs/labeling_guidelines.md](docs/labeling_guidelines.md) | Annotation definitions and local labeling protocol |
| [docs/test_protocol.md](docs/test_protocol.md) | Automated checks and manual acceptance tests |
| [docs/Project_Report.md](docs/Project_Report.md) | Detailed project report draft in Markdown |
| [docs/Presentation_Slides.md](docs/Presentation_Slides.md) | Fifteen-slide presentation content in Markdown |
| [docs/Viva_And_Live_Modification_Guide.md](docs/Viva_And_Live_Modification_Guide.md) | Viva preparation and live modification drills |
| [reports/data_audit.md](reports/data_audit.md) | Human-readable Mendeley dataset audit |
| [AI_Project_Statement.md](AI_Project_Statement.md) | Course-provided project requirements; reference document |
| [Rubrics_SoftwareCategory.md](Rubrics_SoftwareCategory.md) | Course-provided grading rubric; reference document |

## Data policy

Place private/raw videos and downloaded datasets only under git-ignored directories. Do not commit classroom video, identifying information, model binaries, or generated evaluation artifacts.
