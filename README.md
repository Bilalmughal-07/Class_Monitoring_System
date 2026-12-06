# AI-Based Student Attentiveness Detection

An AI2002 Path A MVP for anonymous analysis of observable visual behavior in online classes, using recorded webcam/video-call footage or a connected browser webcam.

The current target is online classes. If that scope is validated, hybrid classrooms are the next
extension and physical classrooms follow; each requires separate data collection and validation.
The app does not integrate directly with Zoom, Google Meet, or another conferencing platform.

The project reports `Attentive`, `Inattentive`, or `Uncertain`. These are proxy labels for visible behavior, not proof of internal cognitive attention. The application does not perform face recognition, student naming, biometric enrollment, or persistent identity tracking.

## Current status

The repository implements recorded-video inference and a separate live WebRTC camera page. The
offline run can produce an annotated video, face-level predictions, time-window and per-face
summaries, a JSON summary, and a manifest. The runtime extractor exposes 29 features; the public-data
classifier uses a conservative 11-feature subset with harmonized eye-centered geometry. Training
and evaluation use only the public Mendeley processed-feature CSV, not locally recorded participant
footage.
User-uploaded videos and live webcam frames are runtime inputs only; they are not used to train or
evaluate the saved classifier.

The evaluation uses separate stratified training, validation, and test partitions. Current selected
model results and calibration are reported in `reports/metrics/internal_metrics.json` and
`config/calibration.json`. These are internal row-wise processed-feature results, not online-class
video results; the public dataset has no participant/session IDs. Independent webcam validation
remains open. Asset bootstrap and WebRTC STUN configuration exist, but public Streamlit deployment
and hosted live-camera operation have not been verified.

See [TASK_LEDGER.md](TASK_LEDGER.md) for implementation status and [MVP_Agentic_Development_Plan.md](MVP_Agentic_Development_Plan.md) for the acceptance gates.

## Windows quick start

After cloning the repository, double-click `run_project.bat` or run it from Command Prompt. It
requires Python 3.14 and the Windows Python Launcher (`py`). It creates a virtual environment if
needed, installs/verifies the dependencies, starts the Streamlit app, and opens it in your default
browser. The app downloads its public dataset and MediaPipe assets and prepares the model on first
launch, so an internet connection is required.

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
python scripts/calibrate_model_thresholds.py data/external/attention_detection_dataset_v3.csv `
  models/attentiveness_pipeline.joblib config/calibration.json
```

The repository intentionally excludes raw videos, the downloaded CSV, the MediaPipe task binary,
the trained joblib model, TLS certificates, and generated run artifacts. The commands above
download or regenerate those local artifacts without committing them.

## Public-data classifier feature set

The runtime extractor retains a 29-feature output contract for separate runtime behavior. The
classifier uses 11 features whose geometric definitions can be transformed consistently in both
the public-data and runtime adapters:

```text
face_present, no_of_face,
nose_tip_x_rel, nose_tip_y_rel, mouth_x_rel, mouth_y_rel,
nose_mouth_distance_rel,
pupil_left_x_rel, pupil_left_y_rel, pupil_right_x_rel, pupil_right_y_rel
```

Landmarks use an eye-centered local coordinate frame, scaled by inter-eye distance. Runtime
coordinates are converted to frame pixels before normalization. Pose, face-box geometry,
screen-gaze, hand, interaction, and phone-confidence features remain excluded from classifier
inputs because their source/runtime parity is unverified. Missing pupil estimates remain missing
for pipeline imputation. See [the feature compatibility audit](docs/feature_compatibility.md).

Retrain Model A with:

```powershell
python scripts/train_model.py data/external/attention_detection_dataset_v3.csv `
  --model models/attentiveness_pipeline.joblib `
  --metadata models/model_metadata.json `
  --metrics reports/metrics/internal_metrics.json
```

The saved model and metadata are under `models/`; internal evaluation metrics are written to
`reports/metrics/internal_metrics.json`. Model choice and confidence calibration use validation
rows, and the untouched test partition is evaluated once. Metrics describe processed-feature
performance only; the CSV has no participant/session identifiers and is not a webcam-video test.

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

The app accepts one or more MP4, AVI, MOV, or MKV uploads, displays video metadata and progress,
and exposes Results, Timeline, Teacher Report, Compare Lessons, Model Evaluation, and Limitations
views. Each video is analyzed individually. Videos with overlapping embedded creation timestamps
(or user-supplied UTC start times when metadata is missing or incorrect) can also be viewed as a
cumulative group timeline. Creation-time tags may be rewritten during editing or transfer; verify
group assignments, and note that timezone-naive embedded timestamps are interpreted as UTC.
Teachers can add lesson-event markers to timelines, download an aggregate-only JSON/printable HTML
report, and compare reports imported from previous runs. Existing per-face CSV, per-face summary,
and annotated-video downloads remain available separately. Group totals count camera-level face
observations, not unique people; a person visible in multiple views may contribute more than once.

The app has no database or permanent lesson storage. Analysis files are held in a temporary
server-side directory while the result is active; use **Clear analysis** to remove them. Aggregate
comparison snapshots and teacher markers remain in app-session memory only. Downloaded reports are
under the teacher's control and can be re-uploaded later for comparison.
The analyzed video is encoded as H.264 in MP4 for browser playback and download.
The uploaded-video predictions CSV includes normalized `sharpness` and native-scale
`raw_sharpness`. Both the Analyze Video and Live Camera pages expose an experimental sharpness
cutoff; crops are resized to a 256-pixel longest edge before the normalized score is measured.
Use the cutoff for comparison experiments, not as a validated quality guarantee. Setting it to 0
disables low-sharpness rejection for that run.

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
| [docs/submission_readiness.md](docs/submission_readiness.md) | Final deliverable inventory and remaining manual acceptance checks |
| [reports/data_audit.md](reports/data_audit.md) | Human-readable Mendeley dataset audit |
| [AI_Project_Statement.md](AI_Project_Statement.md) | Course-provided project requirements; reference document |
| [Rubrics_SoftwareCategory.md](Rubrics_SoftwareCategory.md) | Course-provided 135-mark Path A rubric and deduction rules |

## Data policy

Place private/raw videos and downloaded datasets only under git-ignored directories. Do not commit classroom video, identifying information, model binaries, or generated evaluation artifacts.
