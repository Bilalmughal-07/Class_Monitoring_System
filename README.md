# AI-Based Student Attentiveness Detection

An AI2002 Path A MVP for anonymous, recorded-video analysis of observable visual behavior in a classroom-style setting.

The project reports `Attentive`, `Inattentive`, or `Uncertain`. These are proxy labels for visible behavior, not proof of internal cognitive attention. The application does not perform face recognition, student naming, biometric enrollment, or persistent identity tracking.

## Current status

The offline pipeline and Streamlit UI are implemented through real-video inference. A run produces
an annotated full-duration video, face-level predictions, time-window summaries and charts,
per-face summaries, an overall JSON summary, and a manifest. Calibration and final performance
acceptance remain gated on separately labelled validation/test footage.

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

Model A uses exactly these 16 features, in this frozen order:

```text
face_present, no_of_face,
left_eye_x_rel, left_eye_y_rel, right_eye_x_rel, right_eye_y_rel,
nose_tip_x_rel, nose_tip_y_rel, mouth_x_rel, mouth_y_rel,
eye_distance_rel, nose_mouth_distance_rel, face_aspect_ratio,
head_pitch, head_yaw, head_roll
```

The first 13 values are normalized facial geometry derived from the Mendeley face box and
runtime MediaPipe landmarks. `head_pitch`, `head_yaw`, and `head_roll` are dataset-provided
Mendeley pose columns during baseline training and are calculated from runtime landmarks with
the project's OpenCV `solvePnP` estimator. Pose values are in degrees and use the documented
pitch/yaw/roll order. Missing pose estimates remain NaN and are handled by the model imputer.
`face_width_rel`, `face_height_rel`, and `face_area_rel` are excluded because the Mendeley frame
resolution is not confirmed.

Retrain Model A with:

```powershell
python scripts/train_model.py data/external/attention_detection_dataset_v3.csv `
  --model models/attentiveness_pipeline.joblib `
  --metadata models/model_metadata.json `
  --metrics reports/metrics/internal_metrics.json
```

The saved model and metadata are under `models/`; internal evaluation metrics are written to
`reports/metrics/internal_metrics.json`. These Mendeley metrics are baseline processed-feature
metrics and must not be treated as classroom-video performance because of domain shift.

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
python -m pytest
ruff check .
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

## Data policy

Place private/raw videos and downloaded datasets only under git-ignored directories. Do not commit classroom video, identifying information, model binaries, or generated evaluation artifacts.
