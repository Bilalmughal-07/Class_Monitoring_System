# Test protocol

## Automated checks

Run:

```powershell
python -m pytest -q
python -m ruff check .
python -m compileall -q app.py pages src scripts tests
```

The current suite contains 46 tests. It covers configuration/privacy rules, uncertainty and
aggregation, the ordered 29-feature schema, missing-value handling, feature extraction and
multi-face hand/phone association, head pose, quality/blur rejection, tracking and behavioral
calibration, model training/bootstrap, live-camera processing/recording, and offline video
processing. Verified in this workspace with `.\.venv\Scripts\python.exe -m pytest -q`:
`46 passed`.

## Required manual checks before final MVP claim

1. Process consented online-class webcam/video-call clips with clear single-face and multi-face
   views.
2. Process occluded, poor-lighting, small-face, and no-face cases.
3. Confirm only temporary face labels are emitted and no face recognition or cross-session identity
   is created.
4. Confirm `Uncertain` is separate from `Inattentive` and coverage is visible.
5. Confirm Streamlit exports match offline run artifacts.
6. Confirm invalid video, missing model/assets, unsupported codec, and empty results show readable
   errors.
7. Test live camera behavior in a camera-enabled browser; unit tests do not prove WebRTC works on
   every network or hosted deployment.
8. Freeze a consented, independently labeled final-test recording before reporting external metrics.
