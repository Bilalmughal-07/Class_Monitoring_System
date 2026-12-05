# Test protocol

## Automated checks

Run:

```powershell
python -m pytest -q
python -m ruff check .
python -m compileall -q app.py pages src scripts tests
```

The current suite contains 54 tests. It covers configuration/privacy rules, uncertainty and
aggregation, the 29-feature runtime schema, 11-feature classifier schema, shared synthetic
coordinate transformation, missing-value handling, feature extraction, resolution-normalized
sharpness, and low-sharpness diagnostics,
multi-face hand/phone association, head pose, quality/blur rejection, tracking and behavioral
calibration, independent model splits/calibration, bootstrap schema checks, live-camera
processing/recording, and offline video processing. Verified in this workspace with
`.\.venv\Scripts\python.exe -m pytest -q`:
`54 passed`.

## Required manual checks before final MVP claim

1. When consented data becomes available, process online-class webcam/video-call clips with clear
   single-face and multi-face views. Such clips are prospective manual validation inputs, not data
   used to train or evaluate the classifier in this public-data branch.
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
