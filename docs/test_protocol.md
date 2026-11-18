# Test protocol

## Automated checks

Run:

```powershell
python -m pytest -q
python -m ruff check .
python -m compileall -q app.py src scripts tests
```

The 16-test suite covers configuration/privacy rules, uncertainty and aggregation, feature-schema
equality, malformed source columns, quality rejection, valid landmark extraction, diagnostic
head-pose handling, model artifact generation, and blank/positive MP4 pipeline paths through
MediaPipe/OpenCV and artifact writing.

## Required manual checks before final MVP claim

1. Process a consented clear single-face classroom clip.
2. Process a multi-face clip and confirm only temporary frame indexes appear.
3. Process occluded, poor-lighting, small-face, and no-face clips.
4. Confirm `Uncertain` is separate from `Inattentive` and coverage is visible.
5. Confirm the Streamlit CSV download matches the offline prediction CSV.
6. Confirm invalid video, missing model, unsupported codec, and empty result show readable errors.
7. Freeze final-test footage before reporting external metrics.
