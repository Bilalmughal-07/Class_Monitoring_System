# Architecture

```text
Recorded MP4
  -> OpenCV decode and frame sampling
  -> MediaPipe Face Landmarker
  -> anonymous face quality gate
  -> normalized face-geometry feature contract
  -> saved scikit-learn preprocessing + classifier
  -> confidence/quality rejection
  -> Attentive / Inattentive / Uncertain
  -> aggregate rates, timeline, annotated MP4, CSV, manifest
  -> Streamlit results and export
```

Training uses the audited Mendeley V3 processed CSV. `src/data/feature_contract.py` is the single
adapter boundary: the Mendeley adapter and runtime MediaPipe adapter emit the same ordered columns.
The Streamlit app loads the saved joblib artifact and never retrains during inference.

No face image, name, biometric template, or persistent identity is created. `face_0` and similar
labels are temporary indexes within the current sampled frame.

The extractor also calculates pitch, yaw, and roll with a documented six-point
`solvePnP` canonical-face method for diagnostics. Those pose values are not model inputs because
the Mendeley pose fields use undocumented source semantics and were not accepted into the feature
contract.
