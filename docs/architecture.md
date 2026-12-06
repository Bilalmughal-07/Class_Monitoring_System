# Architecture

The project has two inference entry points: recorded-video analysis and a separate live WebRTC
page. Both use the same saved classifier, 29-feature runtime extractor, 11-feature public-data
model schema, face/hand/object extraction, quality checks, temporary face tracking, and behavioral
prediction logic.

The current target is online classes, using recorded webcam/video-call footage or a connected
browser webcam. The app does not connect directly to conferencing platforms. After online-class
validation, hybrid classrooms are the next extension and physical classrooms follow; each requires
separate representative data and validation.

```text
Recorded video                         Live WebRTC camera
     |                                        |
OpenCV decode + sampling              bounded latest-frame processing
     |                                        |
     +------------------+---------------------+
                        |
     MediaPipe Face / Hand / Object Detection
                        |
     face quality (landmarks, area, optional blur)
                        |
     pose (OpenCV solvePnP) + 2D iris gaze + associations
                        |
     29-feature runtime adapter
                        |
     select 11 compatible classifier features
                        |
     saved imputer + Random Forest probabilities
                        |
     anonymous tracking/calibration + behavioral gates
                        |
     Attentive / Inattentive / Uncertain
            |                         |
     temporal aggregation       live summary/recording
            |
     annotated video, CSV/JSON summaries, manifest, Streamlit charts
```

`src/data/feature_contract.py` defines the ordered 29-feature runtime schema and the 11-feature
classifier schema. Both data adapters apply the same eye-centered transform to the selected face
and pupil landmarks. Other runtime cues are excluded from classifier inputs because source/runtime
parity is unverified. The model pipeline is trained offline; `src/bootstrap.py` may download missing
verified assets and train/retrain a missing or incompatible model when the application starts.
Public deployment has not been verified.

`src/vision/feature_extractor.py` associates hand and phone detections with faces and computes
horizontal/vertical iris gaze. `src/analytics/tracking.py` provides short-lived IoU-based face
tracks, baseline calibration, blink state, and probability smoothing. Track identifiers are
temporary processing labels; they are not names or cross-session identities.

The application returns `Uncertain` when the quality or confidence gate rejects a prediction.
Uncertain observations are reported separately and are not included in reliable-only attentive or
inattentive rates. See `docs/limitations.md` for validation and deployment boundaries.
