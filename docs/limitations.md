# Limitations

- Visual cues are observable proxies and do not prove internal cognitive attention.
- Mendeley data comes from online-learning webcam sessions, while the target use is classroom-style
  video; domain shift is expected.
- The public V3 CSV has no participant or session identifiers, so grouped leakage-resistant
  evaluation cannot be performed from the file alone.
- The final quality and confidence thresholds still require calibration on separately labelled,
  consented local validation footage.
- No local final-test classroom recording is present in the workspace, so the final external-video
  acceptance gate remains open.
- The model excludes useful signals from hands, phone, gaze, pupil, and categorical head pose to
  preserve runtime feature compatibility.
- `Uncertain` is a rejection state, not a third trained behavior class.
- The system does not identify students and should not be used for discipline, attendance, ranking,
  or individual performance decisions.
