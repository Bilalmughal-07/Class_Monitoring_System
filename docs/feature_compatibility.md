# Training/runtime feature compatibility audit

The runtime extractor produces 29 values, but classifier training and prediction use only the
11-feature `MODEL_FEATURE_NAMES` schema. Matching column names alone do not prove that two vision
systems measure the same thing. The table records the current inclusion decision for every runtime
feature.

## Shared classifier features

| Feature(s) | Decision and transformation |
|---|---|
| `face_present`, `no_of_face` | Included as the visible-face indicator and detected face count. Detector differences remain a source of domain shift. |
| `nose_tip_x_rel`, `nose_tip_y_rel` | Included. Both adapters use the eye line as the x-axis, orient y toward the nose, and scale by inter-eye distance. |
| `mouth_x_rel`, `mouth_y_rel` | Included using the same eye-centered coordinate frame. |
| `nose_mouth_distance_rel` | Included as the nose-to-mouth distance divided by inter-eye distance. |
| `pupil_left_x_rel`, `pupil_left_y_rel`, `pupil_right_x_rel`, `pupil_right_y_rel` | Included. Both adapters transform pupil centers in the shared frame and order them by local x position. Invalid/missing pupils remain `NaN`. |

For runtime MediaPipe values, normalized x/y coordinates are first multiplied by the video frame's
width/height so both axes use pixel units before calculating the local frame. Mendeley coordinate
fields are already pixel-valued. This aligns the mathematical transformation, not the upstream
detectors, landmark estimation, image quality, or label-generation process.

## Extracted but excluded from the classifier

| Feature(s) | Reason excluded |
|---|---|
| `left_eye_x_rel`, `left_eye_y_rel`, `right_eye_x_rel`, `right_eye_y_rel` | The shared eye-centered transform makes these anchor coordinates fixed by construction; they add no useful variation. |
| `eye_distance_rel` | It is normalized by inter-eye distance and is therefore 1.0 by construction. |
| `face_aspect_ratio` | Mendeley uses its provided face box; runtime uses a mesh-derived extent. The bounding definitions are not established as equivalent. |
| `head_pitch`, `head_yaw`, `head_roll` | Source values are dataset-provided and runtime values come from OpenCV `solvePnP`; matching units do not establish matching reference frames or distributions. |
| `gaze_on_screen` | The source value is dataset-provided; runtime computes a heuristic from iris, eye-closure, and pose cues. These are not verified equivalents. |
| `hand_count`, `left_hand_x`, `left_hand_y`, `right_hand_x`, `right_hand_y` | The source and runtime use different detectors and potentially different coordinate, missing-value, and association conventions. |
| `hand_obj_interaction` | Runtime interaction is derived from the app's hand/object association logic; source behavior is not verified to use the same rule. |
| `phone_present`, `phone_conf` | Runtime values come from the app's object detector; source detector, confidence scale, and phone-label semantics are not verified as equivalent. |

Excluded cues can still be extracted and used by separate runtime quality/behavior logic. Classifier
metrics do not evaluate those cues.

## Missing values and evidence limits

Non-numeric source values are coerced to missing values. Missing face anchors yield missing geometry;
source zero/missing pupil coordinates and runtime-unavailable/closed-eye iris estimates yield
missing pupil features. The classifier's median imputer and missingness indicators are fitted
inside each training pipeline using training rows only.

`tests/test_feature_contract.py` verifies matching outputs for synthetic source/runtime landmarks
under the shared transformation. This is a contract test, not evidence that MediaPipe outputs match
Mendeley measurements on real videos. The public dataset contains processed features, not raw
webcam footage, and has no participant/session identifiers. No local participant recordings are
used to train or evaluate this public-data classifier; user videos are runtime inputs only. Real
camera-domain validation remains necessary before making accuracy or generalization claims.
