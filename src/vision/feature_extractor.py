"""Frame-level feature extraction from anonymous MediaPipe face landmarks."""

from __future__ import annotations

from math import hypot
from typing import Any, Sequence

from src.data.feature_contract import FEATURE_NAMES, adapt_runtime_landmarks
from src.vision.head_pose import estimate_head_pose
from src.vision.quality import DEFAULT_MIN_SHARPNESS, assess_face_quality


def _landmark_xy(point: Any) -> tuple[float, float]:
    if isinstance(point, dict):
        return (float(point["x"]), float(point["y"]))
    return (float(point.x), float(point.y))


def _hand_centroid_and_bbox(
    hand_landmarks: Sequence[Any],
) -> tuple[tuple[float, float], tuple[float, float, float, float]]:
    pts = [_landmark_xy(p) for p in hand_landmarks]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    cx = float(sum(xs) / len(xs))
    cy = float(sum(ys) / len(ys))
    min_x, max_x = max(0.0, min(xs)), min(1.0, max(xs))
    min_y, max_y = max(0.0, min(ys)), min(1.0, max(ys))
    return (cx, cy), (min_x, min_y, max(0.0, max_x - min_x), max(0.0, max_y - min_y))


def _boxes_interact(
    hand_box: tuple[float, float, float, float],
    phone_box: tuple[float, float, float, float],
    *,
    margin: float = 0.06,
) -> bool:
    hx, hy, hw, hh = hand_box
    px, py, pw, ph = phone_box
    x1 = max(hx - margin, px - margin)
    y1 = max(hy - margin, py - margin)
    x2 = min(hx + hw + margin, px + pw + margin)
    y2 = min(hy + hh + margin, py + ph + margin)
    return x2 > x1 and y2 > y1


def _assign_item_to_face(
    center_xy: tuple[float, float],
    face_bboxes: Sequence[tuple[float, float, float, float]],
) -> int | None:
    """Assign a normalized hand/phone center to its owning face index."""
    if len(face_bboxes) == 1:
        return 0
    cx, cy = center_xy
    best_idx: int | None = None
    best_dist = float("inf")
    for idx, (fx, fy, fw, fh) in enumerate(face_bboxes):
        # Personal workspace spans laterally around the shoulders and down to lap/desk.
        in_zone = (
            (fx - 1.2 * fw) <= cx <= (fx + 2.2 * fw)
            and (fy - 0.5 * fh) <= cy <= (fy + 3.0 * fh)
        )
        if not in_zone:
            continue
        face_cx = fx + fw * 0.5
        face_cy = fy + fh * 0.5
        dist = hypot(cx - face_cx, cy - face_cy)
        if dist < best_dist:
            best_dist = dist
            best_idx = idx
    return best_idx


def associate_hands_and_phones(
    face_bboxes: Sequence[tuple[float, float, float, float]],
    hands: Sequence[Sequence[Any]],
    phones: Sequence[dict[str, Any]],
) -> list[tuple[dict[str, float], dict[str, float]]]:
    """Associate detected hands and phones cleanly to each detected face."""
    n_faces = len(face_bboxes)
    per_face_hands: list[list[tuple[tuple[float, float], tuple[float, float, float, float]]]] = [
        [] for _ in range(n_faces)
    ]
    per_face_phones: list[list[dict[str, Any]]] = [[] for _ in range(n_faces)]

    for hand in hands:
        if not hand:
            continue
        centroid, bbox = _hand_centroid_and_bbox(hand)
        owner = _assign_item_to_face(centroid, face_bboxes)
        if owner is not None:
            per_face_hands[owner].append((centroid, bbox))

    for phone in phones:
        box = tuple(phone.get("bbox", (0.0, 0.0, 0.0, 0.0)))
        if len(box) != 4:
            continue
        cx = box[0] + box[2] * 0.5
        cy = box[1] + box[3] * 0.5
        owner = _assign_item_to_face((cx, cy), face_bboxes)
        if owner is not None:
            per_face_phones[owner].append({"score": float(phone.get("score", 0.0)), "bbox": box})

    results: list[tuple[dict[str, float], dict[str, float]]] = []
    for idx in range(n_faces):
        face_hands = per_face_hands[idx]
        face_phones = per_face_phones[idx]
        left_hands = [c for c, _b in face_hands if c[0] < 0.5]
        right_hands = [c for c, _b in face_hands if c[0] >= 0.5]

        left_hx, left_hy = left_hands[0] if left_hands else (0.0, 0.0)
        right_hx, right_hy = right_hands[0] if right_hands else (0.0, 0.0)

        top_phone = max(face_phones, key=lambda p: p["score"], default=None)
        phone_present = 1.0 if top_phone is not None else 0.0
        phone_conf = float(top_phone["score"]) if top_phone is not None else 0.0

        interacting = False
        for _centroid, hbox in face_hands:
            for phone in face_phones:
                if _boxes_interact(hbox, phone["bbox"]):
                    interacting = True
                    break
            if interacting:
                break

        hand_features = {
            "hand_count": float(len(face_hands)),
            "left_hand_x": float(left_hx),
            "left_hand_y": float(left_hy),
            "right_hand_x": float(right_hx),
            "right_hand_y": float(right_hy),
            "hand_obj_interaction": 1.0 if interacting else 0.0,
        }
        phone_features = {
            "phone_present": phone_present,
            "phone_conf": phone_conf,
        }
        results.append((hand_features, phone_features))
    return results


def compute_ear(landmarks: Sequence[Any]) -> float | None:
    """Compute Eye Aspect Ratio (EAR) across both eyes for drowsiness/blink detection."""
    if len(landmarks) < 387:
        return None
    try:
        def pt(idx: int) -> tuple[float, float]:
            p = landmarks[idx]
            if isinstance(p, dict):
                return (float(p["x"]), float(p["y"]))
            return (float(p.x), float(p.y))

        def dist(i1: int, i2: int) -> float:
            p1, p2 = pt(i1), pt(i2)
            return hypot(p1[0] - p2[0], p1[1] - p2[1])

        left_ear = dist(159, 145) / (dist(33, 133) + 1e-6)
        right_ear = dist(386, 374) / (dist(263, 362) + 1e-6)
        return float((left_ear + right_ear) / 2.0)
    except Exception:
        return None


def compute_iris_gaze(landmarks: Sequence[Any]) -> float | None:
    """Compute horizontal iris center ratio relative to eye corners (0.5 is centered)."""
    h_gaze, _ = compute_iris_gaze_2d(landmarks)
    return h_gaze


def compute_iris_gaze_2d(landmarks: Sequence[Any]) -> tuple[float | None, float | None]:
    """Compute 2D iris gaze ratios (horizontal and vertical relative to eye bounds).

    Returns:
        tuple (gaze_h, gaze_v):
        - gaze_h: 0.5 is centered horizontally, <0.38 is looking left, >0.62 is looking right.
        - gaze_v: ~0.45-0.55 is centered vertically, >0.65 is looking down (phone/desk),
                  <0.35 is looking up (ceiling).
    """
    if len(landmarks) < 478:
        return None, None
    try:
        def pt(idx: int) -> tuple[float, float]:
            p = landmarks[idx]
            if isinstance(p, dict):
                return (float(p["x"]), float(p["y"]))
            return (float(p.x), float(p.y))

        def dist(i1: int, i2: int) -> float:
            p1, p2 = pt(i1), pt(i2)
            return hypot(p1[0] - p2[0], p1[1] - p2[1])

        # Horizontal: distance from iris to inner eye corner / total eye width
        left_gaze_h = dist(468, 133) / (dist(33, 133) + 1e-6)
        right_gaze_h = dist(473, 362) / (dist(263, 362) + 1e-6)
        gaze_h = float((left_gaze_h + right_gaze_h) / 2.0)

        # Vertical: (iris_y - upper_eyelid_y) / (lower_eyelid_y - upper_eyelid_y)
        # Left eye: upper 159, lower 145, iris 468
        p159, p145, p468 = pt(159), pt(145), pt(468)
        left_eye_open_h = p145[1] - p159[1]
        left_gaze_v = (p468[1] - p159[1]) / (left_eye_open_h + 1e-6) if left_eye_open_h > 0 else 0.5

        # Right eye: upper 386, lower 374, iris 473
        p386, p374, p473 = pt(386), pt(374), pt(473)
        right_eye_open_h = p374[1] - p386[1]
        right_gaze_v = (
            (p473[1] - p386[1]) / (right_eye_open_h + 1e-6)
            if right_eye_open_h > 0
            else 0.5
        )

        gaze_v = float((left_gaze_v + right_gaze_v) / 2.0)
        return gaze_h, gaze_v
    except Exception:
        return None, None


def extract_frame_features(
    frame_bgr: Any,
    *,
    timestamp_ms: int,
    landmarker: Any,
    hand_landmarker: Any = None,
    object_detector: Any = None,
    min_sharpness: float = DEFAULT_MIN_SHARPNESS,
) -> list[dict[str, Any]]:
    """Return one anonymous multi-modal feature record per detected face."""

    faces = landmarker.detect(frame_bgr, timestamp_ms)
    records: list[dict[str, Any]] = []
    face_count = len(faces)
    if face_count == 0:
        return records

    frame_height, frame_width = getattr(frame_bgr, "shape", (0, 0))[:2]
    qualities = [
        assess_face_quality(
            landmarks,
            frame_bgr=frame_bgr,
            min_sharpness=min_sharpness,
        )
        for landmarks in faces
    ]
    face_bboxes = [q.bbox for q in qualities]

    hands: list[Sequence[Any]] = []
    if hand_landmarker is not None:
        try:
            hands = hand_landmarker.detect(frame_bgr, timestamp_ms)
        except Exception:
            hands = []

    phones: list[dict[str, Any]] = []
    if object_detector is not None:
        try:
            phones = object_detector.detect(frame_bgr, timestamp_ms)
        except Exception:
            phones = []

    associations = associate_hands_and_phones(face_bboxes, hands, phones)

    for temporary_face_index, (landmarks, quality, (hand_feats, phone_feats)) in enumerate(
        zip(faces, qualities, associations)
    ):
        head_pose = (
            estimate_head_pose(
                landmarks,
                frame_width=int(frame_width),
                frame_height=int(frame_height),
            )
            if frame_width and frame_height
            else None
        )
        head_pose_reason = "ok" if head_pose is not None else "head_pose_unavailable"
        diagnostics = {
            "head_pose_reason": head_pose_reason,
            "head_pose_method": head_pose.method if head_pose is not None else "solvePnP",
        }
        ear = compute_ear(landmarks)
        iris_gaze, iris_gaze_v = compute_iris_gaze_2d(landmarks)
        phone_present = bool(phone_feats.get("phone_present", 0.0) >= 0.5)
        phone_conf = float(phone_feats.get("phone_conf", 0.0))
        if not quality.accepted:
            records.append(
                {
                    "timestamp_ms": int(timestamp_ms),
                    "temporary_face_index": temporary_face_index,
                    "quality_score": quality.score,
                    "sharpness": quality.sharpness,
                    "raw_sharpness": quality.raw_sharpness,
                    "quality_reason": quality.reason,
                    "bbox": quality.bbox,
                    "head_pose": head_pose.as_dict() if head_pose else None,
                    "head_pose_reason": head_pose_reason,
                    "diagnostics": diagnostics,
                    "ear": ear,
                    "iris_gaze": iris_gaze,
                    "iris_gaze_v": iris_gaze_v,
                    "has_iris_landmarks": len(landmarks) >= 478,
                    "phone_present": phone_present,
                    "phone_conf": phone_conf,
                    "hand_count": int(hand_feats.get("hand_count", 0.0)),
                    "hand_obj_interaction": bool(
                        hand_feats.get("hand_obj_interaction", 0.0) >= 0.5
                    ),
                    "features": None,
                }
            )
            continue
        features = adapt_runtime_landmarks(
            landmarks,
            face_count=face_count,
            head_pose=head_pose,
            ear=ear,
            iris_gaze=iris_gaze,
            iris_gaze_v=iris_gaze_v,
            hand_features=hand_feats,
            phone_features=phone_feats,
            frame_width=int(frame_width) if frame_width and frame_height else None,
            frame_height=int(frame_height) if frame_width and frame_height else None,
        )
        if tuple(features) != FEATURE_NAMES:
            raise ValueError("Runtime extractor returned a feature schema mismatch")
        records.append(
            {
                "timestamp_ms": int(timestamp_ms),
                "temporary_face_index": temporary_face_index,
                "quality_score": quality.score,
                "sharpness": quality.sharpness,
                "raw_sharpness": quality.raw_sharpness,
                "quality_reason": quality.reason,
                "bbox": quality.bbox,
                "head_pose": head_pose.as_dict() if head_pose else None,
                "head_pose_reason": head_pose_reason,
                "diagnostics": diagnostics,
                "ear": ear,
                "iris_gaze": iris_gaze,
                "iris_gaze_v": iris_gaze_v,
                "has_iris_landmarks": len(landmarks) >= 478,
                "phone_present": phone_present,
                "phone_conf": phone_conf,
                "hand_count": int(hand_feats.get("hand_count", 0.0)),
                "hand_obj_interaction": bool(hand_feats.get("hand_obj_interaction", 0.0) >= 0.5),
                "features": features,
            }
        )
    return records
