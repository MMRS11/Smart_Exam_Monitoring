"""Head pose estimation — yaw / pitch in degrees (45° threshold)."""

import math

import cv2
import numpy as np

# 3D model points (generic face model, mm)
_MODEL = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -330.0, -65.0),
    (-225.0, 170.0, -135.0),
    (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0, -150.0, -125.0),
], dtype=np.float64)

# MediaPipe landmark indices
_IDX = [1, 152, 33, 263, 61, 291]


def _euler_from_rvec(rvec, tvec):
    rmat, _ = cv2.Rodrigues(rvec)
    sy = math.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
    if sy < 1e-6:
        pitch = math.degrees(math.atan2(-rmat[1, 2], rmat[1, 1]))
        yaw = math.degrees(math.atan2(-rmat[2, 0], sy))
        roll = 0.0
    else:
        pitch = math.degrees(math.atan2(rmat[2, 1], rmat[2, 2]))
        yaw = math.degrees(math.atan2(-rmat[2, 0], sy))
        roll = math.degrees(math.atan2(rmat[1, 0], rmat[0, 0]))
    return pitch, yaw, roll


def estimate_head_pose(landmarks, frame_w: int, frame_h: int) -> dict:
    """Return pitch, yaw, roll in degrees and direction label."""
    pts = []
    for i in _IDX:
        lm = landmarks[i]
        pts.append((lm.x * frame_w, lm.y * frame_h))
    image_points = np.array(pts, dtype=np.float64)

    focal = frame_w
    center = (frame_w / 2, frame_h / 2)
    camera_matrix = np.array([
        [focal, 0, center[0]],
        [0, focal, center[1]],
        [0, 0, 1],
    ], dtype=np.float64)
    dist = np.zeros((4, 1))

    ok, rvec, tvec = cv2.solvePnP(
        _MODEL, image_points, camera_matrix, dist, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        return {
            "pitch": 0.0, "yaw": 0.0, "roll": 0.0,
            "direction": "CENTER", "turned": False,
        }

    pitch, yaw, roll = _euler_from_rvec(rvec, tvec)

    direction = "CENTER"
    turned = False
    yaw_limit = 45.0  # overridden by caller via config

    return {
        "pitch": round(pitch, 1),
        "yaw": round(yaw, 1),
        "roll": round(roll, 1),
        "direction": direction,
        "turned": turned,
        "yaw_raw": yaw,
        "pitch_raw": pitch,
    }


def classify_head(yaw: float, pitch: float, yaw_threshold: float, pitch_threshold: float) -> dict:
    direction = "CENTER"
    turned = False

    if abs(yaw) >= yaw_threshold:
        turned = True
        direction = "RIGHT" if yaw > 0 else "LEFT"
    elif abs(pitch) >= pitch_threshold:
        turned = True
        direction = "DOWN" if pitch > 0 else "UP"

    return {
        "pitch": round(pitch, 1),
        "yaw": round(yaw, 1),
        "direction": direction,
        "turned": turned,
    }
