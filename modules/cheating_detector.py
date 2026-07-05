"""
Unified cheating detection engine — YOLO + MediaPipe face/head/gaze.
Drawing style matches original face_landmarker_test / exam_monitor overlays.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import mediapipe as mp
from ultralytics import YOLO

import config
from modules.head_pose import classify_head, estimate_head_pose

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Original face region indices (face_landmarker_test.py)
RIGHT_EYE_IDX = [33, 133, 160, 159, 158, 144, 145, 153]
LEFT_EYE_IDX = [362, 263, 387, 386, 385, 373, 374, 380]
MOUTH_IDX = [61, 291, 13, 14, 78, 308]


@dataclass
class CheatingResult:
    person_count: int = 0
    phone_detected: bool = False
    face_detected: bool = False
    head_direction: str = "CENTER"
    gaze_direction: str = "CENTER"
    look_away_seconds: int = 0
    eye_away_seconds: int = 0
    head_yaw: float = 0.0
    head_pitch: float = 0.0
    head_angles: dict = field(default_factory=dict)
    face_crop: object | None = None
    student_status: str = "Normal"
    threat_level: str = "LOW"
    active_disturbances: list = field(default_factory=list)
    modules: list = field(default_factory=list)
    violation_ready: dict = field(default_factory=dict)


class CheatingDetector:
    """YOLO person/phone + MediaPipe face mesh, eyes, mouth, head & gaze."""

    def __init__(self):
        print("[CheatingDetector] Loading YOLOv8...")
        self.yolo = YOLO(config.YOLO_MODEL)
        print("[CheatingDetector] Loading Face Landmarker...")
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=config.FACE_MODEL),
            running_mode=VisionRunningMode.VIDEO,
            num_faces=1,
        )
        self.landmarker = FaceLandmarker.create_from_options(options)

        self.frame_timestamp = 0
        self.look_away_start = None
        self.gaze_start = None
        self._last_yolo = (0, False)
        self._last_face = ("CENTER", "CENTER", 0, 0, False, {})
        self._viz = {
            "person_boxes": [],
            "phone_boxes": [],
            "landmark_points": [],
            "face_box": None,
            "right_eye_box": None,
            "left_eye_box": None,
            "mouth_box": None,
            "iris_right": None,
            "iris_left": None,
            "face_ok": False,
        }
        self._last_head_angles: dict = {}
        self._last_face_crop = None

    @property
    def last_head_angles(self) -> dict:
        return self._last_head_angles

    @property
    def last_face_crop(self):
        return self._last_face_crop

    @staticmethod
    def _region_box(lms, w: int, h: int, indices: list[int], pad: int = 5):
        xs, ys = [], []
        for idx in indices:
            xs.append(int(lms[idx].x * w))
            ys.append(int(lms[idx].y * h))
        return min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad

    def detect_yolo(self, frame) -> tuple[int, bool]:
        results = self.yolo(frame, verbose=False)
        persons = 0
        phone = False
        person_boxes = []
        phone_boxes = []

        for box in results[0].boxes:
            conf = float(box.conf[0])
            if conf < config.YOLO_CONFIDENCE:
                continue
            cls = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            if cls == config.PERSON_CLASS:
                persons += 1
                person_boxes.append((x1, y1, x2, y2))
            elif cls == config.PHONE_CLASS:
                phone = True
                phone_boxes.append((x1, y1, x2, y2))

        self._viz["person_boxes"] = person_boxes
        self._viz["phone_boxes"] = phone_boxes
        return persons, phone

    def calc_gaze(self, lms, w: int, h: int) -> tuple[str, tuple | None, tuple | None]:
        """Original iris markers: red=right, blue=left."""
        ratios = []
        iris_r = iris_l = None

        rx = int(lms[468].x * w)
        ry = int(lms[468].y * h)
        rl, rr = int(lms[33].x * w), int(lms[133].x * w)
        if rr - rl > 1:
            ratios.append((rx - rl) / (rr - rl))
            iris_r = (rx, ry)

        lx = int(lms[473].x * w)
        ly = int(lms[473].y * h)
        ll, lr = int(lms[362].x * w), int(lms[263].x * w)
        if lr - ll > 1:
            ratios.append((lx - ll) / (lr - ll))
            iris_l = (lx, ly)

        if not ratios:
            return "CENTER", iris_r, iris_l
        avg = sum(ratios) / len(ratios)
        if avg < config.GAZE_LEFT_RATIO:
            return "LEFT", iris_r, iris_l
        if avg > config.GAZE_RIGHT_RATIO:
            return "RIGHT", iris_r, iris_l
        return "CENTER", iris_r, iris_l

    def detect_face(self, frame) -> tuple[str, str, int, int, bool, dict]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(mp_image, self.frame_timestamp)
        self.frame_timestamp += 33

        if not result.face_landmarks:
            self._last_face_crop = None
            self._viz.update({
                "landmark_points": [],
                "face_box": None,
                "right_eye_box": None,
                "left_eye_box": None,
                "mouth_box": None,
                "iris_right": None,
                "iris_left": None,
                "face_ok": False,
            })
            return "CENTER", "CENTER", 0, 0, False, {}

        h, w, _ = frame.shape
        lms = result.face_landmarks[0]

        points = []
        xs, ys = [], []
        for lm in lms:
            x, y = int(lm.x * w), int(lm.y * h)
            points.append((x, y))
            xs.append(x)
            ys.append(y)

        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        pad = 10
        self._last_face_crop = frame[
            max(0, y1 - pad): min(h, y2 + pad),
            max(0, x1 - pad): min(w, x2 + pad),
        ].copy()

        raw = estimate_head_pose(lms, w, h)
        pose = classify_head(
            raw["yaw_raw"], raw["pitch_raw"],
            config.HEAD_YAW_THRESHOLD, config.HEAD_PITCH_THRESHOLD,
        )
        head_dir = pose["direction"]
        self._last_head_angles = {
            "yaw": pose["yaw"],
            "pitch": pose["pitch"],
            "direction": head_dir,
        }

        gaze, iris_r, iris_l = self.calc_gaze(lms, w, h)
        self._viz.update({
            "landmark_points": points,
            "face_box": (x1, y1, x2, y2),
            "right_eye_box": self._region_box(lms, w, h, RIGHT_EYE_IDX),
            "left_eye_box": self._region_box(lms, w, h, LEFT_EYE_IDX),
            "mouth_box": self._region_box(lms, w, h, MOUTH_IDX),
            "iris_right": iris_r,
            "iris_left": iris_l,
            "face_ok": True,
        })

        head_turned = head_dir != "CENTER"
        look_sec = self._tick_timer(head_turned, "look", config.LOOK_AWAY_SECONDS)
        eye_sec = self._tick_timer(gaze in ("LEFT", "RIGHT"), "gaze", config.EYE_AWAY_SECONDS)
        return head_dir, gaze, look_sec, eye_sec, True, self._last_head_angles

    def _tick_timer(self, active, kind, threshold) -> int:
        start_attr = "look_away_start" if kind == "look" else "gaze_start"
        start = getattr(self, start_attr)
        if active:
            if start is None:
                setattr(self, start_attr, time.time())
                start = getattr(self, start_attr)
            return int(time.time() - start)
        setattr(self, start_attr, None)
        return 0

    def draw_original_markers(
        self, frame, head, gaze, look_sec, eye_sec, angles, phone: bool,
    ):
        """Visual markers only — no text on the camera feed."""
        for x1, y1, x2, y2 in self._viz.get("person_boxes", []):
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        for x1, y1, x2, y2 in self._viz.get("phone_boxes", []):
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)

        if not self._viz.get("face_ok"):
            return

        for x, y in self._viz.get("landmark_points", []):
            cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

        fb = self._viz.get("face_box")
        if fb:
            x1, y1, x2, y2 = fb
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

        if self._viz.get("iris_right"):
            rx, ry = self._viz["iris_right"]
            cv2.circle(frame, (rx, ry), 4, (0, 0, 255), -1)
        if self._viz.get("iris_left"):
            lx, ly = self._viz["iris_left"]
            cv2.circle(frame, (lx, ly), 4, (255, 0, 0), -1)

    def draw_hud(self, frame, persons, phone, score: float):
        """HUD text disabled — stats shown on dashboard only."""
        pass

    def _student_status(self, persons, phone, face_ok, head, gaze, look_sec, eye_sec) -> str:
        if phone:
            return "Violation"
        if not config.COMMITTEE_MODE and persons > config.EXTRA_PERSON_ALERT_ABOVE:
            return "Violation"
        if look_sec >= config.LOOK_AWAY_SECONDS or eye_sec >= config.EYE_AWAY_SECONDS:
            return "Violation"
        if head != "CENTER" or gaze != "CENTER" or look_sec > 0 or eye_sec > 0:
            return "Suspicious"
        if not face_ok:
            return "No Face"
        return "Normal"

    def _threat_level(self, status: str, phone: bool, look_sec: int, eye_sec: int) -> str:
        if status == "Violation" or phone:
            return "CRITICAL"
        if look_sec >= config.LOOK_AWAY_SECONDS - 2 or eye_sec >= config.EYE_AWAY_SECONDS - 1:
            return "HIGH"
        if status == "Suspicious":
            return "MEDIUM"
        if status == "No Face":
            return "LOW"
        return "CLEAR"

    def _build_modules(self, persons, phone, face_ok, head, gaze, look_sec, eye_sec) -> list[dict]:
        extra = not config.COMMITTEE_MODE and persons > config.EXTRA_PERSON_ALERT_ABOVE
        return [
            {"id": "yolo_phone", "name": "Phone Detection", "engine": "YOLOv8",
             "active": phone, "triggered": phone,
             "detail": "Mobile phone in frame" if phone else "Clear"},
            {"id": "yolo_person", "name": "Person Count", "engine": "YOLOv8",
             "active": persons > 0, "triggered": extra,
             "detail": f"{persons} person(s) detected"},
            {"id": "head_pose", "name": "Head Pose", "engine": "MediaPipe + PnP",
             "active": face_ok and head != "CENTER",
             "triggered": look_sec >= config.LOOK_AWAY_SECONDS,
             "detail": f"{head} · {look_sec}s / {config.LOOK_AWAY_SECONDS}s"},
            {"id": "gaze_track", "name": "Gaze Tracking", "engine": "MediaPipe Iris",
             "active": face_ok and gaze != "CENTER",
             "triggered": eye_sec >= config.EYE_AWAY_SECONDS,
             "detail": f"{gaze} · {eye_sec}s / {config.EYE_AWAY_SECONDS}s"},
            {"id": "face_presence", "name": "Face Visibility", "engine": "MediaPipe",
             "active": not face_ok, "triggered": False,
             "detail": "Face visible" if face_ok else "Face not detected"},
        ]

    def process(self, frame, frame_count: int, score: float = 100.0) -> CheatingResult:
        n = frame_count

        if n % config.DETECT_EVERY_N_FRAMES == 0:
            persons, phone = self.detect_yolo(frame)
            self._last_yolo = (persons, phone)
        else:
            persons, phone = self._last_yolo

        if n % config.FACE_EVERY_N_FRAMES == 0:
            head, gaze, look_sec, eye_sec, face_ok, angles = self.detect_face(frame)
            self._last_face = (head, gaze, look_sec, eye_sec, face_ok, angles)
        else:
            head, gaze, look_sec, eye_sec, face_ok, angles = self._last_face

        self.draw_original_markers(frame, head, gaze, look_sec, eye_sec, angles, phone)
        self.draw_hud(frame, persons, phone, score)

        status = self._student_status(persons, phone, face_ok, head, gaze, look_sec, eye_sec)
        disturbances = []
        if phone:
            disturbances.append("Phone detected")
        if head != "CENTER":
            disturbances.append(f"Head turned {head}")
        if gaze != "CENTER":
            disturbances.append(f"Gaze {gaze}")
        if look_sec > 0:
            disturbances.append(f"Head away {look_sec}s")
        if eye_sec > 0:
            disturbances.append(f"Eye away {eye_sec}s")
        if not face_ok:
            disturbances.append("Face not visible")
        if not config.COMMITTEE_MODE and persons > config.EXTRA_PERSON_ALERT_ABOVE:
            disturbances.append(f"Extra persons ({persons})")

        extra_person = (
            not config.COMMITTEE_MODE and persons > config.EXTRA_PERSON_ALERT_ABOVE
        )

        return CheatingResult(
            person_count=persons,
            phone_detected=phone,
            face_detected=face_ok,
            head_direction=head,
            gaze_direction=gaze,
            look_away_seconds=look_sec,
            eye_away_seconds=eye_sec,
            head_yaw=angles.get("yaw", 0),
            head_pitch=angles.get("pitch", 0),
            head_angles=angles,
            face_crop=self._last_face_crop,
            student_status=status,
            threat_level=self._threat_level(status, phone, look_sec, eye_sec),
            active_disturbances=disturbances,
            modules=self._build_modules(persons, phone, face_ok, head, gaze, look_sec, eye_sec),
            violation_ready={
                "phone": phone,
                "look_away": look_sec >= config.LOOK_AWAY_SECONDS,
                "eye_cheating": eye_sec >= config.EYE_AWAY_SECONDS,
                "multiple_persons": extra_person,
            },
        )
