import cv2
import mediapipe as mp
import time

import config
from modules.camera import CameraStream
from modules.violations import ViolationLogger

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=config.FACE_MODEL),
    running_mode=VisionRunningMode.VIDEO,
    num_faces=1,
)

landmarker = FaceLandmarker.create_from_options(options)
cap = CameraStream()
logger = ViolationLogger()

frame_timestamp = 0
gaze_start = None
gaze_violation_sent = False
gaze = "CENTER"

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(mp_image, frame_timestamp)
    frame_timestamp += 33

    if len(result.face_landmarks) > 0:
        h, w, _ = frame.shape
        landmarks = result.face_landmarks[0]

        ratios = []
        rx = landmarks[468].x * w
        ry = landmarks[468].y * h
        rl, rr = landmarks[33].x * w, landmarks[133].x * w
        if rr - rl > 1:
            ratios.append((rx - rl) / (rr - rl))
            cv2.circle(frame, (int(rx), int(ry)), 5, (0, 0, 255), -1)

        lx = landmarks[473].x * w
        ly = landmarks[473].y * h
        ll, lr = landmarks[362].x * w, landmarks[263].x * w
        if lr - ll > 1:
            ratios.append((lx - ll) / (lr - ll))
            cv2.circle(frame, (int(lx), int(ly)), 5, (255, 0, 0), -1)

        gaze = "CENTER"
        if ratios:
            avg = sum(ratios) / len(ratios)
            if avg < config.GAZE_LEFT_RATIO:
                gaze = "LEFT"
            elif avg > config.GAZE_RIGHT_RATIO:
                gaze = "RIGHT"

        cv2.putText(
            frame, f"GAZE: {gaze}", (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3,
        )

    gaze_time = 0
    if gaze in ("LEFT", "RIGHT"):
        if gaze_start is None:
            gaze_start = time.time()
        gaze_time = int(time.time() - gaze_start)
    else:
        gaze_start = None
        gaze_violation_sent = False

    cv2.putText(
        frame, f"EYE AWAY: {gaze_time}s", (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3,
    )

    if gaze_time >= config.EYE_AWAY_SECONDS:
        cv2.putText(
            frame, "EYE CHEATING ALERT", (20, 170),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3,
        )
        if not gaze_violation_sent:
            logger.save_evidence(frame, "eye_cheating", 100.0)
            gaze_violation_sent = True

    cv2.imshow("Eye Tracking", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
