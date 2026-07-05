import cv2
import mediapipe as mp
import time

import config
from modules.camera import CameraStream

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=config.FACE_MODEL),
    running_mode=VisionRunningMode.VIDEO,
    num_faces=1
)

landmarker = FaceLandmarker.create_from_options(options)

cap = CameraStream()

if not cap.cap or not cap.cap.isOpened():
    print("Failed To Open Camera")
    exit()

frame_timestamp = 0
look_away_start = None
violation_sent = False

# =========================
# Main Loop
# =========================

while True:

    ret, frame = cap.read()

    if not ret:
        continue

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = landmarker.detect_for_video(
        mp_image,
        frame_timestamp
    )

    frame_timestamp += 33

    if len(result.face_landmarks) > 0:

        h, w, _ = frame.shape

        xs = []
        ys = []

        # =====================
        # Draw Face Points
        # =====================

        for lm in result.face_landmarks[0]:

            x = int(lm.x * w)
            y = int(lm.y * h)

            xs.append(x)
            ys.append(y)

            cv2.circle(
                frame,
                (x, y),
                1,
                (0, 255, 0),
                -1
            )

        # =====================
        # Face Rectangle
        # =====================

        x1 = min(xs)
        y1 = min(ys)

        x2 = max(xs)
        y2 = max(ys)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "FACE",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        # =====================
        # RIGHT EYE
        # =====================

        RIGHT_EYE = [33, 133, 160, 159, 158, 144, 145, 153]

        eye_points = []

        for idx in RIGHT_EYE:

            lm = result.face_landmarks[0][idx]

            x = int(lm.x * w)
            y = int(lm.y * h)

            eye_points.append((x, y))

        xs_eye = [p[0] for p in eye_points]
        ys_eye = [p[1] for p in eye_points]

        cv2.rectangle(
            frame,
            (min(xs_eye)-5, min(ys_eye)-5),
            (max(xs_eye)+5, max(ys_eye)+5),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "RIGHT EYE",
            (min(xs_eye), min(ys_eye)-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0,255,0),
            2
        )

        # =====================
        # LEFT EYE
        # =====================

        LEFT_EYE = [362, 263, 387, 386, 385, 373, 374, 380]

        eye_points = []

        for idx in LEFT_EYE:

            lm = result.face_landmarks[0][idx]

            x = int(lm.x * w)
            y = int(lm.y * h)

            eye_points.append((x, y))

        xs_eye = [p[0] for p in eye_points]
        ys_eye = [p[1] for p in eye_points]

        cv2.rectangle(
            frame,
            (min(xs_eye)-5, min(ys_eye)-5),
            (max(xs_eye)+5, max(ys_eye)+5),
            (255, 0, 0),
            2
        )

        cv2.putText(
            frame,
            "LEFT EYE",
            (min(xs_eye), min(ys_eye)-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255,0,0),
            2
        )

        # =====================
        # MOUTH
        # =====================

        MOUTH = [61, 291, 13, 14, 78, 308]

        mouth_points = []

        for idx in MOUTH:

            lm = result.face_landmarks[0][idx]

            x = int(lm.x * w)
            y = int(lm.y * h)

            mouth_points.append((x, y))

        xs_mouth = [p[0] for p in mouth_points]
        ys_mouth = [p[1] for p in mouth_points]

        cv2.rectangle(
            frame,
            (min(xs_mouth)-5, min(ys_mouth)-5),
            (max(xs_mouth)+5, max(ys_mouth)+5),
            (0, 0, 255),
            2
        )

        cv2.putText(
            frame,
            "MOUTH",
            (min(xs_mouth), min(ys_mouth)-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0,0,255),
            2
        )

        # =====================
        # Head Direction
        # =====================

        nose = result.face_landmarks[0][1]

        left_eye = result.face_landmarks[0][33]
        right_eye = result.face_landmarks[0][263]

        nose_x = nose.x * w

        left_x = left_eye.x * w
        right_x = right_eye.x * w

        eye_center = (left_x + right_x) / 2

        offset = nose_x - eye_center

        direction = "CENTER"

        if offset > config.HEAD_OFFSET_THRESHOLD:
            direction = "RIGHT"
        elif offset < -config.HEAD_OFFSET_THRESHOLD:
            direction = "LEFT"

        cv2.putText(
            frame,
            f"LOOK: {direction}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,255),
            3
        )
           # =====================
        # Look Away Timer
        # =====================

        if direction != "CENTER":

            if look_away_start is None:

                look_away_start = time.time()
                violation_sent = False
                away_time = 0

            else:

                away_time = int(
                    time.time() - look_away_start
                )

            cv2.putText(
                frame,
                f"AWAY: {away_time}s",
                (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                3
            )

            if away_time >= config.LOOK_AWAY_SECONDS:

                cv2.putText(
                    frame,
                    "CHEATING ALERT",
                    (20, 180),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3
                )

                if not violation_sent:

                    filename = (
                        f"look_away_{int(time.time())}.jpg"
                    )

                    cv2.imwrite(
                        filename,
                        frame
                    )

                    print(
                        f"Violation Saved: {filename}"
                    )

                    violation_sent = True

        else:

            look_away_start = None
            violation_sent = False

    cv2.imshow(
        "Face Landmarker",
        frame
    )

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()