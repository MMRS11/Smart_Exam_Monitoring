from ultralytics import YOLO
import cv2

import config
from modules.camera import CameraStream

print("Loading Pose Model...")
pose_model = YOLO("yolov8n-pose.pt")
print("Pose Model Loaded")

cap = CameraStream()

if not cap.cap or not cap.cap.isOpened():
    print("Failed To Open Camera")
    exit()

while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed To Read Frame")
        continue

    results = pose_model(frame, verbose=False)

    if (
        results[0].keypoints is not None
        and len(results[0].keypoints.xy) > 0
    ):

        kpts = results[0].keypoints.xy[0].cpu().numpy()

        # Face Points
        nose = kpts[0]
        left_eye = kpts[1]
        right_eye = kpts[2]
        left_ear = kpts[3]
        right_ear = kpts[4]

        # Shoulders
        left_shoulder = kpts[5]
        right_shoulder = kpts[6]

        # Center Line
        center_x = (left_shoulder[0] + right_shoulder[0]) / 2

        diff = nose[0] - center_x

        # Draw Keypoints
        for x, y in kpts:

            cv2.circle(
                frame,
                (int(x), int(y)),
                5,
                (0, 255, 0),
                -1
            )

        # Draw Center Line
        cv2.line(
            frame,
            (int(center_x), 0),
            (int(center_x), frame.shape[0]),
            (255, 0, 0),
            2
        )

        # Draw Nose
        cv2.circle(
            frame,
            (int(nose[0]), int(nose[1])),
            8,
            (0, 0, 255),
            -1
        )

        # =====================
        # Face Rectangle
        # =====================

        face_points = [
            nose,
            left_eye,
            right_eye,
            left_ear,
            right_ear
        ]

        valid_points = []

        for p in face_points:

            if p[0] > 0 and p[1] > 0:
                valid_points.append(p)

        if len(valid_points) >= 3:

            xs = [p[0] for p in valid_points]
            ys = [p[1] for p in valid_points]

            face_width = max(xs) - min(xs)
            face_height = max(ys) - min(ys)

            x1 = int(min(xs) - face_width * 0.5)
            y1 = int(min(ys) - face_height * 0.8)

            x2 = int(max(xs) + face_width * 0.5)
            y2 = int(max(ys) + face_height * 2.0)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "FACE",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

        # =====================
        # Head Turn Detection
        # =====================

        if abs(diff) > 80:

            cv2.putText(
                frame,
                "HEAD TURN > 45 DEG",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                3
            )

    cv2.imshow("Head Turn Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()