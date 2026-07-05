from ultralytics import YOLO
import cv2
import time

import config
from modules.camera import CameraStream
from modules.violations import ViolationLogger

print("Loading YOLO...")
model = YOLO(config.YOLO_MODEL)
print("YOLO Loaded")

cap = CameraStream()
logger = ViolationLogger()
phone_saved = False

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed To Read Frame")
        continue

    results = model(frame, verbose=False)
    phone_found = False

    for box in results[0].boxes:
        conf = float(box.conf[0])
        if conf < config.YOLO_CONFIDENCE:
            continue

        cls = int(box.cls[0])
        if cls != config.PHONE_CLASS:
            continue

        phone_found = True
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(
            frame, "PHONE", (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
        )

    if phone_found:
        cv2.putText(
            frame, "PHONE DETECTED", (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3,
        )
        if not phone_saved:
            path = logger.save_evidence(frame, "phone", 100.0)
            print(f"Phone violation saved: {path}")
            phone_saved = True
    else:
        phone_saved = False

    cv2.imshow("Phone Detection", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
