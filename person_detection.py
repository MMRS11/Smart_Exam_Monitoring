from ultralytics import YOLO
import cv2

import config
from modules.camera import CameraStream

print("Loading YOLO...")
model = YOLO(config.YOLO_MODEL)
print("YOLO Loaded")

cap = CameraStream()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed To Read Frame")
        continue

    results = model(frame, verbose=False)
    persons = 0

    for box in results[0].boxes:
        conf = float(box.conf[0])
        if conf < config.YOLO_CONFIDENCE:
            continue

        cls = int(box.cls[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if cls == config.PERSON_CLASS:
            persons += 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame, f"Person {persons}", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
            )

            if persons > config.MAX_ALLOWED_PERSONS:
                cv2.putText(
                    frame, "ALERT: MULTIPLE PERSONS!", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3,
                )

        elif cls == config.PHONE_CLASS:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(
                frame, "PHONE", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
            )

    cv2.putText(
        frame, f"Persons: {persons}", (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2,
    )

    cv2.imshow("Person Detection", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
