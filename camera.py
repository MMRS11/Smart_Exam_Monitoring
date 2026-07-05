import cv2
from modules.camera import CameraStream

cap = CameraStream()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera Error — retrying...")
        continue

    cv2.imshow("Camera", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
