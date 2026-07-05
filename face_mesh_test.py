import cv2
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

url = "rtsp://MMR111:Camera12345@192.168.1.44:554/stream1"

cap = cv2.VideoCapture(url)

while True:

    ret, frame = cap.read()

    if not ret:
        continue

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:

        for face in results.multi_face_landmarks:

            h, w, _ = frame.shape

            xs = []
            ys = []

            for lm in face.landmark:

                x = int(lm.x * w)
                y = int(lm.y * h)

                xs.append(x)
                ys.append(y)

            x1 = min(xs)
            y1 = min(ys)

            x2 = max(xs)
            y2 = max(ys)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0,255,255),
                2
            )

            cv2.putText(
                frame,
                "FACE",
                (x1, y1-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0,255,255),
                2
            )

    cv2.imshow("Face Mesh", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()