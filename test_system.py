"""اختبار وحدات نظام مراقبة الامتحانات — المهمة 15."""

import importlib
import os
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

PASS = 0
FAIL = 0


def check(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name} — {detail}")


def main():
    print("=" * 50)
    print("Smart Exam Monitoring — System Tests")
    print("=" * 50)

    # 1. Imports
    print("\n[1] Module imports")
    try:
        import config
        check("config", True)
    except Exception as e:
        check("config", False, str(e))

    try:
        from modules.violations import ViolationLogger
        check("violations", True)
    except Exception as e:
        check("violations", False, str(e))

    try:
        from modules.scoring import ScoreManager
        check("scoring", True)
    except Exception as e:
        check("scoring", False, str(e))

    try:
        from modules.iot_controller import IoTController
        check("iot_controller", True)
    except Exception as e:
        check("iot_controller", False, str(e))

    try:
        exam = importlib.import_module("exam_monitor")
        check("exam_monitor", True)
    except Exception as e:
        check("exam_monitor", False, str(e))
        return

    # 2. Config files
    print("\n[2] Required files")
    check("yolov8n.pt", os.path.exists(os.path.join(BASE, "yolov8n.pt")))
    check(
        "face_landmarker.task",
        os.path.exists(os.path.join(BASE, "models", "face_landmarker.task")),
    )
    check(
        "templates/index.html",
        os.path.exists(os.path.join(BASE, "templates", "index.html")),
    )

    # 3. Scoring
    print("\n[3] Scoring system")
    scorer = ScoreManager()
    check("initial score 100", scorer.get_score() == 100)
    scorer.apply_violation("phone")
    check("phone deduction", scorer.get_score() == 80)
    scorer.apply_violation("look_away")
    check("look_away deduction", scorer.get_score() == 65)

    # 4. IoT
    print("\n[4] IoT controller")
    iot = IoTController()
    iot.set_light(False)
    check("light off", iot.get_status()["light"] is False)
    iot.set_door(False)
    check("door unlock", iot.get_status()["door_locked"] is False)
    iot.set_window(False)
    check("window open", iot.get_status()["window_closed"] is False)

    # 5. Violation logger
    print("\n[5] Violation logging")
    import numpy as np
    logger = ViolationLogger()
    dummy = np.zeros((100, 100, 3), dtype=np.uint8)
    paths = logger.save_violation(dummy, [], "test", 95.0)
    check("evidence saved", os.path.exists(paths["image"]))
    logger.log_disturbance("test", "detection test")
    check("disturbance log", os.path.exists(config.DISTURBANCE_LOG))

    # 6. Flask routes
    print("\n[6] Flask dashboard")
    client = exam.app.test_client()
    r = client.get("/")
    check("index page", r.status_code == 200)
    r = client.get("/api/status")
    check("status API", r.status_code == 200)
    data = r.get_json()
    check("student_status field", "student_status" in data)
    r = client.get("/api/violations")
    check("violations API", r.status_code == 200)

    # 7. Camera module
    print("\n[7] Camera RTSP")
    try:
        from modules.camera import CameraStream
        cam = CameraStream()
        ret, frame = cam.read()
        check("RTSP frame", ret and frame is not None)
        cam.release()
    except Exception as e:
        check("RTSP frame", False, str(e))

    # 8. Video evidence
    print("\n[8] Video evidence")
    frames = [dummy] * 5
    paths = logger.save_violation(dummy, frames, "test_video", 90.0)
    check("video saved", paths.get("video") and os.path.exists(paths["video"]))

    # Summary
    print("\n" + "=" * 50)
    print(f"Results: {PASS} passed, {FAIL} failed")
    print("=" * 50)
    return FAIL == 0


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)
