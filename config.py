"""إعدادات نظام مراقبة الامتحانات الذكي."""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# كاميرا Tapo C500 (ليس C200)
_CAM_USER = "MMR111"
_CAM_PASS = "Camera12345"
_CAM_IP = "192.168.1.44"
_CAM_BASE = f"rtsp://{_CAM_USER}:{_CAM_PASS}@{_CAM_IP}:554"

CAMERA_MODEL = "Tapo C500"
CAMERA_RTSP_URLS = [
    f"{_CAM_BASE}/stream2",
    os.environ.get("EXAM_CAMERA_URL", f"{_CAM_BASE}/stream1"),
    f"{_CAM_BASE}/h264Preview_01_main",
]
CAMERA_URL = CAMERA_RTSP_URLS[0]
CAMERA_FALLBACK = 0
USE_WEBCAM_FALLBACK = False
RTSP_BUFFER_SIZE = 1
RTSP_FRAME_WIDTH = 1280
RTSP_FRAME_HEIGHT = 720
PROCESS_WIDTH = 720
DASHBOARD_WIDTH = 640
DASHBOARD_JPEG_QUALITY = 55
DETECT_EVERY_N_FRAMES = 3
FACE_EVERY_N_FRAMES = 2
DASHBOARD_VERSION = "4.6"
DASHBOARD_WIDTH = 854
DASHBOARD_DEFAULT_AI_FEED = True

ENABLE_SOUND_ALERT = True

YOLO_MODEL = os.path.join(BASE_DIR, "yolov8n.pt")
YOLO_CONFIDENCE = 0.5
PERSON_CLASS = 0
PHONE_CLASS = 67

# لجنة مراقبة — مسموح بعدد أشخاص (لن يُرفع بلاغ extra-person)
COMMITTEE_MODE = True
MAX_ALLOWED_PERSONS = 8
# مخالفة extra-person فقط إذا تجاوز هذا (طالب + لجنة)
EXTRA_PERSON_ALERT_ABOVE = 8

FACE_MODEL = os.path.join(BASE_DIR, "models", "face_landmarker.task")

DATA_DIR = os.path.join(BASE_DIR, "data")
EVIDENCE_DIR = os.path.join(DATA_DIR, "evidence")
VIOLATIONS_LOG = os.path.join(DATA_DIR, "violations.csv")
DISTURBANCE_LOG = os.path.join(DATA_DIR, "disturbances.csv")
INCIDENTS_DIR = os.path.join(DATA_DIR, "incidents")
VIDEO_BUFFER_SECONDS = 3
VIDEO_FPS = 20

HEAD_YAW_THRESHOLD = 45
HEAD_PITCH_THRESHOLD = 35
HEAD_OFFSET_THRESHOLD = 8
GAZE_LEFT_RATIO = 0.35
GAZE_RIGHT_RATIO = 0.65
LOOK_AWAY_SECONDS = 10
EYE_AWAY_SECONDS = 5

# فترة بين بلاغين من نفس النوع — المراقبة لا تتوقف
VIOLATION_COOLDOWN_SEC = 15

INCIDENT_SNAPSHOT_COUNT = 5
STUDENTS_FILE = os.path.join(BASE_DIR, "data", "students.json")
REQUIRE_INCIDENT_APPROVAL = True
UI_LANGUAGE = "en"

VIOLATION_LABELS = {
    "phone": "Mobile Phone Usage",
    "look_away": "Head Turn Away",
    "eye_cheating": "Suspicious Eye Movement",
    "multiple_persons": "Unauthorized Extra Person",
}

SCORE_START = 100
DEDUCTION_PHONE = 20
DEDUCTION_LOOK_AWAY = 15
DEDUCTION_EYE = 10
DEDUCTION_MULTIPLE_PERSONS = 25

FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000

IOT_LIGHT_URL = os.environ.get("IOT_LIGHT_URL", "")
IOT_DOOR_URL = os.environ.get("IOT_DOOR_URL", "")
IOT_WINDOW_URL = os.environ.get("IOT_WINDOW_URL", "")

ASSETS_DIR = os.path.join(BASE_DIR, "assets")
APP_ICON = os.path.join(ASSETS_DIR, "app_icon.ico")
