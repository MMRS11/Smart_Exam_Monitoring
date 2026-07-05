"""
نظام مراقبة الامتحانات الذكي — Smart Exam Monitoring System
دمج: الكاميرا | YOLO | الوجه | الرأس | العين | المخالفات | IoT | Flask
"""

import argparse
import os
import queue
import subprocess
import sys
import threading
import time
import winsound
from collections import deque
from dataclasses import dataclass, field

import cv2
from flask import Flask, Response, jsonify, render_template, request

import config
from modules.camera import CameraStream
from modules.cheating_detector import CheatingDetector
from modules.network import get_local_ip
from modules.incident_manager import IncidentManager
from modules.iot_controller import IoTController
from modules.scoring import ScoreManager
from modules.violations import ViolationLogger


@dataclass
class MonitorState:
    """حالة مشتركة بين خيط المراقبة ولوحة التحكم."""

    frame_jpeg: bytes = b""
    overlay_jpeg: bytes = b""
    person_count: int = 0
    phone_detected: bool = False
    face_detected: bool = False
    head_direction: str = "CENTER"
    gaze_direction: str = "CENTER"
    look_away_seconds: int = 0
    eye_away_seconds: int = 0
    head_yaw: float = 0.0
    head_pitch: float = 0.0
    student_status: str = "Normal"
    score: float = config.SCORE_START
    alerts: list = field(default_factory=list)
    violations: list = field(default_factory=list)
    disturbances: list = field(default_factory=list)
    active_disturbances: list = field(default_factory=list)
    pending_incidents: list = field(default_factory=list)
    detection_modules: list = field(default_factory=list)
    threat_level: str = "CLEAR"
    violation_ready: dict = field(default_factory=dict)
    iot: dict = field(default_factory=dict)
    camera_ok: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)


def play_alert():
    if not config.ENABLE_SOUND_ALERT:
        return
    try:
        winsound.Beep(1200, 400)
    except Exception:
        pass


class ExamMonitor:
    """المحرك الرئيسي لجميع مهام المراقبة."""

    def __init__(self, state: MonitorState, use_camera: bool = True):
        self.state = state
        self.running = False
        self.use_camera = use_camera

        print("[System] Initializing cheating detection engine...")
        self.detector = CheatingDetector()

        self.logger = ViolationLogger()
        self.scorer = ScoreManager()
        self.iot = IoTController()
        self.incidents = IncidentManager(logger=self.logger, scorer=self.scorer)

        self.camera = CameraStream()
        self._last_frame = None
        self._last_trigger: dict[str, float] = {}

        buffer_size = config.VIDEO_BUFFER_SECONDS * config.VIDEO_FPS
        self.frame_buffer: deque = deque(maxlen=buffer_size)
        self._frame_count = 0
        self._det_queue: queue.Queue = queue.Queue(maxsize=1)
        self._det_thread: threading.Thread | None = None

    def _push_live_frame(self, frame):
        jpeg = self._encode_dashboard_frame(frame)
        with self.state.lock:
            self.state.frame_jpeg = jpeg
            self.state.camera_ok = True

    def _detection_worker(self):
        while True:
            try:
                frame = self._det_queue.get(timeout=0.5)
            except queue.Empty:
                if not self.running:
                    continue
                continue
            if frame is None:
                break
            self._process_detection(frame)

    def _process_detection(self, frame):
        self._frame_count += 1
        result = self.detector.process(
            frame, self._frame_count, self.scorer.get_score(),
        )
        self._handle_violations(frame, result)
        self._update_stats(result, frame)

    def _handle_violations(self, frame, result):
        alerts = {
            "phone": "PHONE DETECTED",
            "look_away": "HEAD TURN ALERT",
            "eye_cheating": "EYE CHEATING ALERT",
            "multiple_persons": f"EXTRA PERSON ({result.person_count})",
        }
        for vtype, ready in result.violation_ready.items():
            if ready and self._can_trigger(vtype):
                self._record_violation(frame, vtype, alerts[vtype])

    def _encode_dashboard_frame(self, frame):
        h, w = frame.shape[:2]
        if w > config.DASHBOARD_WIDTH:
            scale = config.DASHBOARD_WIDTH / w
            frame = cv2.resize(frame, (config.DASHBOARD_WIDTH, int(h * scale)))
        _, jpeg = cv2.imencode(
            ".jpg", frame,
            [cv2.IMWRITE_JPEG_QUALITY, config.DASHBOARD_JPEG_QUALITY],
        )
        return jpeg.tobytes()

    def _enqueue_detection(self, frame):
        try:
            self._det_queue.put_nowait(frame)
        except queue.Full:
            try:
                self._det_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._det_queue.put_nowait(frame)
            except queue.Full:
                pass

    def _can_trigger(self, vtype: str) -> bool:
        last = self._last_trigger.get(vtype, 0)
        return time.time() - last >= config.VIOLATION_COOLDOWN_SEC

    def _mark_triggered(self, vtype: str):
        self._last_trigger[vtype] = time.time()

    def _record_violation(self, frame, vtype: str, alert_msg: str):
        if not self._can_trigger(vtype):
            return None

        projected = self.scorer.preview_violation(vtype)
        play_alert()
        self._mark_triggered(vtype)
        self.logger.log_disturbance(vtype, alert_msg)

        if vtype in ("phone", "multiple_persons"):
            self.iot.alert_mode()

        if config.REQUIRE_INCIDENT_APPROVAL:
            self.incidents.submit_for_approval(
                violation_type=vtype,
                alert_message=alert_msg,
                frame=frame,
                frame_buffer=list(self.frame_buffer),
                score=projected,
                head_angles=self.detector.last_head_angles,
                face_crop=self.detector.last_face_crop,
            )
            return {"pending": True}

        score = self.scorer.apply_violation(vtype)
        paths = self.logger.save_violation(
            frame, list(self.frame_buffer), vtype, score
        )
        self._add_alert(alert_msg, paths["image"], score)
        return paths

    def _update_stats(self, result, frame):
        self._last_frame = frame.copy()
        overlay = self._encode_dashboard_frame(frame)
        with self.state.lock:
            self.state.overlay_jpeg = overlay
            self.state.person_count = result.person_count
            self.state.phone_detected = result.phone_detected
            self.state.face_detected = result.face_detected
            self.state.head_direction = result.head_direction
            self.state.gaze_direction = result.gaze_direction
            self.state.look_away_seconds = result.look_away_seconds
            self.state.eye_away_seconds = result.eye_away_seconds
            self.state.head_yaw = result.head_yaw
            self.state.head_pitch = result.head_pitch
            self.state.student_status = result.student_status
            self.state.score = self.scorer.get_score()
            self.state.iot = self.iot.get_status()
            self.state.active_disturbances = result.active_disturbances
            self.state.detection_modules = result.modules
            self.state.threat_level = result.threat_level
            self.state.violation_ready = result.violation_ready
            self.state.pending_incidents = self.incidents.get_pending()
            self.state.disturbances = self.logger.get_disturbances(30)
            self.state.violations = self.get_violation_log()

    def _process_frame(self, frame):
        """OpenCV preview with full cheat-detection overlays."""
        self.frame_buffer.append(frame.copy())
        self._frame_count += 1
        result = self.detector.process(frame, self._frame_count, self.scorer.get_score())
        self._handle_violations(frame, result)
        self._update_stats(result, frame)
        return frame

    def _english_label(self, violation_type: str, label: str = "") -> str:
        if violation_type in config.VIOLATION_LABELS:
            return config.VIOLATION_LABELS[violation_type]
        ar_map = {
            "استخدام الهاتف": "Mobile Phone Usage",
            "الالتفات بعيدًا": "Head Turn Away",
            "نظر مشبوه": "Suspicious Eye Movement",
            "شخص إضافي": "Unauthorized Extra Person",
        }
        return ar_map.get(label, label or violation_type)

    def get_violation_log(self):
        items = []
        for p in self.incidents.get_pending():
            vtype = p.get("violation_type", "")
            items.append({
                "timestamp": p.get("timestamp", ""),
                "status": "pending",
                "label": self._english_label(vtype, p.get("label", "")),
                "violation_type": vtype,
                "score": p.get("score", ""),
                "id": p.get("id", ""),
            })
        for v in self.logger.get_all_violations():
            vtype = v.get("violation_type", "")
            v["label"] = self._english_label(vtype, v.get("label", ""))
            items.append(v)
        return items

    def _add_alert(self, message: str, filepath: str, score: float):
        entry = {
            "time": time.strftime("%H:%M:%S"),
            "message": message,
            "file": filepath,
            "score": score,
        }
        with self.state.lock:
            self.state.alerts.insert(0, entry)
            self.state.alerts = self.state.alerts[:50]
            self.state.violations = self.logger.get_all_violations()

    def run_loop(self, show_window: bool = True):
        self.running = True
        if self._det_thread is None or not self._det_thread.is_alive():
            self._det_thread = threading.Thread(
                target=self._detection_worker, daemon=True,
            )
            self._det_thread.start()
        if show_window:
            print("[System] Monitoring started. Press ESC in preview window to stop.")
        else:
            print("[System] Monitoring started (headless mode).")

        while self.running:
            ret, frame = self.camera.read()
            if not ret:
                with self.state.lock:
                    self.state.camera_ok = False
                time.sleep(0.5)
                continue

            self.frame_buffer.append(frame.copy())
            self._push_live_frame(frame)
            self._enqueue_detection(frame.copy())

            if show_window:
                display = self._last_frame if self._last_frame is not None else frame
                cv2.imshow("Smart Exam Monitor", display)
                if cv2.waitKey(1) & 0xFF == 27:
                    self.running = False

        try:
            self._det_queue.put_nowait(None)
        except queue.Full:
            pass

        self.camera.release()
        if show_window:
            cv2.destroyAllWindows()
        print("[System] Monitoring stopped.")

    def stop(self):
        self.running = False


# ── Flask Dashboard ────────────────────────────────────────────────────────
app = Flask(__name__, template_folder="templates")
monitor: ExamMonitor | None = None
shared_state = MonitorState()


@app.after_request
def _no_cache(response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    return response


@app.route("/")
def index():
    return render_template(
        "index.html",
        camera_model=config.CAMERA_MODEL,
        dashboard_version=config.DASHBOARD_VERSION,
        default_ai_feed=config.DASHBOARD_DEFAULT_AI_FEED,
    )


@app.route("/video_feed")
def video_feed():
    def generate():
        while True:
            with shared_state.lock:
                frame = shared_state.frame_jpeg
            if frame:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                )
            time.sleep(0.003)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/video_feed/ai")
def video_feed_ai():
    """AI-annotated stream from cheating detection engine."""
    def generate():
        while True:
            with shared_state.lock:
                frame = shared_state.overlay_jpeg or shared_state.frame_jpeg
            if frame:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                )
            time.sleep(0.033)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/network")
def api_network():
    ip = get_local_ip()
    port = config.FLASK_PORT
    return jsonify({
        "local_ip": ip,
        "port": port,
        "mobile_url": f"http://{ip}:{port}",
        "laptop_url": f"http://127.0.0.1:{port}",
        "camera_model": config.CAMERA_MODEL,
        "dashboard_version": config.DASHBOARD_VERSION,
    })


@app.route("/api/status")
def api_status():
    with shared_state.lock:
        return jsonify({
            "person_count": shared_state.person_count,
            "phone_detected": shared_state.phone_detected,
            "face_detected": shared_state.face_detected,
            "head_direction": shared_state.head_direction,
            "gaze_direction": shared_state.gaze_direction,
            "look_away_seconds": shared_state.look_away_seconds,
            "eye_away_seconds": shared_state.eye_away_seconds,
            "head_yaw": shared_state.head_yaw,
            "head_pitch": shared_state.head_pitch,
            "student_status": shared_state.student_status,
            "score": shared_state.score,
            "camera_ok": shared_state.camera_ok,
            "iot": shared_state.iot,
            "camera_model": config.CAMERA_MODEL,
            "dashboard_version": config.DASHBOARD_VERSION,
            "mobile_url": f"http://{get_local_ip()}:{config.FLASK_PORT}",
            "alerts": shared_state.alerts[:20],
            "active_disturbances": shared_state.active_disturbances,
            "pending_incidents": shared_state.pending_incidents,
            "disturbances": shared_state.disturbances,
            "threat_level": shared_state.threat_level,
            "detection_modules": shared_state.detection_modules,
            "violation_ready": shared_state.violation_ready,
            "detection_engine": "CheatingDetector v1",
            "thresholds": {
                "head_yaw": config.HEAD_YAW_THRESHOLD,
                "look_away_sec": config.LOOK_AWAY_SECONDS,
                "eye_away_sec": config.EYE_AWAY_SECONDS,
                "cooldown_sec": config.VIOLATION_COOLDOWN_SEC,
            },
        })


@app.route("/api/detection")
def api_detection():
    with shared_state.lock:
        return jsonify({
            "threat_level": shared_state.threat_level,
            "student_status": shared_state.student_status,
            "modules": shared_state.detection_modules,
            "violation_ready": shared_state.violation_ready,
            "active_disturbances": shared_state.active_disturbances,
            "person_count": shared_state.person_count,
            "phone_detected": shared_state.phone_detected,
            "face_detected": shared_state.face_detected,
            "head_direction": shared_state.head_direction,
            "gaze_direction": shared_state.gaze_direction,
            "look_away_seconds": shared_state.look_away_seconds,
            "eye_away_seconds": shared_state.eye_away_seconds,
            "head_yaw": shared_state.head_yaw,
            "head_pitch": shared_state.head_pitch,
            "engine": "CheatingDetector",
            "models": {
                "yolo": config.YOLO_MODEL,
                "face": config.FACE_MODEL,
            },
        })


@app.route("/api/violations")
def api_violations():
    if monitor:
        return jsonify(monitor.get_violation_log())
    with shared_state.lock:
        return jsonify(shared_state.violations)


@app.route("/api/iot/<device>", methods=["POST"])
def api_iot(device):
    if monitor is None:
        return jsonify({"error": "Monitor not running"}), 503

    data = request.get_json(silent=True) or {}
    if device == "light":
        result = monitor.iot.set_light(data.get("on", True))
    elif device == "door":
        result = monitor.iot.set_door(data.get("locked", True))
    elif device == "window":
        result = monitor.iot.set_window(data.get("closed", True))
    else:
        return jsonify({"error": "Unknown device"}), 404

    with shared_state.lock:
        shared_state.iot = monitor.iot.get_status()
    return jsonify(result)


@app.route("/api/incidents/pending")
def api_pending_incidents():
    if monitor is None:
        return jsonify([])
    return jsonify(monitor.incidents.get_pending())


@app.route("/api/incidents/<incident_id>/approve", methods=["POST"])
def api_approve_incident(incident_id):
    if monitor is None:
        return jsonify({"error": "Monitor not running"}), 503
    inc = monitor.incidents._find(incident_id)
    if not inc:
        return jsonify({"error": "Not found"}), 404
    monitor.scorer.apply_violation(inc["violation_type"])
    result = monitor.incidents.approve(incident_id, reviewer="Proctor")
    return jsonify(result or {"error": "Not found"})


@app.route("/api/incidents/<incident_id>/reject", methods=["POST"])
def api_reject_incident(incident_id):
    if monitor is None:
        return jsonify({"error": "Monitor not running"}), 503
    result = monitor.incidents.reject(incident_id)
    return jsonify(result or {"error": "Not found"})


@app.route("/api/score/reset", methods=["POST"])
def api_reset_score():
    if monitor:
        monitor.scorer.reset()
        with shared_state.lock:
            shared_state.score = monitor.scorer.get_score()
    return jsonify({"score": shared_state.score})


@app.route("/api/open-folder", methods=["POST"])
def api_open_folder():
    """Open violations data folder in Windows Explorer (server PC only)."""
    data = request.get_json(silent=True) or {}
    kind = data.get("kind", "data")
    folders = {
        "data": config.DATA_DIR,
        "evidence": config.EVIDENCE_DIR,
        "incidents": config.INCIDENTS_DIR,
    }
    path = os.path.abspath(folders.get(kind, config.DATA_DIR))
    os.makedirs(path, exist_ok=True)
    try:
        if sys.platform == "win32":
            os.startfile(path)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
        return jsonify({"ok": True, "path": path, "kind": kind})
    except Exception as exc:
        return jsonify({"ok": False, "path": path, "error": str(exc)}), 500


def start_monitor_thread(show_window: bool = True):
    global monitor
    monitor = ExamMonitor(shared_state, use_camera=True)
    t = threading.Thread(
        target=monitor.run_loop,
        kwargs={"show_window": show_window},
        daemon=True,
    )
    t.start()
    return t


def main():
    parser = argparse.ArgumentParser(description="Smart Exam Monitoring System")
    parser.add_argument("--dashboard-only", action="store_true", help="Flask only, no OpenCV window")
    parser.add_argument("--no-dashboard", action="store_true", help="OpenCV window only, no Flask")
    parser.add_argument("--port", type=int, default=config.FLASK_PORT)
    args = parser.parse_args()

    if not args.no_dashboard:
        start_monitor_thread(show_window=not args.dashboard_only)
        print(f"[Dashboard] http://localhost:{args.port}")
        app.run(host=config.FLASK_HOST, port=args.port, threaded=True, use_reloader=False)
    else:
        mon = ExamMonitor(shared_state)
        mon.run_loop()


if __name__ == "__main__":
    main()
