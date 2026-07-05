"""Cheating incident — single approval, police-style report, save only on approve."""

import base64
import json
import os
import queue
import shutil
import threading
import uuid
from datetime import datetime

import cv2

import config
from modules.student_registry import StudentRegistry

VIOLATION_LABELS_EN = {
    "phone": "Mobile Phone Usage",
    "look_away": "Head Turn Away",
    "eye_cheating": "Suspicious Eye Movement",
    "multiple_persons": "Multiple Persons in Room",
}


class IncidentManager:
    def __init__(self, logger=None, scorer=None):
        self.logger = logger
        self.scorer = scorer
        self.students = StudentRegistry()
        self.pending_queue: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._pending_ids: set[str] = set()
        self._history: list[dict] = []
        os.makedirs(config.INCIDENTS_DIR, exist_ok=True)

    def build_violation_evidence(self, frame, frame_buffer, violation_type: str) -> list:
        """Only consecutive frames at the confirmed cheating moment — not earlier snapshots."""
        count = config.INCIDENT_SNAPSHOT_COUNT
        label = VIOLATION_LABELS_EN.get(violation_type, violation_type)
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]

        prior = list(frame_buffer)[-(count - 1):] if frame_buffer else []
        raw_frames = prior + [frame.copy()]
        raw_frames = raw_frames[-count:]

        annotated = []
        total = len(raw_frames)
        for i, fr in enumerate(raw_frames):
            is_peak = i == total - 1
            annotated.append(_annotate_frame(fr, label, ts, i + 1, total, is_peak))
        return annotated

    def submit_for_approval(
        self,
        violation_type: str,
        alert_message: str,
        frame,
        frame_buffer: list,
        score: float,
        head_angles: dict | None = None,
        face_crop=None,
    ) -> str:
        incident_id = str(uuid.uuid4())[:8].upper()
        student = self.students.get_active_student()
        label = VIOLATION_LABELS_EN.get(violation_type, violation_message_en(alert_message))
        evidence_frames = self.build_violation_evidence(frame, frame_buffer, violation_type)

        incident = {
            "id": incident_id,
            "status": "pending",
            "violation_type": violation_type,
            "label": label,
            "alert_message": alert_message,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "score": score,
            "student": student,
            "head_angles": head_angles or {},
            "evidence_frames": evidence_frames,
            "face_crop": face_crop.copy() if face_crop is not None and face_crop.size > 0 else None,
            "evidence_paths": [],
            "summary_bullets": self._build_bullets(
                student, label, alert_message, head_angles or {}, score, len(evidence_frames)
            ),
        }

        with self._lock:
            self._pending_ids.add(incident_id)
            self._history.insert(0, incident)

        self.pending_queue.put(incident)
        return incident_id

    def _build_bullets(self, student, label, alert, angles, score, n_photos) -> list[str]:
        return [
            f"Violation: {label}",
            f"Student: {student.get('name')} | Seat {student.get('seat_number')} | ID {student.get('student_id')}",
            f"Exam: {student.get('exam_name')} | Room: {student.get('room')}",
            f"Alert: {alert}",
            f"Head Yaw: {angles.get('yaw', 'N/A')}° | Pitch: {angles.get('pitch', 'N/A')}° | Dir: {angles.get('direction', 'N/A')}",
            f"Score after approval: {score:.0f}%",
            f"Cheating-moment photos: {n_photos} (frames at violation time only)",
        ]

    def approve(self, incident_id: str, reviewer: str = "Proctor") -> dict | None:
        incident = self._find(incident_id)
        if not incident or incident["status"] != "pending":
            return None

        folder = os.path.join(
            config.INCIDENTS_DIR,
            datetime.now().strftime("%Y-%m-%d"),
            incident_id,
        )
        os.makedirs(folder, exist_ok=True)

        paths = []
        for i, fr in enumerate(incident.get("evidence_frames", [])):
            p = os.path.join(folder, f"cheating_moment_{i + 1:02d}.jpg")
            cv2.imwrite(p, fr)
            paths.append(p)

        if incident.get("face_crop") is not None:
            fp = os.path.join(folder, "student_at_violation.jpg")
            cv2.imwrite(fp, incident["face_crop"])
            paths.insert(0, fp)

        incident["evidence_paths"] = paths
        incident["reviewer"] = reviewer
        incident["approved_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        score = self.scorer.get_score() if self.scorer else incident["score"]
        report_path = self._generate_police_report(incident, score)

        if self.logger and paths:
            main = paths[-1]
            import numpy as np
            frame = cv2.imread(main)
            if frame is not None:
                self.logger.save_violation(
                    frame, incident.get("evidence_frames", []),
                    incident["violation_type"], score,
                )

        incident["status"] = "approved"
        incident["report_path"] = report_path
        incident.pop("evidence_frames", None)
        incident.pop("face_crop", None)

        with self._lock:
            self._pending_ids.discard(incident_id)

        return {"incident": incident, "report_path": report_path}

    def reject(self, incident_id: str) -> dict | None:
        """Reject = discard everything. No file saved."""
        incident = self._find(incident_id)
        if not incident:
            return None

        incident["status"] = "rejected"
        incident.pop("evidence_frames", None)
        incident.pop("face_crop", None)
        incident["evidence_paths"] = []

        pending_dir = os.path.join(config.INCIDENTS_DIR, "pending", incident_id)
        if os.path.isdir(pending_dir):
            shutil.rmtree(pending_dir, ignore_errors=True)

        with self._lock:
            self._pending_ids.discard(incident_id)

        return incident

    def _find(self, incident_id: str) -> dict | None:
        with self._lock:
            for inc in self._history:
                if inc["id"] == incident_id:
                    return inc
        return None

    def has_pending(self, violation_type: str) -> bool:
        return False  # never block — keep detecting all disturbances

    def get_pending(self) -> list[dict]:
        with self._lock:
            out = []
            for i in self._history:
                if i["status"] != "pending":
                    continue
                safe = {k: v for k, v in i.items() if k not in ("evidence_frames", "face_crop")}
                out.append(safe)
            return out

    def _generate_police_report(self, incident: dict, score: float) -> str:
        student = incident["student"]
        angles = incident.get("head_angles") or {}
        report_no = f"SEM-{incident['id']}-{datetime.now().strftime('%Y%m%d')}"

        evidence_html = ""
        for i, path in enumerate(incident.get("evidence_paths", [])):
            if "student_at" in os.path.basename(path):
                continue
            if os.path.exists(path):
                b64 = _img_to_b64(path)
                evidence_html += f"""
                <div class="photo">
                  <img src="data:image/jpeg;base64,{b64}">
                  <p>Cheating Moment #{i + 1}</p>
                </div>"""

        student_photo = ""
        for path in incident.get("evidence_paths", []):
            if "student_at" in os.path.basename(path) and os.path.exists(path):
                student_photo = f'<img class="mugshot" src="data:image/jpeg;base64,{_img_to_b64(path)}">'
                break
        if not student_photo and student.get("photo") and os.path.exists(student["photo"]):
            student_photo = f'<img class="mugshot" src="data:image/jpeg;base64,{_img_to_b64(student["photo"])}">'

        bullets = "".join(f"<li>{b}</li>" for b in incident.get("summary_bullets", []))
        reviewer = incident.get("reviewer", "Proctor")
        approved_at = incident.get("approved_at", incident["timestamp"])

        html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">
<title>Police Report {report_no}</title>
<style>
body {{ font-family: 'Times New Roman', serif; background:#e8e8e8; margin:0; padding:20px; }}
.paper {{ max-width:820px; margin:0 auto; background:#fff; border:2px solid #111;
          box-shadow:0 2px 12px rgba(0,0,0,.15); padding:40px 48px; }}
.stamp {{ text-align:center; border:3px double #1a1a1a; padding:12px; margin-bottom:24px; }}
.stamp h1 {{ margin:0; font-size:1.35rem; letter-spacing:2px; text-transform:uppercase; }}
.stamp p {{ margin:4px 0 0; font-size:.85rem; }}
.meta {{ display:grid; grid-template-columns:1fr 1fr; gap:8px 24px; margin-bottom:20px; font-size:.95rem; }}
.meta div {{ border-bottom:1px solid #ccc; padding:4px 0; }}
.meta span {{ font-weight:bold; }}
.section {{ margin:20px 0; }}
.section h2 {{ font-size:1rem; text-transform:uppercase; border-bottom:2px solid #111;
               padding-bottom:4px; margin-bottom:10px; }}
.grid {{ display:grid; grid-template-columns:140px 1fr; gap:16px; }}
.mugshot {{ width:130px; height:150px; object-fit:cover; border:2px solid #111; }}
table {{ width:100%; border-collapse:collapse; }}
td {{ padding:6px 10px; border:1px solid #ccc; }}
td:first-child {{ background:#f5f5f5; font-weight:bold; width:160px; }}
ul {{ margin:8px 0; padding-left:22px; }}
.photos {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(140px,1fr)); gap:10px; }}
.photo img {{ width:100%; border:2px solid #333; }}
.photo p {{ text-align:center; font-size:.8rem; margin:4px 0; }}
.signature {{ margin-top:32px; border-top:2px solid #111; padding-top:16px; }}
.sig-line {{ border-bottom:1px solid #111; width:280px; margin-top:28px; padding-bottom:4px; }}
.footer {{ margin-top:24px; font-size:.8rem; color:#555; text-align:center; }}
</style></head><body>
<div class="paper">
  <div class="stamp">
    <h1>Exam Security Incident Report</h1>
    <p>Smart Exam Monitoring Unit — Official Record</p>
  </div>
  <div class="meta">
    <div><span>Report No:</span> {report_no}</div>
    <div><span>Status:</span> FILED / APPROVED</div>
    <div><span>Date & Time:</span> {incident['timestamp']}</div>
    <div><span>Incident ID:</span> {incident['id']}</div>
  </div>
  <div class="section">
    <h2>Subject Information</h2>
    <div class="grid">
      <div>{student_photo or '<div class="mugshot" style="background:#ddd"></div>'}</div>
      <table>
        <tr><td>Full Name</td><td>{student.get('name','N/A')}</td></tr>
        <tr><td>Student ID</td><td>{student.get('student_id','N/A')}</td></tr>
        <tr><td>Seat Number</td><td>{student.get('seat_number','N/A')}</td></tr>
        <tr><td>Exam</td><td>{student.get('exam_name','N/A')}</td></tr>
        <tr><td>Room</td><td>{student.get('room','N/A')}</td></tr>
      </table>
    </div>
  </div>
  <div class="section">
    <h2>Incident Summary</h2>
    <ul>{bullets}</ul>
    <table style="margin-top:12px">
      <tr><td>Violation Type</td><td>{incident.get('label','')}</td></tr>
      <tr><td>Head Yaw</td><td>{angles.get('yaw','N/A')}°</td></tr>
      <tr><td>Head Pitch</td><td>{angles.get('pitch','N/A')}°</td></tr>
      <tr><td>Score After Penalty</td><td>{score:.0f}%</td></tr>
    </table>
  </div>
  <div class="section">
    <h2>Physical Evidence — Cheating Moment Only</h2>
    <p style="font-size:.9rem;color:#444">Photos captured at the exact confirmed violation timestamp.</p>
    <div class="photos">{evidence_html}</div>
  </div>
  <div class="signature">
    <p><strong>Reviewer Approval</strong></p>
    <p>Signed and approved by: <strong>{reviewer}</strong></p>
    <p>Approval Date: {approved_at}</p>
    <div class="sig-line">{reviewer}</div>
    <p style="font-size:.85rem">Authorized Signature — Report filed upon approval</p>
  </div>
  <div class="footer">Generated by Smart Exam Monitoring System. This document is valid only when approved.</div>
</div></body></html>"""

        report_path = os.path.join(
            os.path.dirname(incident["evidence_paths"][0]) if incident.get("evidence_paths") else config.INCIDENTS_DIR,
            f"POLICE_REPORT_{report_no}.html",
        )
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(html)

        meta = report_path.replace(".html", ".json")
        safe = {k: v for k, v in incident.items() if k not in ("evidence_frames", "face_crop")}
        with open(meta, "w", encoding="utf-8") as f:
            json.dump(safe, f, indent=2, default=str)

        return report_path


def _annotate_frame(frame, label: str, ts: str, index: int, total: int, is_peak: bool):
    out = frame.copy()
    h, w = out.shape[:2]
    banner_h = 52
    color = (0, 0, 180) if is_peak else (0, 0, 120)
    cv2.rectangle(out, (0, 0), (w, banner_h), color, -1)
    tag = "VIOLATION PEAK" if is_peak else f"PRE-VIOLATION {index}/{total}"
    cv2.putText(out, f"{tag} | {label}", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(out, ts, (10, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 255), 1)
    if is_peak:
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), (0, 0, 255), 4)
    return out


def _img_to_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def violation_message_en(msg: str) -> str:
    mapping = {
        "PHONE DETECTED": "Mobile Phone Detected",
        "HEAD TURN ALERT": "Head Turn Cheating Alert",
        "EYE CHEATING ALERT": "Suspicious Eye Movement Alert",
    }
    for k, v in mapping.items():
        if k in msg:
            return v
    if "MULTIPLE PERSONS" in msg:
        return "Multiple Persons in Exam Room"
    return msg
