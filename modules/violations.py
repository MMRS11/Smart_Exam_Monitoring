"""Live disturbance log + filed violations."""

import csv
import os
import threading
from datetime import datetime

import cv2

import config


class ViolationLogger:
    def __init__(self):
        os.makedirs(config.EVIDENCE_DIR, exist_ok=True)
        os.makedirs(config.DATA_DIR, exist_ok=True)
        self._lock = threading.Lock()
        self._init_logs()

    def _init_logs(self):
        for path, headers in (
            (config.VIOLATIONS_LOG, [
                "timestamp", "status", "violation_type", "label",
                "image_file", "video_file", "score",
            ]),
            (config.DISTURBANCE_LOG, [
                "timestamp", "violation_type", "label", "detail",
            ]),
        ):
            if not os.path.exists(path):
                with open(path, "w", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(headers)

    def log_disturbance(self, violation_type: str, detail: str):
        label = config.VIOLATION_LABELS.get(violation_type, violation_type)
        with self._lock:
            with open(config.DISTURBANCE_LOG, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    violation_type, label, detail,
                ])

    def _evidence_folder(self) -> str:
        folder = os.path.join(config.EVIDENCE_DIR, datetime.now().strftime("%Y-%m-%d"))
        os.makedirs(folder, exist_ok=True)
        return folder

    def _write_log(self, violation_type, image_file, video_file, score, status="filed"):
        label = config.VIOLATION_LABELS.get(violation_type, violation_type)
        with self._lock:
            with open(config.VIOLATIONS_LOG, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    status, violation_type, label,
                    image_file, video_file, f"{score:.1f}",
                ])

    def save_violation(self, frame, frames_buffer, violation_type, score):
        folder = self._evidence_folder()
        stamp = datetime.now().strftime("%H%M%S")
        image_path = os.path.join(folder, f"{violation_type}_{stamp}.jpg")
        cv2.imwrite(image_path, frame)
        video_path = ""
        if frames_buffer:
            video_path = os.path.join(folder, f"{violation_type}_{stamp}.mp4")
            h, w = frames_buffer[0].shape[:2]
            writer = cv2.VideoWriter(
                video_path, cv2.VideoWriter_fourcc(*"mp4v"),
                config.VIDEO_FPS, (w, h),
            )
            for f in frames_buffer:
                writer.write(f)
            writer.release()
        self._write_log(violation_type, image_path, video_path, score, "filed")
        return {"image": image_path, "video": video_path}

    def _clean_row(self, row: dict) -> dict:
        """Drop CSV overflow keys (None) so JSON serialization works."""
        return {str(k): ("" if v is None else v) for k, v in row.items() if k is not None}

    def get_all_violations(self):
        rows = []
        if os.path.exists(config.VIOLATIONS_LOG):
            with open(config.VIOLATIONS_LOG, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    row = self._clean_row(row)
                    vtype = row.get("violation_type") or row.get("status") or ""
                    label = row.get("label") or row.get("filename") or vtype
                    if vtype in config.VIOLATION_LABELS:
                        label = config.VIOLATION_LABELS[vtype]
                    elif label in (
                        "استخدام الهاتف", "الالتفات بعيدًا",
                        "نظر مشبوه", "شخص إضافي",
                    ):
                        ar_map = {
                            "استخدام الهاتف": "Mobile Phone Usage",
                            "الالتفات بعيدًا": "Head Turn Away",
                            "نظر مشبوه": "Suspicious Eye Movement",
                            "شخص إضافي": "Unauthorized Extra Person",
                        }
                        label = ar_map.get(label, label)
                    status = row.get("status", "filed")
                    if status == vtype or status not in ("filed", "pending", "approved"):
                        status = "filed"
                    rows.append({
                        "timestamp": row.get("timestamp", ""),
                        "status": status,
                        "violation_type": vtype,
                        "label": label,
                        "score": row.get("score", ""),
                    })
        return list(reversed(rows))

    def get_disturbances(self, limit=50):
        rows = []
        if os.path.exists(config.DISTURBANCE_LOG):
            with open(config.DISTURBANCE_LOG, "r", encoding="utf-8") as f:
                rows = [self._clean_row(r) for r in csv.DictReader(f)]
        return list(reversed(rows[-limit:]))
