"""Student registry for incident reports."""

import json
import os

import config


class StudentRegistry:
    def __init__(self, path: str | None = None):
        self.path = path or config.STUDENTS_FILE
        self._data = {"active_student_id": "", "students": []}
        self._load()

    def _load(self):
        if not os.path.exists(self.path):
            return
        with open(self.path, "r", encoding="utf-8") as f:
            self._data = json.load(f)

    def get_active_student(self) -> dict:
        active_id = self._data.get("active_student_id", "")
        for student in self._data.get("students", []):
            if student.get("id") == active_id:
                return self._resolve_photo(student)
        students = self._data.get("students", [])
        if students:
            return self._resolve_photo(students[0])
        return {
            "id": "UNKNOWN",
            "name": "Unknown Student",
            "seat_number": "N/A",
            "student_id": "N/A",
            "exam_name": "Exam Session",
            "room": "N/A",
            "photo": "",
        }

    def _resolve_photo(self, student: dict) -> dict:
        photo = student.get("photo", "")
        if photo and not os.path.isabs(photo):
            photo = os.path.join(config.BASE_DIR, photo)
        out = dict(student)
        out["photo"] = photo if photo and os.path.exists(photo) else ""
        return out

    def list_students(self) -> list[dict]:
        return [self._resolve_photo(s) for s in self._data.get("students", [])]
