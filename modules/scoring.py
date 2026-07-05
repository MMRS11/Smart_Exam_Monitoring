"""Student behavior scoring."""

import threading

import config


class ScoreManager:
    VIOLATION_DEDUCTIONS = {
        "phone": config.DEDUCTION_PHONE,
        "look_away": config.DEDUCTION_LOOK_AWAY,
        "eye_cheating": config.DEDUCTION_EYE,
        "multiple_persons": config.DEDUCTION_MULTIPLE_PERSONS,
    }

    def __init__(self):
        self._lock = threading.Lock()
        self.score = float(config.SCORE_START)
        self.violation_counts = {k: 0 for k in self.VIOLATION_DEDUCTIONS}

    def preview_violation(self, violation_type: str) -> float:
        deduction = self.VIOLATION_DEDUCTIONS.get(violation_type, 0)
        with self._lock:
            return max(0.0, self.score - deduction)

    def apply_violation(self, violation_type: str) -> float:
        deduction = self.VIOLATION_DEDUCTIONS.get(violation_type, 0)
        with self._lock:
            self.violation_counts[violation_type] = (
                self.violation_counts.get(violation_type, 0) + 1
            )
            self.score = max(0.0, self.score - deduction)
            return self.score

    def get_score(self) -> float:
        with self._lock:
            return self.score

    def get_summary(self) -> dict:
        with self._lock:
            return {
                "score": self.score,
                "violations": dict(self.violation_counts),
            }

    def reset(self):
        with self._lock:
            self.score = float(config.SCORE_START)
            self.violation_counts = {k: 0 for k in self.VIOLATION_DEDUCTIONS}
