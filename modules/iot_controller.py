"""التحكم في أجهزة IoT — إضاءة، باب، شباك."""

import threading

try:
    import requests
except ImportError:
    requests = None

import config


class IoTController:
    """يتحكم في الأجهزة الذكية. يدعم HTTP API أو وضع المحاكاة."""

    def __init__(self):
        self._lock = threading.Lock()
        self.light_on = True
        self.door_locked = True
        self.window_closed = True

    def _send(self, url: str, payload: dict) -> bool:
        if not url or requests is None:
            return False
        try:
            requests.post(url, json=payload, timeout=3)
            return True
        except Exception:
            return False

    def set_light(self, on: bool) -> dict:
        with self._lock:
            self.light_on = on
            sent = self._send(config.IOT_LIGHT_URL, {"state": "on" if on else "off"})
            return {"light": self.light_on, "remote": sent}

    def set_door(self, locked: bool) -> dict:
        with self._lock:
            self.door_locked = locked
            sent = self._send(
                config.IOT_DOOR_URL,
                {"state": "locked" if locked else "unlocked"},
            )
            return {"door_locked": self.door_locked, "remote": sent}

    def set_window(self, closed: bool) -> dict:
        with self._lock:
            self.window_closed = closed
            sent = self._send(
                config.IOT_WINDOW_URL,
                {"state": "closed" if closed else "open"},
            )
            return {"window_closed": self.window_closed, "remote": sent}

    def get_status(self) -> dict:
        with self._lock:
            return {
                "light": self.light_on,
                "door_locked": self.door_locked,
                "window_closed": self.window_closed,
            }

    def alert_mode(self):
        """تفعيل وضع التنبيه عند مخالفة خطيرة."""
        self.set_light(True)
        self.set_door(True)
