"""Tapo C500 RTSP stream."""

import time

import cv2

import config


class CameraStream:
    """Tapo C500 — tries multiple RTSP paths automatically."""

    def __init__(self, url: str | None = None, fallback: int | None = None):
        self.urls = [url] if url else list(config.CAMERA_RTSP_URLS)
        self.url = self.urls[0]
        self.fallback = fallback if fallback is not None else config.CAMERA_FALLBACK
        self.cap = None
        self.using_fallback = False
        self._open()

    def _configure(self, cap):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, config.RTSP_BUFFER_SIZE)
        if config.RTSP_FRAME_WIDTH:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.RTSP_FRAME_WIDTH)
        if config.RTSP_FRAME_HEIGHT:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.RTSP_FRAME_HEIGHT)

    def _try_url(self, url: str) -> bool:
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        self._configure(cap)
        if not cap.isOpened():
            cap.release()
            return False
        ret, frame = cap.read()
        if not ret or frame is None:
            cap.release()
            return False
        if self.cap:
            self.cap.release()
        self.cap = cap
        self.url = url
        self.using_fallback = False
        print(f"[Camera] {config.CAMERA_MODEL} connected — {url}")
        return True

    def _open(self):
        if self.cap:
            self.cap.release()

        for url in self.urls:
            if self._try_url(url):
                return

        if self.fallback is not None and config.USE_WEBCAM_FALLBACK:
            print(f"[Camera] Tapo C500 RTSP failed — trying webcam {self.fallback}")
            self.cap = cv2.VideoCapture(self.fallback)
            self._configure(self.cap)
            self.using_fallback = True
            if self.cap.isOpened():
                print("[Camera] Webcam fallback active")
        else:
            print("[Camera] ERROR: Tapo C500 not reachable. Check RTSP in Tapo app.")
            self.cap = cv2.VideoCapture(self.urls[0], cv2.CAP_FFMPEG)

    def read(self):
        if self.cap is None or not self.cap.isOpened():
            self._open()
            return False, None

        ret, frame = self.cap.read()
        if not ret or frame is None:
            self.cap.release()
            time.sleep(0.3)
            self._open()
            return False, None

        if config.PROCESS_WIDTH and frame.shape[1] > config.PROCESS_WIDTH:
            scale = config.PROCESS_WIDTH / frame.shape[1]
            h = int(frame.shape[0] * scale)
            frame = cv2.resize(frame, (config.PROCESS_WIDTH, h))

        return True, frame

    def release(self):
        if self.cap:
            self.cap.release()
            self.cap = None
