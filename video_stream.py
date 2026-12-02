# backend/video_stream.py
import cv2, time, threading, queue, sys
from typing import Optional
import numpy as np


class VideoStream:
    """
    Ultra-stable threaded video reader for GreenLight AI.
    - Supports USB cams, IP cams, video files.
    - Auto-reconnect for RTSP/IP streams.
    - Frame buffer protection (no lag).
    - FPS tracking.
    """

    def __init__(self, src=0, width=None, height=None,
                 buffer_size=2, auto_reconnect=True):

        self.src = src
        self.width = width
        self.height = height
        self.buffer_size = max(1, int(buffer_size))
        self.auto_reconnect = bool(auto_reconnect)

        self._cap = None
        self._frame_q = queue.Queue(maxsize=self.buffer_size)
        self._stopped = False
        self._lock = threading.Lock()

        self._last_open_attempt = 0
        self._open_backoff = 2.0

        self.fps = 0.0
        self._fps_ts = time.time()
        self._fps_counter = 0

        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()


    # ------------------------------------------------------------
    # Internal: Open the video source safely
    # ------------------------------------------------------------
    def _open(self):
        with self._lock:
            try:
                # Handle int camera index
                if isinstance(self.src, int) or (isinstance(self.src, str) and self.src.isdigit()):
                    src = int(self.src)
                    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
                    self._cap = cv2.VideoCapture(src, backend)

                # Handle string path / URL
                else:
                    try:
                        self._cap = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG)
                    except Exception:
                        self._cap = cv2.VideoCapture(self.src)

                if not self._cap or not self._cap.isOpened():
                    return False

                # Set resolution if requested
                if self.width: self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.width))
                if self.height: self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.height))

                # Reduce camera buffer
                try:
                    self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass

                return True

            except Exception:
                return False


    # ------------------------------------------------------------
    # Internal: Threaded reader loop
    # ------------------------------------------------------------
    def _reader_loop(self):
        while not self._stopped:

            # If camera is not open → try to open it
            if self._cap is None or not self._cap.isOpened():
                now = time.time()
                if now - self._last_open_attempt < self._open_backoff:
                    time.sleep(0.2)
                    continue

                self._last_open_attempt = now
                if not self._open():
                    time.sleep(self._open_backoff)
                    continue

            # Try reading a frame
            try:
                ret, frame = self._cap.read()
            except Exception:
                ret, frame = False, None

            # Lost connection OR corrupt frame
            if not ret or frame is None or frame.size == 0:
                with self._lock:
                    try:
                        if self._cap:
                            self._cap.release()
                            self._cap = None
                    except Exception:
                        pass

                # Reconnect only for IP cams
                if isinstance(self.src, str) and self.auto_reconnect:
                    time.sleep(self._open_backoff)
                    continue

                time.sleep(0.05)
                continue

            # Update FPS calculations
            self._fps_counter += 1
            if time.time() - self._fps_ts >= 1.0:
                self.fps = self._fps_counter
                self._fps_counter = 0
                self._fps_ts = time.time()

            # Queue: always keep the newest frame
            if self._frame_q.full():
                try:
                    self._frame_q.get_nowait()
                except Exception:
                    pass

            try:
                self._frame_q.put_nowait(frame)
            except Exception:
                pass

            time.sleep(0.001)


    # ------------------------------------------------------------
    # Public: Get latest frame
    # ------------------------------------------------------------
    def read(self, timeout: float = 0.5) -> Optional[np.ndarray]:
        try:
            return self._frame_q.get(timeout=timeout)
        except Exception:
            return None

    def get_frame(self):
        return self.read()


    # ------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------
    def stop(self):
        self._stopped = True

        try:
            self._thread.join(timeout=1.0)
        except Exception:
            pass

        with self._lock:
            try:
                if self._cap:
                    self._cap.release()
            except Exception:
                pass

        self._cap = None
