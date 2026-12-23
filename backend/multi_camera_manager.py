# backend/multi_camera_manager.py
import cv2
import threading
import time
import os
import numpy as np
from typing import Optional, Dict


class MultiCameraManager:
    """
    Threaded camera manager.

    Each camera slot stores:
      - capture: cv2.VideoCapture
      - thread: Thread
      - running: threading.Event
      - last_frame: numpy.ndarray (BGR)
      - last_frame_bytes: bytes (jpg)
      - source: original source string
      - is_file: bool (whether source is a file - used to loop)
      - lock: threading.Lock (protects last_frame access)
    """

    def __init__(self):
        self.cameras: Dict[str, Dict] = {}
        self._on_frame = None  # optional callback: fn(camera_id, frame_bytes)
        self._global_lock = threading.Lock()

    # -------------------------
    # Internal camera thread
    # -------------------------
    def _camera_loop(self, camera_id: str):
        slot = self.cameras.get(camera_id)
        if slot is None:
            return

        cap = slot.get("capture")
        source = slot.get("source")
        is_file = slot.get("is_file", False)
        lock = slot.get("lock")

        try:
            # If capture not opened, try to reopen once
            if cap is None or (not cap.isOpened()):
                cap = self._open_capture(source)
                slot["capture"] = cap
                if cap is None or (not cap.isOpened()):
                    print(f"[CameraManager] ERROR: Cannot open camera source: {source}")
                    slot["running"].clear()
                    return
        except Exception as e:
            print(f"[CameraManager] ERROR opening source {source}: {e}")
            slot["running"].clear()
            return

        print(f"[CameraManager] Camera '{camera_id}' streaming started from: {source}")

        # read loop
        try:
            while slot["running"].is_set():
                ret, frame = cap.read()

                # If read failed for file sources -> try looping
                if not ret:
                    if is_file:
                        # Reset to first frame
                        try:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            # small wait to let it reposition
                            time.sleep(0.01)
                            continue
                        except Exception:
                            # fallback: reopen capture
                            cap.release()
                            cap = self._open_capture(source)
                            slot["capture"] = cap
                            if cap is None or (not cap.isOpened()):
                                print(f"[CameraManager] ERROR: failed to reopen file: {source}")
                                slot["running"].clear()
                                break
                            continue
                    else:
                        # For live streams / webcams, short sleep then continue
                        time.sleep(0.03)
                        continue

                # store latest frame (BGR numpy)
                with lock:
                    slot["last_frame"] = frame.copy()
                    # encode to JPEG bytes (best-effort)
                    try:
                        ok, jpeg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                        if ok:
                            slot["last_frame_bytes"] = jpeg.tobytes()
                            # optional callback (non-blocking)
                            try:
                                if self._on_frame:
                                    # call but don't allow exceptions to stop loop
                                    try:
                                        self._on_frame(camera_id, slot["last_frame_bytes"])
                                    except Exception:
                                        pass
                            except Exception:
                                pass
                    except Exception:
                        slot["last_frame_bytes"] = None

                # sleep to limit CPU (approx ~30 FPS)
                time.sleep(0.03)

        except Exception as e:
            print(f"[CameraManager] Exception in camera loop '{camera_id}': {e}")

        finally:
            try:
                if cap is not None:
                    cap.release()
            except Exception:
                pass

            # ensure slot marked stopped
            slot["running"].clear()
            print(f"[CameraManager] Camera '{camera_id}' stopped.")

    # -------------------------
    # Helper to open capture
    # -------------------------
    def _open_capture(self, source: str) -> Optional[cv2.VideoCapture]:
        """
        Open cv2.VideoCapture for given source.
        source can be:
          - integer string "0" -> webcam index 0
          - integer 0
          - filepath "C:/path/to/file.mp4"
          - rtsp/http url
        """
        try:
            # handle numeric webcam indices
            if isinstance(source, (int,)) or (isinstance(source, str) and source.isdigit()):
                idx = int(source)
                cap = cv2.VideoCapture(idx)
                return cap

            # else treat as path or url
            cap = cv2.VideoCapture(source)
            return cap
        except Exception:
            return None

    # -------------------------
    # Public API
    # -------------------------
    def add_camera(self, camera_id: str, source: str) -> bool:
        """
        Start a camera thread.

        Returns True if started, False if camera_id exists or failed to start.
        """
        with self._global_lock:
            if camera_id in self.cameras:
                print(f"[CameraManager] Camera '{camera_id}' already exists.")
                return False

            print(f"[CameraManager] Attempting to start camera '{camera_id}' from source: {source}")

            # Prepare slot
            slot = {
                "capture": None,
                "thread": None,
                "running": threading.Event(),
                "last_frame": None,
                "last_frame_bytes": None,
                "source": source,
                "is_file": False,
                "lock": threading.Lock(),
            }

            # determine if source is a file (exists on disk)
            try:
                if isinstance(source, str) and os.path.exists(source) and os.path.isfile(source):
                    slot["is_file"] = True
            except Exception:
                slot["is_file"] = False

            # open capture immediately (best-effort)
            cap = self._open_capture(source)
            if cap is None or not cap.isOpened():
                print(f"[CameraManager] ERROR: Cannot open camera source: {source}")
                return False
            slot["capture"] = cap

            slot["running"].set()
            thread = threading.Thread(target=self._camera_loop, args=(camera_id,), daemon=True)
            slot["thread"] = thread
            self.cameras[camera_id] = slot
            thread.start()

        return True

    def stop_camera(self, camera_id: str) -> bool:
        """
        Stop camera and release resources.
        """
        with self._global_lock:
            slot = self.cameras.get(camera_id)
            if not slot:
                return False
            try:
                slot["running"].clear()
            except Exception:
                pass
            # optionally wait short time for thread to finish
            t = slot.get("thread")
            if t and t.is_alive():
                t.join(timeout=0.5)
            # release capture if present
            try:
                cap = slot.get("capture")
                if cap is not None:
                    cap.release()
            except Exception:
                pass
            # remove slot
            try:
                del self.cameras[camera_id]
            except KeyError:
                pass
        print(f"[CameraManager] stop_camera: {camera_id}")
        return True

    def stop_all(self):
        """Stop and remove all cameras."""
        keys = list(self.cameras.keys())
        for k in keys:
            try:
                self.stop_camera(k)
            except Exception:
                pass

    def list_cameras(self):
        """Return list of camera ids."""
        return list(self.cameras.keys())

    def is_running(self, camera_id: str) -> bool:
        slot = self.cameras.get(camera_id)
        if not slot:
            return False
        return bool(slot["running"].is_set())

    def get_frame(self, camera_id: str) -> Optional[np.ndarray]:
        """
        Return the latest BGR numpy frame or None.
        Thread-safe.
        """
        slot = self.cameras.get(camera_id)
        if not slot:
            return None
        with slot["lock"]:
            f = slot.get("last_frame")
            return None if f is None else f.copy()

    def get_frame_bytes(self, camera_id: str) -> Optional[bytes]:
        """
        Return latest JPEG bytes (ready to send over websocket) or None.
        Thread-safe.
        """
        slot = self.cameras.get(camera_id)
        if not slot:
            return None
        with slot["lock"]:
            b = slot.get("last_frame_bytes")
            return None if b is None else bytes(b)

    # -------------------------
    # Optional: inject a callback
    # -------------------------
    def set_on_frame_callback(self, fn):
        """
        Set optional callback(fn(camera_id, frame_bytes)) called for each new frame.
        Keep callback fast; exceptions are ignored.
        """
        self._on_frame = fn
