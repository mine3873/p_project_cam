import time
import threading
import cv2

CAM_0_IDX = 1
CAM_1_IDX = 2
WIDTH = 640
HEIGHT = 480
MAX_SYNC_DIFF_MS = 50.0

BOARD_SIZE = (8, 6) 
SAVE_DIR = "calib_stereo_sync"

class ThreadedCamera:
    def __init__(self, cam_index: int, width: int = 640, height: int = 480, name: str = "Cam"):
        self.cam_index = cam_index
        self.width = width
        self.height = height
        self.name = name

        self.cap = cv2.VideoCapture(self.cam_index)
        if self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None

        self._latest_frame = None
        self._latest_ts: float = 0.0
        self._frame_seq: int = 0

    def start(self) -> bool:
        if not self.cap.isOpened():
            return False
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return True

    def _capture_loop(self):
        while self._running:
            if not self.cap.grab():
                time.sleep(0.005)
                continue
            ts = time.monotonic()
            ret, frame = self.cap.retrieve()
            if not ret or frame is None:
                time.sleep(0.005)
                continue

            with self._lock:
                self._latest_frame = frame
                self._latest_ts = ts
                self._frame_seq += 1

    def get_latest(self):
        with self._lock:
            if self._latest_frame is None:
                return None, None, -1
            return self._latest_frame.copy(), self._latest_ts, self._frame_seq

    def stop(self):
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()