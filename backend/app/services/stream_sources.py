import os
import cv2
import time
import subprocess
import numpy as np
import imageio_ffmpeg
from abc import ABC, abstractmethod
from typing import Generator, Dict, Any, Optional, Tuple

class StreamSource(ABC):
    """
    Abstract Base Class for Generic Video Stream Ingestion.
    Feeds frames into the unified Deepfake Detection Pipeline.
    """

    @abstractmethod
    def open(self) -> bool:
        pass

    @abstractmethod
    def read_frame(self) -> Tuple[bool, Optional[np.ndarray], float]:
        pass

    @abstractmethod
    def get_fps(self) -> float:
        pass

    @abstractmethod
    def get_total_frames(self) -> Optional[int]:
        pass

    @abstractmethod
    def close(self):
        pass


class FileStreamSource(StreamSource):
    """
    Stream source for uploaded static video files.
    """

    def __init__(self, file_path: str):
        self.file_path = file_path
        self.cap = None
        self.fps = 30.0
        self.total_frames = 0
        self.width = 0
        self.height = 0

    def open(self) -> bool:
        if not os.path.exists(self.file_path):
            return False
        self.cap = cv2.VideoCapture(self.file_path)
        if not self.cap.isOpened():
            return False

        self.fps = max(1.0, float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        return True

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray], float]:
        if self.cap is None or not self.cap.isOpened():
            return False, None, 0.0

        pos_msec = self.cap.get(cv2.CAP_PROP_POS_MSEC)
        ret, frame = self.cap.read()
        if not ret or frame is None:
            return False, None, 0.0

        timestamp_sec = float(pos_msec / 1000.0)
        return True, frame, timestamp_sec

    def get_fps(self) -> float:
        return self.fps

    def get_total_frames(self) -> Optional[int]:
        return self.total_frames

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class FileSimulationSource(StreamSource):
    """
    Simulates a live broadcast or camera stream from a local video file at true real-time pace.
    """

    def __init__(self, video_path: str, target_fps: float = 12.0):
        self.video_path = video_path
        self.target_fps = target_fps
        self.cap = None
        self.start_wall_time = time.time()
        self.frame_idx = 0

    def open(self) -> bool:
        if not os.path.exists(self.video_path):
            return False
        self.cap = cv2.VideoCapture(self.video_path)
        self.start_wall_time = time.time()
        self.frame_idx = 0
        return self.cap.isOpened()

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray], float]:
        if self.cap is None or not self.cap.isOpened():
            return False, None, 0.0

        ret, frame = self.cap.read()
        if not ret or frame is None:
            # Loop for continuous live stream testing
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.cap.read()
            if not ret or frame is None:
                return False, None, 0.0

        timestamp = float(time.time() - self.start_wall_time)
        self.frame_idx += 1
        return True, frame, timestamp

    def get_fps(self) -> float:
        return self.target_fps

    def get_total_frames(self) -> Optional[int]:
        return None

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class RTSPSource(StreamSource):
    """
    Pulls live network RTSP / RTMP / HLS stream using FFmpeg pipe.
    """

    def __init__(self, stream_url: str, width: int = 640, height: int = 480, fps: float = 15.0):
        self.stream_url = stream_url
        self.width = width
        self.height = height
        self.fps = fps
        self.ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        self.proc = None
        self.start_t = time.time()

    def open(self) -> bool:
        cmd = [
            self.ffmpeg_exe,
            "-rtsp_transport", "tcp",
            "-i", self.stream_url,
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{self.width}x{self.height}",
            "-r", str(self.fps),
            "-"
        ]
        try:
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            self.start_t = time.time()
            return True
        except Exception:
            return False

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray], float]:
        if self.proc is None:
            return False, None, 0.0

        frame_size = self.width * self.height * 3
        try:
            raw_frame = self.proc.stdout.read(frame_size)
            if not raw_frame or len(raw_frame) < frame_size:
                return False, None, 0.0

            frame = np.frombuffer(raw_frame, dtype=np.uint8).reshape((self.height, self.width, 3))
            timestamp = float(time.time() - self.start_t)
            return True, frame, timestamp
        except Exception:
            return False, None, 0.0

    def get_fps(self) -> float:
        return self.fps

    def get_total_frames(self) -> Optional[int]:
        return None

    def close(self):
        if self.proc is not None:
            try:
                self.proc.terminate()
            except Exception:
                pass
            self.proc = None
