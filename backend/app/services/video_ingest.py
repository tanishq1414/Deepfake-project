import abc
import os
import cv2
import numpy as np
from typing import Generator, Tuple, Optional, Dict, Any

class StreamSource(abc.ABC):
    """
    Abstract Stream Source interface for both uploaded video files and future live camera / RTSP streams.
    """

    @abc.abstractmethod
    def open(self) -> bool:
        pass

    @abc.abstractmethod
    def read_frame(self) -> Tuple[bool, Optional[np.ndarray], float]:
        """Returns (success, frame_bgr, timestamp_sec)"""
        pass

    @abc.abstractmethod
    def get_fps(self) -> float:
        pass

    @abc.abstractmethod
    def get_dimensions(self) -> Tuple[int, int]:
        pass

    @abc.abstractmethod
    def get_total_frames(self) -> int:
        pass

    @abc.abstractmethod
    def close(self) -> None:
        pass


class FileStreamSource(StreamSource):
    """
    Stream Source for uploaded video files (.mp4, .mov, .webm).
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

    def get_dimensions(self) -> Tuple[int, int]:
        return self.width, self.height

    def get_total_frames(self) -> int:
        return self.total_frames

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class FrameProvider:
    """
    Extracts frames at uniform sampling rate from any StreamSource.
    """

    def __init__(self, source: StreamSource, target_fps: float = 12.0, max_frames: int = 150):
        self.source = source
        self.target_fps = target_fps
        self.max_frames = max_frames

    def stream_frames(self) -> Generator[Dict[str, Any], None, None]:
        if not self.source.open():
            return

        native_fps = self.source.get_fps()
        sample_step = max(1, int(round(native_fps / self.target_fps)))

        frame_idx = 0
        collected = 0

        try:
            while collected < self.max_frames:
                ret, frame, timestamp = self.source.read_frame()
                if not ret or frame is None:
                    break

                if frame_idx % sample_step == 0:
                    yield {
                        "frame_index": frame_idx,
                        "sample_index": collected,
                        "timestamp": timestamp if timestamp > 0 else float(frame_idx / native_fps),
                        "frame": frame
                    }
                    collected += 1

                frame_idx += 1
        finally:
            self.source.close()
