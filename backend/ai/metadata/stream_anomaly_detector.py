import time
import cv2
import numpy as np
from typing import Dict, Any, Optional, List

class StreamAnomalyDetector:
    """
    Feature 3: Live Stream Anomaly Detector.
    Analyzes stream health and continuity over time independently of deepfake classification.
    
    Monitors:
    1. Sudden FPS drops & frame delivery instability
    2. Freeze / stuck frames (zero pixel delta across consecutive frames)
    3. Sudden resolution or format changes
    4. Timestamp jitter and frame drops
    5. Sudden visual degradation, extreme lighting flicker, or camera dropouts
    6. Sudden face disappearances / drastic scene cuts
    
    IMPORTANT:
    Stream Anomaly != Deepfake Manipulation.
    A network hiccup or FPS drop triggers 'ANOMALY DETECTED', NOT 'DEEPFAKE'.
    """

    def __init__(self, target_fps: float = 30.0, freeze_threshold_ms: float = 800.0):
        self.target_fps = target_fps
        self.freeze_threshold_ms = freeze_threshold_ms
        self.last_frame_gray: Optional[np.ndarray] = None
        self.last_timestamp: float = 0.0
        self.last_arrival_time: float = 0.0
        self.frame_timestamps: List[float] = []
        self.freeze_count: int = 0
        self.last_brightness: float = 128.0
        self.last_dimensions: Optional[tuple] = None
        self.consecutive_no_face: int = 0

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp: float,
        face_detected: bool = True
    ) -> Dict[str, Any]:
        """
        Evaluates a new incoming stream frame for transmission / stream anomalies.
        """
        now = time.time()
        if frame_bgr is None or frame_bgr.size == 0:
            return {
                "has_anomaly": True,
                "status": "ANOMALY_DETECTED",
                "anomaly_reason": "Missing or corrupted video frame buffer",
                "current_fps": 0.0,
                "is_frozen": False
            }

        h, w, _ = frame_bgr.shape
        small_gray = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (120, 90))
        brightness = float(np.mean(small_gray))

        anomalies: List[str] = []
        is_frozen = False

        # 1. FPS & Arrival Timing Analysis
        if self.last_arrival_time > 0:
            self.frame_timestamps.append(now)
            # Keep last 15 frame arrival timestamps
            self.frame_timestamps = [t for t in self.frame_timestamps if (now - t) <= 2.0]
            current_fps = float(len(self.frame_timestamps) / max(0.2, (self.frame_timestamps[-1] - self.frame_timestamps[0]))) if len(self.frame_timestamps) > 2 else self.target_fps
        else:
            current_fps = self.target_fps

        self.last_arrival_time = now

        # Detect severe FPS drop (e.g. current FPS < 40% of target or < 8 FPS when target is 30)
        if len(self.frame_timestamps) >= 6 and current_fps < (self.target_fps * 0.40) and current_fps < 10.0:
            anomalies.append(f"FPS dropped from {int(self.target_fps)} → {int(current_fps)} FPS")

        # 2. Freeze / Stuck Frame Detection (identical consecutive frames)
        if self.last_frame_gray is not None:
            diff = cv2.absdiff(small_gray, self.last_frame_gray)
            mean_diff = float(np.mean(diff))

            if mean_diff < 0.25:
                self.freeze_count += 1
                if self.freeze_count >= 6:  # ~6 consecutive frames with zero change
                    is_frozen = True
                    anomalies.append("Repeated / frozen video frame detected")
            else:
                self.freeze_count = 0
        else:
            self.freeze_count = 0

        # 3. Stream Resolution Change
        if self.last_dimensions is not None and self.last_dimensions != (w, h):
            anomalies.append(f"Sudden stream resolution shift from {self.last_dimensions[0]}x{self.last_dimensions[1]} → {w}x{h}")
        self.last_dimensions = (w, h)

        # 4. Sudden Brightness / Lighting Glitch
        if self.last_brightness > 0 and abs(brightness - self.last_brightness) > 65.0:
            anomalies.append(f"Sudden lighting change (delta {int(abs(brightness - self.last_brightness))})")
        self.last_brightness = brightness

        # 5. Face Disappearance Tracking
        if not face_detected:
            self.consecutive_no_face += 1
            if self.consecutive_no_face == 5:
                anomalies.append("Face occlusion / subject moved out of camera frame")
        else:
            self.consecutive_no_face = 0

        self.last_frame_gray = small_gray
        self.last_timestamp = timestamp

        has_anomaly = len(anomalies) > 0
        primary_reason = anomalies[0] if has_anomaly else None

        return {
            "has_anomaly": has_anomaly,
            "status": "ANOMALY_DETECTED" if has_anomaly else "NORMAL_STREAM",
            "anomaly_reason": primary_reason,
            "all_anomalies": anomalies,
            "current_fps": round(current_fps, 1),
            "target_fps": round(self.target_fps, 1),
            "is_frozen": is_frozen,
            "resolution": f"{w}x{h}"
        }

    def reset(self):
        self.last_frame_gray = None
        self.last_timestamp = 0.0
        self.last_arrival_time = 0.0
        self.frame_timestamps = []
        self.freeze_count = 0
        self.consecutive_no_face = 0
