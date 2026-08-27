import os
import cv2
import json
import subprocess
import imageio_ffmpeg
from typing import Dict, Any, Optional

class StreamInspector:
    """
    Stage 3: Stream & Metadata Inspector.
    Collects codec, container format, resolution, fps, and stream headers.
    Provides low-weight supporting signal for risk fusion.
    """

    def __init__(self):
        self.ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    def inspect_file(self, video_path: str) -> Dict[str, Any]:
        """
        Inspect video container, stream codecs, fps, and resolution.
        """
        result = {
            "codec": "unknown",
            "fps": 30.0,
            "resolution": "unknown",
            "width": 0,
            "height": 0,
            "duration": 0.0,
            "audio_codec": None,
            "has_audio": False,
            "metadata_available": True,
            "flagged": False,
            "metadata_support": 0.05,
            "container_format": os.path.splitext(video_path)[1].lower().replace('.', '')
        }

        # 1. OpenCV Stream Info
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
            fourcc = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)]).strip()

            result["width"] = w
            result["height"] = h
            result["resolution"] = f"{w}x{h}" if w > 0 and h > 0 else "unknown"
            result["fps"] = max(1.0, fps if fps > 0 else 30.0)
            result["duration"] = float(frame_count / result["fps"]) if result["fps"] > 0 else 0.0
            if fourcc and len(fourcc) == 4 and fourcc.isprintable():
                result["codec"] = fourcc
            cap.release()

        # 2. FFmpeg detailed probe (running ffmpeg -i info)
        try:
            cmd = [self.ffmpeg_exe, "-i", video_path]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            _, stderr = proc.communicate(timeout=10)

            for line in stderr.splitlines():
                line_lower = line.lower()
                if "video:" in line_lower:
                    if "h264" in line_lower:
                        result["codec"] = "h264"
                    elif "hevc" in line_lower or "h265" in line_lower:
                        result["codec"] = "hevc"
                    elif "vp9" in line_lower:
                        result["codec"] = "vp9"
                    elif "vp8" in line_lower:
                        result["codec"] = "vp8"
                    elif "av1" in line_lower:
                        result["codec"] = "av1"
                    elif "mjpeg" in line_lower:
                        result["codec"] = "mjpeg"

                if "audio:" in line_lower:
                    result["has_audio"] = True
                    if "aac" in line_lower:
                        result["audio_codec"] = "aac"
                    elif "opus" in line_lower:
                        result["audio_codec"] = "opus"
                    elif "mp3" in line_lower:
                        result["audio_codec"] = "mp3"
                    elif "pcm" in line_lower:
                        result["audio_codec"] = "pcm"
                    else:
                        result["audio_codec"] = "audio_stream"
        except Exception:
            pass

        # Metadata anomaly rules (low weight):
        # E.g. variable frame rates or uncommonly distorted aspect ratios
        meta_score = 0.05
        if result["fps"] < 8.0:
            meta_score = 0.30  # Very low FPS can be an indicator of jerky generation
            result["flagged"] = True

        result["metadata_support"] = float(meta_score)
        return result
