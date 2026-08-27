import os
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from backend.app.config import MODELS_DIR

class FaceLandmarker:
    """
    Robust Multi-Face and Landmark Extractor using MediaPipe Tasks FaceLandmarker.
    Extracts 468+ landmark coordinates, 2D bounding boxes, and landmark subsets for multiple faces.
    """

    LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
    LEFT_EYE_CORNER_OUTER = 33
    LEFT_EYE_CORNER_INNER = 133
    LEFT_EYE_TOP = 159
    LEFT_EYE_BOTTOM = 145

    RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
    RIGHT_EYE_CORNER_OUTER = 263
    RIGHT_EYE_CORNER_INNER = 362
    RIGHT_EYE_TOP = 386
    RIGHT_EYE_BOTTOM = 374

    MOUTH_CORNER_LEFT = 61
    MOUTH_CORNER_RIGHT = 291
    MOUTH_TOP_LIP = 13
    MOUTH_BOTTOM_LIP = 14
    MOUTH_INDICES = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]

    NOSE_TIP = 1
    CHIN = 152
    FOREHEAD = 10

    def __init__(self, max_num_faces: int = 4, min_detection_confidence: float = 0.45):
        self.max_num_faces = max_num_faces
        self.detector = None
        self.cascade = None
        self._init_detector(min_detection_confidence)

    def _init_detector(self, min_det: float):
        model_path = MODELS_DIR / "face_landmarker.task"
        if model_path.exists():
            try:
                import mediapipe as mp
                from mediapipe.tasks import python
                from mediapipe.tasks.python import vision

                base_options = python.BaseOptions(model_asset_path=str(model_path))
                options = vision.FaceLandmarkerOptions(
                    base_options=base_options,
                    running_mode=vision.RunningMode.IMAGE,
                    num_faces=self.max_num_faces,
                    min_face_detection_confidence=min_det,
                    min_face_presence_confidence=min_det,
                    min_tracking_confidence=min_det,
                    output_face_blendshapes=False
                )
                self.detector = vision.FaceLandmarker.create_from_options(options)
            except Exception as e:
                self.detector = None

        cascade_path = MODELS_DIR / "haarcascade_frontalface_default.xml"
        if cascade_path.exists():
            self.cascade = cv2.CascadeClassifier(str(cascade_path))

    def process_frame(self, frame_bgr: np.ndarray) -> Optional[Dict[str, Any]]:
        """
        Processes single frame and returns primary face detection data.
        """
        all_faces = self.process_frame_multi_faces(frame_bgr)
        return all_faces[0] if all_faces else None

    def process_frame_multi_faces(self, frame_bgr: np.ndarray) -> List[Dict[str, Any]]:
        """
        Processes a BGR video frame and extracts all detected faces with bounding boxes and landmarks.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        h, w, _ = frame_bgr.shape
        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        faces_out = []

        if self.detector is not None:
            try:
                import mediapipe as mp
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                detection_result = self.detector.detect(mp_image)

                if detection_result.face_landmarks and len(detection_result.face_landmarks) > 0:
                    for landmarks in detection_result.face_landmarks:
                        coords_norm = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
                        coords_pixel = np.zeros((len(landmarks), 2), dtype=np.float32)
                        coords_pixel[:, 0] = coords_norm[:, 0] * w
                        coords_pixel[:, 1] = coords_norm[:, 1] * h

                        x_min = max(0, int(np.min(coords_pixel[:, 0])))
                        y_min = max(0, int(np.min(coords_pixel[:, 1])))
                        x_max = min(w, int(np.max(coords_pixel[:, 0])))
                        y_max = min(h, int(np.max(coords_pixel[:, 1])))
                        bbox = (x_min, y_min, x_max - x_min, y_max - y_min)

                        # Normalized bounding box [x_min, y_min, width, height] in 0..1
                        bbox_norm = [
                            float(x_min / w),
                            float(y_min / h),
                            float((x_max - x_min) / w),
                            float((y_max - y_min) / h)
                        ]

                        margin_x = int((x_max - x_min) * 0.15)
                        margin_y = int((y_max - y_min) * 0.15)
                        crop_x1 = max(0, x_min - margin_x)
                        crop_y1 = max(0, y_min - margin_y)
                        crop_x2 = min(w, x_max + margin_x)
                        crop_y2 = min(h, y_max + margin_y)
                        face_crop = frame_bgr[crop_y1:crop_y2, crop_x1:crop_x2]

                        faces_out.append({
                            "detected": True,
                            "landmarks_norm": coords_norm,
                            "landmarks_pixel": coords_pixel,
                            "bbox": bbox,
                            "bbox_norm": bbox_norm,
                            "crop_coords": (crop_x1, crop_y1, crop_x2, crop_y2),
                            "face_crop": face_crop,
                            "frame_dimensions": (w, h)
                        })

                    if faces_out:
                        return faces_out
            except Exception:
                pass

        # Fallback multi-face detection using Haar cascade
        return self._fallback_multi_detection(frame_bgr)

    def _fallback_multi_detection(self, frame_bgr: np.ndarray) -> List[Dict[str, Any]]:
        h, w, _ = frame_bgr.shape
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces_out = []

        faces = ()
        if self.cascade is not None and not self.cascade.empty():
            faces = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(60, 60))

        if len(faces) == 0:
            return []

        for (x, y, fw, fh) in faces[:self.max_num_faces]:
            bbox = (int(x), int(y), int(fw), int(fh))
            bbox_norm = [float(x / w), float(y / h), float(fw / w), float(fh / h)]

            coords_pixel = np.zeros((468, 2), dtype=np.float32)
            coords_pixel[self.LEFT_EYE_CORNER_OUTER] = [x + fw * 0.25, y + fh * 0.35]
            coords_pixel[self.LEFT_EYE_CORNER_INNER] = [x + fw * 0.40, y + fh * 0.35]
            coords_pixel[self.RIGHT_EYE_CORNER_INNER] = [x + fw * 0.60, y + fh * 0.35]
            coords_pixel[self.RIGHT_EYE_CORNER_OUTER] = [x + fw * 0.75, y + fh * 0.35]
            coords_pixel[self.MOUTH_CORNER_LEFT] = [x + fw * 0.35, y + fh * 0.72]
            coords_pixel[self.MOUTH_CORNER_RIGHT] = [x + fw * 0.65, y + fh * 0.72]
            coords_pixel[self.NOSE_TIP] = [x + fw * 0.50, y + fh * 0.52]
            coords_pixel[self.CHIN] = [x + fw * 0.50, y + fh * 0.95]
            coords_pixel[self.FOREHEAD] = [x + fw * 0.50, y + fh * 0.10]

            coords_norm = np.zeros((468, 3), dtype=np.float32)
            coords_norm[:, 0] = coords_pixel[:, 0] / w
            coords_norm[:, 1] = coords_pixel[:, 1] / h

            crop_x1 = max(0, x - int(fw * 0.1))
            crop_y1 = max(0, y - int(fh * 0.1))
            crop_x2 = min(w, x + fw + int(fw * 0.1))
            crop_y2 = min(h, y + fh + int(fh * 0.1))
            face_crop = frame_bgr[crop_y1:crop_y2, crop_x1:crop_x2]

            faces_out.append({
                "detected": True,
                "landmarks_norm": coords_norm,
                "landmarks_pixel": coords_pixel,
                "bbox": bbox,
                "bbox_norm": bbox_norm,
                "crop_coords": (crop_x1, crop_y1, crop_x2, crop_y2),
                "face_crop": face_crop,
                "frame_dimensions": (w, h),
                "is_fallback": True
            })

        return faces_out

    def close(self):
        if self.detector:
            try:
                self.detector.close()
            except Exception:
                pass
