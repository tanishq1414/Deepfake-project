import numpy as np
import pytest
from backend.ai.facial.landmarker import FaceLandmarker
from backend.ai.facial.geometry import FacialGeometry
from backend.ai.facial.temporal import TemporalFacialConsistency
from backend.ai.temporal.eye_movement import EyeMovementAnalyzer
from backend.ai.temporal.mouth_movement import MouthMovementAnalyzer

def test_face_landmarker_dummy_frame():
    landmarker = FaceLandmarker()
    # Synthetic frame with a simulated face region
    frame = np.full((300, 300, 3), 120, dtype=np.uint8)
    # Draw an oval skin tone
    import cv2
    cv2.ellipse(frame, (150, 150), (60, 80), 0, 0, 360, (180, 200, 240), -1)
    detection = landmarker.process_frame(frame)
    # Fallback or detector should produce detection
    assert detection is not None
    assert "landmarks_pixel" in detection
    assert "bbox" in detection

def test_facial_geometry_extraction():
    # Simulated landmark array for 468 points
    coords_pixel = np.zeros((468, 2), dtype=np.float32)
    # Set canonical points for left eye (33, 160, 158, 133, 153, 144)
    coords_pixel[33] = [80, 100]    # Left eye outer
    coords_pixel[160] = [95, 90]    # Left eye top 1
    coords_pixel[158] = [105, 90]   # Left eye top 2
    coords_pixel[133] = [120, 100]  # Left eye inner
    coords_pixel[153] = [105, 110]  # Left eye bottom 2
    coords_pixel[144] = [95, 110]   # Left eye bottom 1

    # Set canonical points for right eye (362, 385, 387, 263, 373, 380)
    coords_pixel[362] = [180, 100]  # Right eye inner
    coords_pixel[385] = [195, 90]   # Right eye top 1
    coords_pixel[387] = [205, 90]   # Right eye top 2
    coords_pixel[263] = [220, 100]  # Right eye outer
    coords_pixel[373] = [205, 110]  # Right eye bottom 2
    coords_pixel[380] = [195, 110]  # Right eye bottom 1

    coords_pixel[61] = [110, 200]   # Mouth left
    coords_pixel[291] = [190, 200]  # Mouth right
    coords_pixel[13] = [150, 185]   # Top lip
    coords_pixel[14] = [150, 215]   # Bottom lip

    coords_pixel[1] = [150, 140]    # Nose tip
    coords_pixel[152] = [150, 250]  # Chin

    landmark_data = {
        "landmarks_pixel": coords_pixel,
        "bbox": (50, 50, 200, 220),
        "frame_dimensions": (300, 300)
    }

    geom = FacialGeometry.extract_frame_geometry(landmark_data)
    assert geom["left_ear"] > 0
    assert geom["right_ear"] > 0
    assert geom["mar"] > 0
    assert "pitch" in geom
    assert "yaw" in geom
    assert "roll" in geom
    assert len(geom["raw_feature_vector"]) == 7

def test_temporal_facial_consistency():
    analyzer = TemporalFacialConsistency(fps=12.0)
    # Stable sequence
    stable_seq = [np.random.normal(0.5, 0.01, size=10) for _ in range(12)]
    res_stable = analyzer.analyze_sequence(stable_seq)
    assert res_stable["temporal_anomaly"] <= 0.35

    # High jitter / chaotic sequence
    chaotic_seq = [np.random.uniform(0.0, 1.0, size=10) for _ in range(12)]
    res_chaotic = analyzer.analyze_sequence(chaotic_seq)
    assert res_chaotic["temporal_anomaly"] > 0.40

def test_eye_movement_analyzer():
    analyzer = EyeMovementAnalyzer(fps=12.0)
    # Synchronous blinks
    left_ears = [0.3, 0.3, 0.28, 0.12, 0.10, 0.28, 0.3, 0.3]
    right_ears = [0.3, 0.3, 0.28, 0.12, 0.10, 0.28, 0.3, 0.3]
    res_sync = analyzer.analyze_sequence(left_ears, right_ears)
    assert res_sync["asynchrony_score"] <= 0.25

    # Asynchronous blinks
    right_asym = [0.3, 0.3, 0.3, 0.3, 0.3, 0.12, 0.10, 0.28]
    res_async = analyzer.analyze_sequence(left_ears, right_asym)
    assert res_async["eye_movement_anomaly"] > res_sync["eye_movement_anomaly"]

def test_mouth_movement_analyzer():
    analyzer = MouthMovementAnalyzer(fps=12.0)
    mars = [0.15, 0.16, 0.18, 0.22, 0.25, 0.20, 0.16, 0.15]
    widths = [0.4, 0.41, 0.42, 0.43, 0.44, 0.42, 0.41, 0.40]
    res = analyzer.analyze_sequence(mars, widths)
    assert res["mouth_movement_anomaly"] <= 0.35
