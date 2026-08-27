import pytest
import numpy as np
import cv2
from backend.ai.metadata.stream_anomaly_detector import StreamAnomalyDetector
from backend.app.services.pipeline import DeepfakeDetectionPipeline
from backend.app.services.stream_sources import FileSimulationSource

def test_stream_anomaly_detector_normal():
    detector = StreamAnomalyDetector(target_fps=30.0)
    
    # Send normal sequential frames with varying visual noise
    for i in range(10):
        frame = np.full((240, 320, 3), 120 + (i % 5), dtype=np.uint8)
        res = detector.process_frame(frame, timestamp=float(i * 0.033), face_detected=True)
    
    assert res["status"] == "NORMAL_STREAM"
    assert res["has_anomaly"] is False
    assert res["is_frozen"] is False

def test_stream_anomaly_detector_freeze():
    detector = StreamAnomalyDetector(target_fps=30.0)
    
    # Send identical frozen frames
    frozen_frame = np.full((240, 320, 3), 150, dtype=np.uint8)
    for i in range(12):
        res = detector.process_frame(frozen_frame, timestamp=float(i * 0.033), face_detected=True)
    
    assert res["has_anomaly"] is True
    assert res["status"] == "ANOMALY_DETECTED"
    assert "frozen" in res["anomaly_reason"].lower() or "repeated" in res["anomaly_reason"].lower()

def test_pipeline_live_window_analysis():
    pipeline = DeepfakeDetectionPipeline()
    
    # Create 6 synthetic frames
    frames = [np.full((240, 320, 3), 100, dtype=np.uint8) for _ in range(6)]
    payload = pipeline.analyze_live_window(frames, timestamp=1.5, has_audio=False)
    
    assert payload is not None
    assert payload.timestamp == 1.5
    assert payload.classification in ["LOW_MANIPULATION_RISK", "SUSPICIOUS", "HIGH_MANIPULATION_RISK"]
    assert 0.0 <= payload.manipulation_probability <= 1.0
    assert 0.0 <= payload.smoothed_risk <= 1.0

def test_file_simulation_source():
    source = FileSimulationSource("backend/data/samples/sample_natural.mp4", target_fps=30.0)
    assert source.open() is True
    
    success, frame, ts = source.read_frame()
    assert success is True
    assert frame is not None
    assert ts >= 0.0
    source.close()
