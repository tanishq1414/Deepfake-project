import numpy as np
import cv2
import pytest
from backend.ai.forensic.texture import TextureAnalyzer
from backend.ai.forensic.noise import NoiseAnalyzer
from backend.ai.forensic.frequency import FrequencyAnalyzer
from backend.ai.forensic.geometry_consistency import GeometryConsistencyAnalyzer

def test_texture_analyzer():
    analyzer = TextureAnalyzer()
    # Natural textured patch (e.g. natural random skin grain)
    np.random.seed(42)
    natural_patch = np.random.normal(128, 15, (128, 128, 3)).clip(0, 255).astype(np.uint8)
    res_nat = analyzer.analyze_crop(natural_patch)
    assert 0.0 <= res_nat["texture_anomaly"] <= 0.65

    # Completely flat/smoothed synthetic patch
    smooth_patch = np.full((128, 128, 3), 128, dtype=np.uint8)
    res_smooth = analyzer.analyze_crop(smooth_patch)
    assert res_smooth["laplacian_var"] < 5.0

def test_noise_analyzer():
    analyzer = NoiseAnalyzer()
    # Uniform sensor noise
    np.random.seed(42)
    uniform_noise = np.random.normal(120, 10, (128, 128, 3)).clip(0, 255).astype(np.uint8)
    res_uni = analyzer.analyze_crop(uniform_noise)
    assert 0.0 <= res_uni["noise_anomaly"] <= 0.60

def test_frequency_analyzer():
    analyzer = FrequencyAnalyzer()
    # Natural image with smooth frequency falloff
    np.random.seed(42)
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    cv2.circle(img, (64, 64), 40, (150, 150, 150), -1)
    cv2.GaussianBlur(img, (15, 15), 5, dst=img)
    res = analyzer.analyze_crop(img)
    assert "frequency_anomaly" in res
    assert 0.0 <= res["frequency_anomaly"] <= 1.0

def test_geometry_consistency_analyzer():
    analyzer = GeometryConsistencyAnalyzer()
    coords_pixel = np.zeros((468, 2), dtype=np.float32)
    coords_pixel[1] = [150, 140]    # Nose tip
    coords_pixel[33] = [80, 100]    # Left eye outer
    coords_pixel[263] = [220, 100]  # Right eye outer (symmetric distance = 70)
    coords_pixel[61] = [110, 200]   # Mouth left
    coords_pixel[291] = [190, 200]  # Mouth right (symmetric distance = 40)
    coords_pixel[152] = [150, 250]  # Chin

    landmark_data = {
        "landmarks_pixel": coords_pixel,
        "bbox": (50, 50, 200, 220)
    }
    res = analyzer.analyze_frame(landmark_data)
    assert res["geometry_anomaly"] <= 0.35
