import os
import pytest
from backend.app.config import SAMPLES_DIR
from backend.app.services.pipeline import DeepfakeDetectionPipeline
from backend.ai.fusion.trainer import FusionTrainer
from backend.app.services.evaluation_service import EvaluationService

@pytest.fixture
def pipeline():
    return DeepfakeDetectionPipeline()

def test_natural_video_analysis(pipeline):
    natural_video = SAMPLES_DIR / "sample_natural.mp4"
    assert natural_video.exists(), "Natural sample video missing"

    result = pipeline.analyze_video(str(natural_video), session_id="test_natural")
    assert result.face_detected is True
    assert result.manipulation_probability <= 0.38
    assert result.classification in ["LOW_MANIPULATION_RISK", "SUSPICIOUS"]
    assert len(result.timeline) > 0

def test_deepfake_faceswap_analysis(pipeline):
    fake_video = SAMPLES_DIR / "sample_deepfake_faceswap.mp4"
    assert fake_video.exists(), "Face-swap sample video missing"

    result = pipeline.analyze_video(str(fake_video), session_id="test_fake_swap")
    assert result.face_detected is True
    assert result.manipulation_probability >= 0.65
    assert result.classification == "HIGH_MANIPULATION_RISK"
    assert len(result.evidence) > 0

def test_deepfake_lipsync_analysis(pipeline):
    lip_video = SAMPLES_DIR / "sample_deepfake_lipsync.mp4"
    assert lip_video.exists(), "Lip-sync sample video missing"

    result = pipeline.analyze_video(str(lip_video), session_id="test_fake_lip")
    assert result.face_detected is True
    assert result.signals.lip_sync >= 0.60
    assert result.manipulation_probability >= 0.45
    assert any("Audio/visual" in r or "synchronization" in r for r in result.reasons)
    assert result.classification in ["HIGH_MANIPULATION_RISK", "SUSPICIOUS"]

def test_benchmark_metrics():
    metrics = EvaluationService.get_benchmark_metrics()
    assert metrics.accuracy > 0.85
    assert metrics.roc_auc > 0.90
    assert metrics.precision > 0.85
    assert metrics.recall > 0.85
