import pytest
from backend.app.api.routes import (
    health_check,
    list_sample_videos,
    get_evaluation_metrics,
    analyze_sample_video,
    get_session_result
)

# Test API using FastAPI TestClient if available, with direct handler fallback
try:
    from fastapi.testclient import TestClient
    from backend.app.main import app
    client = TestClient(app)
except Exception:
    client = None

def test_api_health():
    if client is not None:
        response = client.get("/api/health")
        assert response.status_code == 200
        data = response.json()
    else:
        data = health_check()
    
    assert data["status"] == "online"
    assert "DeepGuard" in data["service"]

def test_api_samples():
    if client is not None:
        response = client.get("/api/samples")
        assert response.status_code == 200
        samples = response.json()
        sample_ids = [s["id"] for s in samples]
    else:
        samples = list_sample_videos()
        sample_ids = [s.id for s in samples]
        
    assert len(samples) >= 4
    assert "natural_interview" in sample_ids
    assert "deepfake_faceswap" in sample_ids

def test_api_evaluate():
    if client is not None:
        response = client.get("/api/evaluate")
        assert response.status_code == 200
        metrics = response.json()
        assert metrics["accuracy"] > 0.85
        assert metrics["roc_auc"] > 0.90
        assert "confusion_matrix" in metrics
    else:
        metrics = get_evaluation_metrics()
        assert metrics.accuracy > 0.85
        assert metrics.roc_auc > 0.90
        assert metrics.confusion_matrix is not None

def test_api_analyze_sample():
    if client is not None:
        response = client.post("/api/analyze-sample", json={"sample_id": "natural_interview"})
        assert response.status_code == 200
        res = response.json()
        assert res["face_detected"] is True
        assert "session_id" in res
        assert "manipulation_probability" in res
        
        session_id = res["session_id"]
        sess_res = client.get(f"/api/session/{session_id}")
        assert sess_res.status_code == 200
    else:
        res = analyze_sample_video(sample_id="natural_interview")
        assert res.face_detected is True
        assert res.session_id is not None
        assert res.manipulation_probability is not None
        
        sess_res = get_session_result(session_id=res.session_id)
        assert sess_res.session_id == res.session_id
