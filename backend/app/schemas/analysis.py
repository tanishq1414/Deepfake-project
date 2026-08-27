from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

class SignalScores(BaseModel):
    facial_geometry: float = Field(..., description="Facial landmark proportions and stability score [0-1]")
    eye_movement: float = Field(..., description="Eye temporal dynamics anomaly score [0-1]")
    mouth_movement: float = Field(..., description="Mouth opening velocity & jitter score [0-1]")
    temporal_consistency: float = Field(..., description="Frame-to-frame facial vector variance / LSTM score [0-1]")
    lip_sync: float = Field(..., description="Audio-visual speech coherence anomaly score [0-1]")
    visual_model: float = Field(0.05, description="XceptionNet deep visual forensic anomaly score [0-1]")
    texture: float = Field(..., description="Local sharpness, variance and LBP anomaly score [0-1]")
    noise: float = Field(..., description="Denoising residual and spatial noise inconsistency score [0-1]")
    frequency: float = Field(..., description="2D FFT high-frequency distribution anomaly score [0-1]")
    geometry_consistency: float = Field(..., description="Bilateral symmetry and structural stability score [0-1]")
    metadata_support: float = Field(0.05, description="Container & stream encoding integrity score [0-1]")

class Stage1Scores(BaseModel):
    overall: float
    facial_geometry: float
    eye_movement: float
    mouth_movement: float
    temporal_consistency: float
    lip_sync: float
    lip_sync_status: str = "ANALYZED"  # "ANALYZED", "SILENT", "UNAVAILABLE"

class Stage2Scores(BaseModel):
    overall: float
    visual_model: float = 0.05
    texture: float
    noise: float
    frequency: float
    geometry_consistency: float

class Stage3Scores(BaseModel):
    overall: float
    codec: str
    fps: float
    resolution: str
    audio_codec: Optional[str] = None
    metadata_available: bool = True
    flagged: bool = False

class QualityGateScores(BaseModel):
    face_detected: bool = True
    face_size_ratio: float = 0.25
    blur_score: float = 120.0
    brightness_score: float = 128.0
    quality_verdict: str = "PASS"  # "PASS", "INSUFFICIENT_EVIDENCE", "LOW_QUALITY"

class TimelineWindow(BaseModel):
    window_index: int
    start_time: float
    end_time: float
    timestamp_label: str
    risk: float
    stage1_score: float
    stage2_score: float
    stage3_score: float
    status: str  # "LOW", "SUSPICIOUS", "HIGH"
    signals: Dict[str, float]
    top_anomaly: Optional[str] = None

class EvidenceFrame(BaseModel):
    frame_index: int
    timestamp: float
    timestamp_label: str
    risk: float
    image_url: str
    reasons: List[str]
    signals: Dict[str, float]

class AnalysisResult(BaseModel):
    session_id: str
    filename: str
    duration: float
    fps: float
    total_frames: int
    analyzed_frames: int
    has_audio: bool
    face_detected: bool
    face_detection_rate: float
    quality_gate: Optional[QualityGateScores] = None
    natural_probability: float
    manipulation_probability: float
    confidence: float
    classification: str  # "LOW_MANIPULATION_RISK", "SUSPICIOUS", "HIGH_MANIPULATION_RISK", "INSUFFICIENT_EVIDENCE"
    classification_label: str
    stage1: Stage1Scores
    stage2: Stage2Scores
    stage3: Stage3Scores
    signals: SignalScores
    timeline: List[TimelineWindow]
    evidence: List[EvidenceFrame]
    reasons: List[str]
    processing_time_sec: float

class LiveStreamPayload(BaseModel):
    timestamp: float
    manipulation_probability: float
    smoothed_risk: float
    classification: str
    classification_label: str
    confidence: float
    stage1: Dict[str, Any]
    stage2: Dict[str, Any]
    stage3: Dict[str, Any]
    signals: Dict[str, float]
    quality_gate: Dict[str, Any]
    landmarks: Optional[List[List[float]]] = None
    faces: Optional[List[Dict[str, Any]]] = None
    top_anomaly: Optional[str] = None

class SampleVideo(BaseModel):
    id: str
    title: str
    category: str  # "natural", "deepfake", "degraded"
    description: str
    filename: str
    duration: float
    thumbnail_url: Optional[str] = None

class EvaluationMetrics(BaseModel):
    total_samples: int
    natural_samples: int
    deepfake_samples: int
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    false_positive_rate: float
    false_negative_rate: float
    real_as_fake_errors: int = 0
    fake_as_real_errors: int = 0
    confusion_matrix: Dict[str, int]
    thresholds: Dict[str, float]
