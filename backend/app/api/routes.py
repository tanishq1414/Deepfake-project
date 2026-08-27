import os
import cv2
import json
import time
import base64
import shutil
import uuid
import traceback
import numpy as np
from typing import List, Dict, Any, Optional
from fastapi import APIRouter, UploadFile, File, HTTPException, Body, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
from backend.app.config import UPLOAD_DIR, SAMPLES_DIR
from backend.app.schemas.analysis import AnalysisResult, SampleVideo, EvaluationMetrics, LiveStreamPayload
from backend.app.services.pipeline import DeepfakeDetectionPipeline
from backend.app.services.evaluation_service import EvaluationService
from backend.ai.metadata.stream_anomaly_detector import StreamAnomalyDetector

router = APIRouter()
pipeline = DeepfakeDetectionPipeline()

# In-memory session cache for fast lookup
SESSION_CACHE: Dict[str, Any] = {}
LIVE_SESSION_BUFFERS: Dict[str, Dict[str, Any]] = {}

AVAILABLE_SAMPLES = [
    SampleVideo(
        id="natural_interview",
        title="Authentic Natural Video",
        category="natural",
        description="Authentic human speaker with natural blink dynamics, coherent lip-sync, and consistent camera sensor noise.",
        filename="sample_natural.mp4",
        duration=5.0
    ),
    SampleVideo(
        id="deepfake_faceswap",
        title="Face-Swap Synthetic Video",
        category="deepfake",
        description="Manipulated video exhibiting high-frequency facial jitter, texture smoothing, boundary seams, and eye asynchrony.",
        filename="sample_deepfake_faceswap.mp4",
        duration=5.0
    ),
    SampleVideo(
        id="deepfake_lipsync",
        title="Audio-Visual Lip-Sync Desync",
        category="deepfake",
        description="Re-enacted talking head with 1.8s audio-to-mouth phase desynchronization and unnatural mouth popping transitions.",
        filename="sample_deepfake_lipsync.mp4",
        duration=5.0
    ),
    SampleVideo(
        id="degraded_natural",
        title="Degraded Quality Video",
        category="degraded",
        description="Low-light compressed video with blocking artifacts, testing ambiguous / suspicious classification stability.",
        filename="sample_degraded.mp4",
        duration=5.0
    )
]

class LiveFrameRequest(BaseModel):
    session_id: str
    data: str  # Base64 encoded JPEG / PNG
    timestamp: Optional[float] = None
    has_audio: Optional[bool] = False

@router.get("/health")
def health_check():
    return {
        "status": "online",
        "service": "DeepGuard Real-Time Deepfake Detection Platform",
        "version": "2.0.0",
        "stages": ["Stage 1 Human/AV", "Stage 2 Forensics", "Stage 3 Stream/Metadata", "Stage 4 XGBoost Fusion"],
        "modes": ["Uploaded Video", "Live Camera", "Screen Share"]
    }

@router.post("/analyze", response_model=AnalysisResult)
async def analyze_video(file: UploadFile = File(...)):
    valid_exts = [".mp4", ".mov", ".webm", ".avi", ".mkv"]
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in valid_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format '{ext}'. Please upload an .mp4, .mov, or .webm video."
        )

    session_id = str(uuid.uuid4())[:8]
    session_dir = UPLOAD_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    input_path = session_dir / f"input{ext}"
    try:
        with open(input_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save video: {str(e)}")

    try:
        result = pipeline.analyze_video(str(input_path), session_id=session_id)
        SESSION_CACHE[session_id] = result
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detection pipeline error: {str(e)}")

@router.get("/session/{session_id}", response_model=AnalysisResult)
def get_session_result(session_id: str):
    if session_id in SESSION_CACHE:
        return SESSION_CACHE[session_id]
    raise HTTPException(status_code=404, detail="Session not found")

@router.get("/samples", response_model=List[SampleVideo])
def list_sample_videos():
    return AVAILABLE_SAMPLES

@router.post("/analyze-sample", response_model=AnalysisResult)
def analyze_sample_video(sample_id: str = Body(..., embed=True)):
    sample = next((s for s in AVAILABLE_SAMPLES if s.id == sample_id), None)
    if not sample:
        raise HTTPException(status_code=404, detail=f"Sample video '{sample_id}' not found.")

    sample_path = SAMPLES_DIR / sample.filename
    if not os.path.exists(sample_path):
        raise HTTPException(status_code=404, detail="Sample video file not found on disk.")

    session_id = f"sample_{sample.id}_{str(uuid.uuid4())[:6]}"
    result = pipeline.analyze_video(str(sample_path), session_id=session_id)
    SESSION_CACHE[session_id] = result
    return result

@router.get("/evaluate", response_model=EvaluationMetrics)
def get_evaluation_metrics():
    return EvaluationService.get_benchmark_metrics()

@router.post("/analyze-live-frame")
def analyze_live_frame_http(payload_req: LiveFrameRequest):
    """
    REST Fallback for live frame analysis (Camera / Screen Share).
    Used if WebSocket is unavailable or reconnecting.
    """
    session_id = payload_req.session_id
    if session_id not in LIVE_SESSION_BUFFERS:
        LIVE_SESSION_BUFFERS[session_id] = {
            "buffer": [],
            "risks": [],
            "anomaly_detector": StreamAnomalyDetector(target_fps=30.0),
            "last_time": time.time()
        }

    sess = LIVE_SESSION_BUFFERS[session_id]
    b64_data = payload_req.data
    if "," in b64_data:
        b64_data = b64_data.split(",", 1)[1]

    try:
        raw_bytes = base64.b64decode(b64_data)
        nparr = np.frombuffer(raw_bytes, np.uint8)
        frame_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            raise ValueError("Failed to decode frame image")

        sess["buffer"].append(frame_bgr)
        if len(sess["buffer"]) > 10:
            sess["buffer"].pop(0)

        ts = payload_req.timestamp or time.time()
        anomaly_res = sess["anomaly_detector"].process_frame(frame_bgr, timestamp=ts, face_detected=True)

        payload = pipeline.analyze_live_window(
            frames_bgr=sess["buffer"],
            timestamp=ts,
            has_audio=bool(payload_req.has_audio),
            recent_risks=sess["risks"]
        )

        return {
            "timestamp": round(payload.timestamp, 2),
            "classification": payload.classification,
            "classification_label": payload.classification_label,
            "manipulation_risk": round(payload.smoothed_risk, 3),
            "raw_risk": round(payload.manipulation_probability, 3),
            "confidence": round(payload.confidence, 3),
            "anomaly": anomaly_res["has_anomaly"],
            "anomaly_status": anomaly_res["status"],
            "anomaly_reason": anomaly_res["anomaly_reason"],
            "stream_fps": anomaly_res["current_fps"],
            "analysis_fps": 5,
            "resolution": anomaly_res["resolution"],
            "stage1": {"risk": round(payload.stage1.get("risk", 0.05), 3)},
            "stage2": {"risk": round(payload.stage2.get("risk", 0.05), 3)},
            "stage3": {"risk": round(payload.stage3.get("risk", 0.02), 3)},
            "signals": payload.signals,
            "quality_gate": payload.quality_gate,
            "landmarks": payload.landmarks,
            "faces": payload.faces or [],
            "top_anomaly": payload.top_anomaly
        }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.websocket("/ws/session/{session_id}")
async def websocket_session_endpoint(websocket: WebSocket, session_id: str):
    """
    High-Speed Real-Time WebSocket for Live Camera and Screen Share Ingestion.
    Streams AI Deepfake Detection & Stream Anomaly Detection results in parallel.
    """
    await websocket.accept()
    frame_buffer: List[np.ndarray] = []
    recent_risks: List[float] = []
    anomaly_detector = StreamAnomalyDetector(target_fps=30.0)
    last_analysis_time = 0.0

    try:
        while True:
            data = await websocket.receive_text()
            msg = json.loads(data)
            msg_type = msg.get("type", "frame")

            if msg_type == "frame":
                b64_data = msg.get("data") or msg.get("frame")
                if b64_data:
                    if "," in b64_data:
                        b64_data = b64_data.split(",", 1)[1]
                    try:
                        raw_bytes = base64.b64decode(b64_data)
                        nparr = np.frombuffer(raw_bytes, np.uint8)
                        frame_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                        if frame_bgr is not None:
                            frame_buffer.append(frame_bgr)
                            if len(frame_buffer) > 10:
                                frame_buffer.pop(0)

                            timestamp = float(msg.get("timestamp", time.time()))
                            has_audio = bool(msg.get("has_audio", False))

                            # Run Feature 3 Stream Anomaly Detection on incoming frame
                            stream_anomaly_res = anomaly_detector.process_frame(
                                frame_bgr, timestamp=timestamp, face_detected=True
                            )

                            current_time = time.time()
                            # Analyze AI deepfake risk at approximately 5 FPS (~every 200ms)
                            if len(frame_buffer) >= 1 and (current_time - last_analysis_time >= 0.18):
                                last_analysis_time = current_time

                                payload = pipeline.analyze_live_window(
                                    frames_bgr=frame_buffer,
                                    timestamp=timestamp,
                                    has_audio=has_audio,
                                    recent_risks=recent_risks
                                )

                                response_dict = {
                                    "timestamp": round(payload.timestamp, 2),
                                    "classification": payload.classification,
                                    "classification_label": payload.classification_label,
                                    "manipulation_risk": round(payload.smoothed_risk, 3),
                                    "raw_risk": round(payload.manipulation_probability, 3),
                                    "confidence": round(payload.confidence, 3),
                                    # Feature 3: Stream Anomaly Detection Output (Separate from Deepfake)
                                    "anomaly": stream_anomaly_res["has_anomaly"],
                                    "anomaly_status": stream_anomaly_res["status"],
                                    "anomaly_reason": stream_anomaly_res["anomaly_reason"],
                                    "stream_fps": stream_anomaly_res["current_fps"],
                                    "analysis_fps": 5,
                                    "resolution": stream_anomaly_res["resolution"],
                                    "stage1": {
                                        "risk": round(payload.stage1.get("risk", 0.05), 3)
                                    },
                                    "stage2": {
                                        "risk": round(payload.stage2.get("risk", 0.05), 3)
                                    },
                                    "stage3": {
                                        "risk": round(payload.stage3.get("risk", 0.02), 3)
                                    },
                                    "signals": {
                                        "face_geometry": round(payload.signals.get("facial_geometry", 0.05), 3),
                                        "temporal": round(payload.signals.get("temporal_consistency", 0.05), 3),
                                        "lip_sync": round(payload.signals.get("lip_sync", 0.05), 3),
                                        "visual_model": round(payload.signals.get("visual_model", 0.05), 3),
                                        "texture": round(payload.signals.get("texture", 0.05), 3),
                                        "noise": round(payload.signals.get("noise", 0.05), 3),
                                        "frequency": round(payload.signals.get("frequency", 0.05), 3)
                                    },
                                    "quality_gate": payload.quality_gate,
                                    "landmarks": payload.landmarks,
                                    "faces": payload.faces or [],
                                    "top_anomaly": payload.top_anomaly
                                }
                                await websocket.send_text(json.dumps(response_dict))
                    except Exception as ex:
                        traceback.print_exc()

            elif msg_type == "ping":
                await websocket.send_text(json.dumps({"type": "pong"}))

    except WebSocketDisconnect:
        pass
    except Exception:
        try:
            await websocket.close()
        except Exception:
            pass
