# DeepGuard — Real-Time Deepfake Detection Platform (Phase 1 MVP)
### SIH 2026 Project: USICT028

DeepGuard is a technically credible, scientifically grounded, and explainable multi-modal AI platform for video manipulation risk assessment and forensics.

---

## 1. Multi-Stage Detection Pipeline

The detection engine processes video streams and files across 3 modular verification stages:

```
                      VIDEO INPUT (.mp4, .mov, .webm / Live RTSP)
                                        ↓
                           Frame & Audio Ingestion
                                        ↓
┌───────────────────────────────────────────────────────────────────────────┐
│ STEP 1 — HUMAN / AV CONSISTENCY                                           │
│ • MediaPipe Face Landmarker (468 3D landmarks & bounding ROI)             │
│ • EAR (Eye Aspect Ratio) & MAR (Mouth Aspect Ratio)                       │
│ • 3D Head Pose Estimation (cv2.solvePnP Pitch, Yaw, Roll)                 │
│ • Temporal Eye Dynamics & Blink Asynchrony                                │
│ • Mouth Movement Velocity & Contour Popping                               │
│ • Audio-Lip Sync (Cross-Correlation & Speech Energy Phase Lag)            │
└─────────────────────────────────────┬─────────────────────────────────────┘
                                      ↓
┌───────────────────────────────────────────────────────────────────────────┐
│ STEP 2 — MEDIA FORENSICS                                                  │
│ • Forensic Texture: Laplacian Variance, LBP Texture Uniformity            │
│ • Forensic Noise: Gaussian/Median Denoising Residual Disparity            │
│ • Forensic Frequency: 2D FFT Power Spectrum & Radial Azimuthal Roll-off   │
│ • Facial Geometry Consistency & Bilateral Symmetry Ratios                │
└─────────────────────────────────────┬─────────────────────────────────────┘
                                      ↓
┌───────────────────────────────────────────────────────────────────────────┐
│ STEP 3 — STREAM & METADATA                                                │
│ • Container Codec (H.264, HEVC, VP9, AV1), FPS, Resolution, Audio Stream  │
│ • Low-weight supporting signal                                            │
└─────────────────────────────────────┬─────────────────────────────────────┘
                                      ↓
                         CALIBRATED RISK FUSION
                                      ↓
               3-LEVEL MANIPULATION RISK VERDICT + TIMELINE
           [LOW RISK ≤35%]  [SUSPICIOUS 35-65%]  [HIGH RISK ≥65%]
```

---

## 2. Quickstart Guide

### Prerequisites
- Python 3.10+ (tested on Python 3.14)
- Node.js 18+ (tested on Node v24)

### Running the Backend
```bash
# Start FastAPI backend server (port 8000)
python run_server.py
```
API Documentation will be available at `http://127.0.0.1:8000/docs`.

### Running the Frontend
```bash
cd frontend
npm run dev
```
Open `http://localhost:5173` in your browser.

### Running Automated Test Suite
```bash
python -m pytest tests/test_detection_pipeline.py -v
```

---

## 3. REST API Endpoints

- `POST /api/analyze`: Multipart video upload (`.mp4`, `.mov`, `.webm`) -> Returns complete multi-stage analysis, timeline, and evidence.
- `GET /api/samples`: List preloaded benchmark verification clips.
- `POST /api/analyze-sample`: Analyze selected benchmark clip.
- `GET /api/evaluate`: Returns quantitative held-out test metrics (Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix).
- `GET /api/health`: Health status.

---

## 4. Phase 2 Live Stream Preparation

The architecture decouples video ingestion via `StreamSource` and `FrameProvider` interfaces (`backend/app/services/video_ingest.py`). Adding live webcam, RTSP, and WebSockets in Phase 2 requires no rewriting of the detection, forensic, or fusion modules.
