# Implementation Plan — SIH 2026 USICT028: Real-Time Deepfake Detection Platform (Phase 1 MVP)

Build a fully functional, scientifically grounded, and explainable **Deepfake Detection MVP (DeepGuard)** that analyzes real/manipulated video inputs, extracts multi-modal forensic signals across 3 verification stages, fuses them using calibrated ML models, and outputs a 3-tier manipulation risk classification with an interactive timeline and visual evidence.

---

## 1. Architecture Overview

The system follows a modular, decoupled architecture where stream ingestion, signal extractors, fusion classifiers, and presentation layers communicate through strict data schemas.

```
                    ┌────────────────────────────┐
                    │ Video Input / StreamSource │ (.mp4, .mov, .webm / future RTSP)
                    └─────────────┬──────────────┘
                                  │
                       ┌──────────┴──────────┐
                       │    FrameProvider    │ (Extract frames + audio track)
                       └──────────┬──────────┘
                                  │
         ┌────────────────────────┼────────────────────────┐
         │                        │                        │
         ▼                        ▼                        ▼
┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│     STAGE 1      │    │     STAGE 2      │    │     STAGE 3      │
│ Human / AV Sync  │    │ Media Forensics  │    │ Stream/Metadata  │
├──────────────────┤    ├──────────────────┤    ├──────────────────┤
│• MediaPipe Mesh  │    │• Texture Variance│    │• Codec/Container │
│• EAR & MAR       │    │• Noise Residual  │    │• FPS/Bitrate     │
│• 3D Head Pose    │    │• 2D FFT Spectrum │    │• Audio Codec     │
│• Eye Jitter      │    │• Symmetry/Geom   │    │• Low-weight flag │
│• Mouth Velocity  │    └─────────┬────────┘    └─────────┬────────┘
│• Audio-Lip Sync  │              │                       │
└────────┬─────────┘              │                       │
         │                        │                       │
         └────────────────────────┼───────────────────────┘
                                  │
                                  ▼
                    ┌────────────────────────────┐
                    │   Risk Fusion Classifier   │
                    │  (Calibrated LR / RF / IF) │
                    └─────────────┬──────────────┘
                                  │
               ┌──────────────────┴──────────────────┐
               │                                     │
               ▼                                     ▼
     ┌──────────────────┐                  ┌──────────────────┐
     │ 3-Level Verdict  │                  │  Explainability  │
     │ LOW / SUSPICIOUS │                  │ Evidence Frames  │
     │ / HIGH RISK      │                  │ + Risk Timeline  │
     └──────────────────┘                  └──────────────────┘
```

---

## 2. Proposed Changes

### Backend & AI Detection Engine (`backend/`)

#### 1. Ingestion & Preprocessing Layer (`backend/app/services/video_ingest.py`)
- Define `StreamSource` and `FrameProvider` interfaces for file uploads and future live RTSP/Webcam stream ingestion.
- Extract frames at uniform sampling rates (e.g., 10–15 fps for forensic efficiency).
- Extract synchronized audio waveforms (via `imageio-ffmpeg` / FFmpeg) and compute aligned audio RMS / spectral envelope.
- Cache extracted frames and audio in isolated session folders (`backend/data/uploads/{session_id}/`).

#### 2. Stage 1: Human / Audio-Visual Consistency (`backend/ai/facial/`, `backend/ai/temporal/`, `backend/ai/audio/`)
- **Facial Landmarker (`landmarker.py`)**: MediaPipe Face Mesh to extract 468/478 landmarks per frame with face bounding box detection.
- **Facial Geometry (`geometry.py`)**:
  - Eye Aspect Ratio (EAR) & Mouth Aspect Ratio (MAR).
  - Inter-pupillary distance normalized by facial width.
  - 3D Head Pose estimation via `cv2.solvePnP` using canonical 3D facial model points (Pitch, Yaw, Roll).
- **Eye & Mouth Dynamics (`eye_movement.py`, `mouth_movement.py`)**:
  - Temporal velocity, acceleration, and micro-jitter analysis over rolling sliding windows (1.5s–2.0s).
  - Statistical anomaly detection (Mahalanobis distance & Isolation Forest) on delta vectors across consecutive frames.
- **Audio-Lip Synchronization (`lip_sync.py`)**:
  - Cross-correlation between acoustic speech envelope (volume / bandpass energy) and Mouth Aspect Ratio (MAR) velocity.
  - Generates `lip_sync_anomaly` based on lag offset, phase coherence, and silence-to-mouth movement discrepancy.

#### 3. Stage 2: Media Forensics (`backend/ai/forensic/`)
- **Texture Analysis (`texture.py`)**:
  - Laplacian variance, Local Binary Patterns (LBP) histogram divergence, and Sobel gradient magnitude on cropped face ROI vs. background.
- **Noise Consistency (`noise.py`)**:
  - Denoising residual analysis (Gaussian/Median filtered difference image `I - D(I)`).
  - Calculates local noise variance, high-frequency residual energy, and noise distribution uniformity across face boundaries.
- **Frequency Analysis (`frequency.py`)**:
  - 2D Fast Fourier Transform (FFT) on normalized face regions.
  - Radial power spectrum distribution (azimuthal average) to detect unnatural frequency roll-off and grid artifacts common in GANs/diffusion upscalers.
- **Facial Geometry Consistency (`geometry_consistency.py`)**:
  - Bilateral facial landmark symmetry ratios and structural stability over time.

#### 4. Stage 3: Stream & Metadata Inspection (`backend/ai/metadata/`)
- Extract video codec, audio codec, container format, pixel format, frame rate stability, and creation tags using `ffprobe`.
- Produces a low-weight auxiliary score without falsely flagging re-encoded natural videos.

#### 5. Risk Fusion & Evidence Engine (`backend/ai/fusion/`)
- **Feature Normalizer & Calibrated Classifier (`classifier.py`)**:
  - Aggregates per-window and global feature vectors:
    `[facial_geom_var, ear_mar_jitter, head_pose_velocity, eye_anomaly, mouth_anomaly, lip_sync_anomaly, texture_score, noise_residual_energy, fft_high_freq_ratio, geometry_symmetry, stream_flags]`
  - Calibrated Logistic Regression + Random Forest classifier outputting probabilities:
    - `0.00 – 0.35`: **LOW MANIPULATION RISK** (Natural)
    - `0.35 – 0.65`: **SUSPICIOUS / INCONCLUSIVE**
    - `0.65 – 1.00`: **HIGH MANIPULATION RISK** (Deepfake)
- **Temporal Risk Timeline**:
  - Computes risk and stage scores across rolling 1–2 second time windows.
- **Explainable Evidence Generator**:
  - Captures keyframes at peaks of manipulation risk, annotates with landmark overlay and bounding box, and computes specific anomaly contribution tags (e.g., *"Temporal facial inconsistency (84%)"*, *"High-frequency spectral artifact (79%)"*, *"Audio-visual desynchronization"*).

#### 6. Benchmark & Training Pipeline (`backend/ai/fusion/trainer.py`, `backend/app/services/evaluation_service.py`)
- Includes a synthetic & authentic video feature extraction tool and pre-trained calibrated model weights.
- Provides `/api/evaluate` endpoint to output real quantitative metrics: Accuracy, Precision, Recall, F1 Score, ROC-AUC, FPR, FNR on held-out test splits.

#### 7. REST API Endpoints (`backend/app/api/routes.py`)
- `POST /api/analyze`: Multipart video upload -> asynchronous/synchronous analysis pipeline -> returns analysis session ID + full result payload.
- `GET /api/session/{id}`: Fetch status / cached result of an analysis run.
- `GET /api/samples`: List preloaded natural and deepfake sample videos for instant demo verification.
- `POST /api/analyze-sample`: Trigger analysis on a preloaded sample video.
- `GET /api/evaluate`: Returns benchmark metrics on evaluation dataset.
- `GET /api/health`: Health status.

---

### Frontend Dashboard (`frontend/`)

Clean, sober, and professional UI built with **React**, **Vite**, **Tailwind CSS**, and **Recharts**.

#### Components:
1. **Header & Mode Switcher (`Header.jsx`)**: System title "DeepGuard — AI Media Verification", system status badge, and Evaluation Benchmark toggle.
2. **Video Ingestion Panel (`VideoUploader.jsx`)**:
   - Drag-and-drop video upload (`.mp4`, `.mov`, `.webm`).
   - Quick-select pre-loaded demo videos (Natural Interview, Face-swapped Deepfake, Lip-synced Deepfake, Degraded Quality).
3. **Verdict Header (`VerdictCard.jsx`)**:
   - Prominent, sober risk status badge (🟢 Low Risk / 🟡 Suspicious / 🔴 High Risk).
   - Calibrated manipulation risk percentage meter.
4. **Verification Stages Breakdown (`StageBreakdown.jsx`)**:
   - Stage 1: Human / AV Consistency (Score + breakdown).
   - Stage 2: Media Forensics (Score + breakdown).
   - Stage 3: Stream / Metadata (Score + details).
5. **Signal Analysis Matrix (`SignalAnalysis.jsx`)**:
   - Progress meters and radar chart for: Facial Geometry, Eye Dynamics, Mouth Dynamics, Lip-Sync, Texture Variance, Noise Residual, Frequency Spectrum.
6. **Interactive Risk Timeline (`RiskTimeline.jsx`)**:
   - Recharts Area/Line chart of windowed risk scores over video duration.
   - Synchronized video scrubber showing frame preview and risk at any second.
7. **Flagged Evidence & Anomaly Explanations (`EvidenceViewer.jsx`)**:
   - Keyframe gallery at peak anomaly moments.
   - Detailed bulleted explanations of why each window was flagged.
8. **Metadata & Stream Inspector (`MetadataInspector.jsx`)**:
   - Codec, resolution, fps, audio encoding, container integrity.
9. **Evaluation Benchmark Modal (`EvaluationModal.jsx`)**:
   - Displays held-out test set metrics (Confusion Matrix, Precision, Recall, F1, ROC-AUC, FPR/FNR).

---

## 3. Verification Plan

### Automated Testing
- Unit tests for all signal extractors:
  - `pytest tests/test_stage1_facial.py` (Landmark extraction, EAR/MAR calculation, pose estimation)
  - `pytest tests/test_stage1_audio.py` (Audio extraction, RMS correlation, lip sync)
  - `pytest tests/test_stage2_forensics.py` (Texture, noise residual, 2D FFT)
  - `pytest tests/test_fusion.py` (Classifier prediction ranges, thresholding, calibrated probabilities)
- API integration tests:
  - `pytest tests/test_api.py` (`/api/analyze`, `/api/samples`, `/api/evaluate`)

### Verification Scenarios (Phase 1 Success Criteria)
1. **Test 1 — Natural Video**:
   - Process natural video -> Verify prediction is **LOW MANIPULATION RISK** (0.00 - 0.35), stage 1 and stage 2 forensic scores remain baseline.
2. **Test 2 — Known Deepfake Video**:
   - Process manipulated video -> Verify prediction is **HIGH MANIPULATION RISK** (0.65 - 1.00), anomaly reasons correctly identify facial inconsistency/texture/lip sync desync.
3. **Test 3 — Difficult / Degraded Video**:
   - Process compressed/noisy video -> Verify system predicts **SUSPICIOUS / INCONCLUSIVE** rather than producing spurious 100% false alarms.
4. **Browser & UI Verification**:
   - Load dashboard via Vite dev server, upload videos, scrub through timeline, view evidence frames and benchmark metrics.
