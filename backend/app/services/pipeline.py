import os
import time
import uuid
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

from backend.app.config import (
    UPLOAD_DIR,
    MAX_ANALYSIS_FRAMES,
    ANALYSIS_FPS,
    WINDOW_DURATION_SEC,
    WINDOW_STEP_SEC,
    THRESHOLD_LOW_MAX,
    THRESHOLD_HIGH_MIN
)
from backend.app.schemas.analysis import (
    AnalysisResult,
    TimelineWindow,
    EvidenceFrame,
    Stage1Scores,
    Stage2Scores,
    Stage3Scores,
    SignalScores,
    QualityGateScores,
    LiveStreamPayload
)
from backend.app.services.stream_sources import FileStreamSource
from backend.app.services.video_ingest import FrameProvider
from backend.ai.facial.landmarker import FaceLandmarker
from backend.ai.facial.geometry import FacialGeometry
from backend.ai.temporal.lstm_temporal import LSTMTemporalAnalyzer
from backend.ai.temporal.eye_movement import EyeMovementAnalyzer
from backend.ai.temporal.mouth_movement import MouthMovementAnalyzer
from backend.ai.audio.lip_sync import AudioLipSyncAnalyzer
from backend.ai.forensic.xception import XceptionVisualDetector
from backend.ai.forensic.texture import TextureAnalyzer
from backend.ai.forensic.noise import NoiseAnalyzer
from backend.ai.forensic.frequency import FrequencyAnalyzer
from backend.ai.forensic.geometry_consistency import GeometryConsistencyAnalyzer
from backend.ai.metadata.stream_inspector import StreamInspector
from backend.ai.fusion.classifier import RiskFusionClassifier

class DeepfakeDetectionPipeline:
    """
    End-to-End Orchestrator for DeepGuard Multi-Modal Deepfake Detection.
    Coordinates:
    - Quality Gating (Face size, blur, lighting, landmark tracking confidence)
    - Stage 1: Human & AV Consistency (MediaPipe, Geometry, LSTM Temporal, SyncNet Lip-Sync)
    - Stage 2: Media Forensics (XceptionNet, Noise PRNU, 2D FFT, Texture, Bilateral Symmetry)
    - Stage 3: Stream & Container Forensics (FFmpeg/FFprobe)
    - Temporal Window Slicing, Risk Smoothing & Timeline
    - Keyframe Evidence Extraction
    - XGBoost Multi-Modal Risk Fusion
    """

    def __init__(self):
        self.landmarker = FaceLandmarker()
        self.lstm_temporal = LSTMTemporalAnalyzer(fps=ANALYSIS_FPS)
        self.eye_analyzer = EyeMovementAnalyzer(fps=ANALYSIS_FPS)
        self.mouth_analyzer = MouthMovementAnalyzer(fps=ANALYSIS_FPS)
        self.lip_sync_analyzer = AudioLipSyncAnalyzer()
        self.xception_detector = XceptionVisualDetector()
        self.texture_analyzer = TextureAnalyzer()
        self.noise_analyzer = NoiseAnalyzer()
        self.freq_analyzer = FrequencyAnalyzer()
        self.geom_analyzer = GeometryConsistencyAnalyzer()
        self.inspector = StreamInspector()
        self.fusion_classifier = RiskFusionClassifier()

    def check_frame_quality(self, frame_bgr: np.ndarray, detection: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Quality Gate: Checks face presence, resolution, blur, and lighting.
        Protects authentic natural camera feeds from false positives due to environmental degradation.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return {
                "face_detected": False,
                "face_size_ratio": 0.0,
                "blur_score": 0.0,
                "brightness_score": 0.0,
                "quality_verdict": "INSUFFICIENT_EVIDENCE",
                "reason": "Empty video frame."
            }

        h, w, _ = frame_bgr.shape
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        blur = float(np.var(cv2.Laplacian(gray, cv2.CV_64F)))

        if detection is None or not detection.get("detected", False):
            return {
                "face_detected": False,
                "face_size_ratio": 0.0,
                "blur_score": blur,
                "brightness_score": brightness,
                "quality_verdict": "INSUFFICIENT_EVIDENCE",
                "reason": "No face detected in frame."
            }

        bbox = detection["bbox"]
        face_area = bbox[2] * bbox[3]
        total_area = max(1, w * h)
        face_size_ratio = float(face_area / total_area)

        # Quality criteria
        if face_size_ratio < 0.025:
            return {
                "face_detected": True,
                "face_size_ratio": face_size_ratio,
                "blur_score": blur,
                "brightness_score": brightness,
                "quality_verdict": "INSUFFICIENT_EVIDENCE",
                "reason": "Face ROI too small for forensic evaluation (< 2.5% of frame)."
            }

        if brightness < 18.0:
            return {
                "face_detected": True,
                "face_size_ratio": face_size_ratio,
                "blur_score": blur,
                "brightness_score": brightness,
                "quality_verdict": "INSUFFICIENT_EVIDENCE",
                "reason": "Severe underexposure / poor lighting conditions."
            }

        return {
            "face_detected": True,
            "face_size_ratio": face_size_ratio,
            "blur_score": blur,
            "brightness_score": brightness,
            "quality_verdict": "PASS",
            "reason": "Optimal quality."
        }

    def analyze_video(self, video_path: str, session_id: Optional[str] = None) -> AnalysisResult:
        start_time = time.time()
        session_id = session_id or str(uuid.uuid4())[:8]
        filename = os.path.basename(video_path)

        evidence_dir = UPLOAD_DIR / session_id / "evidence"
        evidence_dir.mkdir(parents=True, exist_ok=True)

        # 1. Stage 3 Stream Metadata Inspection
        meta_info = self.inspector.inspect_file(video_path)

        # 2. Audio Extraction
        audio_waveform = self.lip_sync_analyzer.extract_audio_waveform(video_path)
        has_audio = audio_waveform is not None and len(audio_waveform) > 100
        meta_info["lip_sync_status"] = "ANALYZED" if has_audio else "UNAVAILABLE"

        # 3. Frame Ingestion & Per-Frame Forensic Feature Extraction
        source = FileStreamSource(video_path)
        provider = FrameProvider(source, target_fps=ANALYSIS_FPS, max_frames=MAX_ANALYSIS_FRAMES)

        frame_data_list = []
        raw_frames = []
        quality_passes = 0

        for item in provider.stream_frames():
            frame_bgr = item["frame"]
            timestamp = item["timestamp"]
            frame_idx = item["frame_index"]

            # Facial landmarks
            detection = self.landmarker.process_frame(frame_bgr)
            q_gate = self.check_frame_quality(frame_bgr, detection)
            if q_gate["quality_verdict"] == "PASS":
                quality_passes += 1

            frame_entry = {
                "frame_index": frame_idx,
                "timestamp": timestamp,
                "detected": detection is not None and detection.get("detected", False),
                "landmark_data": detection,
                "quality_gate": q_gate
            }

            if frame_entry["detected"]:
                # Geometric features
                geom = FacialGeometry.extract_frame_geometry(detection)
                frame_entry["geometry"] = geom

                # Stage 2 Forensics on face crop
                face_crop = detection.get("face_crop")
                if face_crop is not None and face_crop.size > 100:
                    frame_entry["xception"] = self.xception_detector.extract_deep_visual_features(face_crop)
                    frame_entry["texture"] = self.texture_analyzer.analyze_crop(face_crop)
                    frame_entry["noise"] = self.noise_analyzer.analyze_crop(face_crop)
                    frame_entry["frequency"] = self.freq_analyzer.analyze_crop(face_crop)
                else:
                    frame_entry["xception"] = {"visual_manipulation_prob": 0.05}
                    frame_entry["texture"] = {"texture_anomaly": 0.05}
                    frame_entry["noise"] = {"noise_anomaly": 0.05}
                    frame_entry["frequency"] = {"frequency_anomaly": 0.05}

                # Bilateral symmetry
                frame_entry["geom_symmetry"] = self.geom_analyzer.analyze_frame(detection)

            frame_data_list.append(frame_entry)
            raw_frames.append((timestamp, frame_bgr, detection))

        total_frames = len(frame_data_list)
        detected_frames = [f for f in frame_data_list if f["detected"]]
        face_detection_rate = float(len(detected_frames) / max(1, total_frames))
        face_detected = face_detection_rate > 0.08

        # If no face detected at all
        if not face_detected:
            return self._handle_no_face_detected(
                session_id, filename, meta_info, total_frames, time.time() - start_time
            )

        # 4. Extract Synchronized Audio Energy for Frames
        audio_energies = self.lip_sync_analyzer.compute_audio_energy_per_frame(
            audio_waveform, total_frames, ANALYSIS_FPS
        )

        # 5. Temporal Window Slicing and Risk Timeline Generation
        timeline_windows, window_risks = self._compute_timeline_windows(
            frame_data_list, audio_energies, meta_info
        )

        # 6. Global Signal Aggregation
        global_signals = self._aggregate_global_signals(frame_data_list, audio_energies, meta_info)

        # 7. Quality check summary
        overall_qg = {
            "face_detected": True,
            "face_size_ratio": float(np.mean([f["quality_gate"]["face_size_ratio"] for f in detected_frames])),
            "blur_score": float(np.mean([f["quality_gate"]["blur_score"] for f in frame_data_list])),
            "brightness_score": float(np.mean([f["quality_gate"]["brightness_score"] for f in frame_data_list])),
            "quality_verdict": "PASS" if quality_passes >= max(1, int(total_frames * 0.40)) else "LOW_QUALITY"
        }

        # 8. Final Risk Fusion
        fusion_result = self.fusion_classifier.predict_aggregate(
            global_signals, window_risks, meta_info, quality_gate=overall_qg
        )

        # 9. Evidence Frame Extraction & Keyframe Annotation
        evidence_frames = self._extract_evidence_frames(
            raw_frames, timeline_windows, evidence_dir, session_id
        )

        elapsed = time.time() - start_time

        return AnalysisResult(
            session_id=session_id,
            filename=filename,
            duration=float(meta_info.get("duration", total_frames / ANALYSIS_FPS)),
            fps=float(meta_info.get("fps", 30.0)),
            total_frames=source.get_total_frames() or total_frames,
            analyzed_frames=total_frames,
            has_audio=has_audio,
            face_detected=True,
            face_detection_rate=face_detection_rate,
            quality_gate=fusion_result.get("quality_gate"),
            natural_probability=fusion_result["natural_probability"],
            manipulation_probability=fusion_result["manipulation_probability"],
            confidence=fusion_result["confidence"],
            classification=fusion_result["classification"],
            classification_label=fusion_result["classification_label"],
            stage1=fusion_result["stage1"],
            stage2=fusion_result["stage2"],
            stage3=fusion_result["stage3"],
            signals=fusion_result["signals"],
            timeline=timeline_windows,
            evidence=evidence_frames,
            reasons=fusion_result["reasons"],
            processing_time_sec=float(round(elapsed, 2))
        )

    def analyze_live_window(
        self,
        frames_bgr: List[np.ndarray],
        timestamp: float,
        has_audio: bool = False,
        recent_risks: Optional[List[float]] = None
    ) -> LiveStreamPayload:
        """
        Analyzes a rolling live window (e.g. 2-second window at 5 FPS = 10 frames) from Camera/Screen Share.
        Returns LiveStreamPayload with smoothed risk, multi-face bounding boxes, and MediaPipe landmarks.
        """
        if not frames_bgr:
            return LiveStreamPayload(
                timestamp=timestamp,
                manipulation_probability=0.05,
                smoothed_risk=0.05,
                classification="LOW_MANIPULATION_RISK",
                classification_label="NATURAL / LOW MANIPULATION RISK",
                confidence=0.85,
                stage1={"risk": 0.05},
                stage2={"risk": 0.05},
                stage3={"risk": 0.02},
                signals={"temporal": 0.05, "visual_model": 0.05},
                quality_gate={"quality_verdict": "INSUFFICIENT_EVIDENCE"},
                faces=[]
            )

        detections = []
        geom_vectors = []
        left_ears = []
        right_ears = []
        mars = []
        mouth_widths = []
        texture_scores = []
        noise_scores = []
        freq_scores = []
        xception_scores = []
        geom_sym_scores = []
        landmarks_export = None

        # Multi-face detection on the latest frame
        latest_frame = frames_bgr[-1]
        all_latest_faces = self.landmarker.process_frame_multi_faces(latest_frame)

        for frame in frames_bgr:
            det = self.landmarker.process_frame(frame)
            if det is not None and det.get("detected", False):
                detections.append(det)
                if landmarks_export is None and "landmarks_norm" in det:
                    landmarks_export = det["landmarks_norm"][:, :2].tolist()

                geom = FacialGeometry.extract_frame_geometry(det)
                geom_vectors.append(geom["raw_feature_vector"])
                left_ears.append(geom["left_ear"])
                right_ears.append(geom["right_ear"])
                mars.append(geom["mar"])
                mouth_widths.append(geom["mouth_width"])

                face_crop = det.get("face_crop")
                if face_crop is not None and face_crop.size > 100:
                    xc_res = self.xception_detector.extract_deep_visual_features(face_crop)
                    xception_scores.append(xc_res["visual_manipulation_prob"])
                    texture_scores.append(self.texture_analyzer.analyze_crop(face_crop)["texture_anomaly"])
                    noise_scores.append(self.noise_analyzer.analyze_crop(face_crop)["noise_anomaly"])
                    freq_scores.append(self.freq_analyzer.analyze_crop(face_crop)["frequency_anomaly"])
                    geom_sym_scores.append(self.geom_analyzer.analyze_frame(det)["geometry_anomaly"])

        if len(detections) < 2:
            return LiveStreamPayload(
                timestamp=timestamp,
                manipulation_probability=0.05,
                smoothed_risk=0.05,
                classification="SUSPICIOUS",
                classification_label="INSUFFICIENT EVIDENCE (NO FACE DETECTED)",
                confidence=0.20,
                stage1={"risk": 0.0},
                stage2={"risk": 0.0},
                stage3={"risk": 0.02},
                signals={"temporal": 0.0, "visual_model": 0.0},
                quality_gate={"quality_verdict": "INSUFFICIENT_EVIDENCE"},
                faces=[]
            )

        # Stage 1 Temporal
        temp_res = self.lstm_temporal.analyze_sequence(geom_vectors)
        eye_res = self.eye_analyzer.analyze_sequence(left_ears, right_ears)
        mouth_res = self.mouth_analyzer.analyze_sequence(mars, mouth_widths)

        signals_dict = {
            "facial_geometry": float(temp_res["jitter_score"] * 3.5),
            "eye_movement": float(eye_res["eye_movement_anomaly"]),
            "mouth_movement": float(mouth_res["mouth_movement_anomaly"]),
            "temporal_consistency": float(temp_res["temporal_anomaly"]),
            "lip_sync": 0.05 if not has_audio else 0.08,
            "visual_model": float(np.mean(xception_scores)) if xception_scores else 0.05,
            "texture": float(np.mean(texture_scores)) if texture_scores else 0.05,
            "noise": float(np.mean(noise_scores)) if noise_scores else 0.05,
            "frequency": float(np.mean(freq_scores)) if freq_scores else 0.05,
            "geometry_consistency": float(np.mean(geom_sym_scores)) if geom_sym_scores else 0.05,
            "metadata_support": 0.02
        }

        window_pred = self.fusion_classifier.predict_window(signals_dict)
        raw_risk = window_pred["risk"]

        # Temporal Smoothing over recent history
        if recent_risks is not None:
            recent_risks.append(raw_risk)
            if len(recent_risks) > 5:
                recent_risks.pop(0)
            smoothed_risk = float(np.median(recent_risks))
        else:
            smoothed_risk = raw_risk

        if smoothed_risk <= THRESHOLD_LOW_MAX:
            cls_name = "LOW_MANIPULATION_RISK"
            cls_label = "NATURAL / LOW MANIPULATION RISK"
            conf = float(np.clip(1.0 - (smoothed_risk / THRESHOLD_LOW_MAX), 0.75, 0.98))
        elif smoothed_risk >= THRESHOLD_HIGH_MIN:
            cls_name = "HIGH_MANIPULATION_RISK"
            cls_label = "LIKELY DEEPFAKE / HIGH MANIPULATION RISK"
            conf = float(np.clip((smoothed_risk - THRESHOLD_HIGH_MIN) / (1.0 - THRESHOLD_HIGH_MIN), 0.75, 0.98))
        else:
            cls_name = "SUSPICIOUS"
            cls_label = "SUSPICIOUS / INCONCLUSIVE"
            conf = float(1.0 - 2.0 * abs(smoothed_risk - 0.50))

        # Build per-face payload list
        faces_payload = []
        for i, face_det in enumerate(all_latest_faces):
            f_crop = face_det.get("face_crop")
            face_risk = raw_risk
            if f_crop is not None and f_crop.size > 100:
                xc = self.xception_detector.extract_deep_visual_features(f_crop)["visual_manipulation_prob"]
                tx = self.texture_analyzer.analyze_crop(f_crop)["texture_anomaly"]
                # Adjust individual face risk with its spatial forensic features
                face_risk = float(np.clip(0.60 * raw_risk + 0.25 * xc + 0.15 * tx, 0.02, 0.98))

            risk_pct = int(round(face_risk * 100))
            if face_risk <= THRESHOLD_LOW_MAX:
                f_status = "REAL"
                f_label = f"REAL {risk_pct}%"
                f_color = "#10b981"
            elif face_risk >= THRESHOLD_HIGH_MIN:
                f_status = "AI"
                f_label = f"AI {risk_pct}%"
                f_color = "#ef4444"
            else:
                f_status = "UNCERTAIN"
                f_label = f"UNCERTAIN {risk_pct}%"
                f_color = "#f59e0b"

            lm_norm = face_det.get("landmarks_norm")
            faces_payload.append({
                "face_id": i + 1,
                "bbox": face_det["bbox"],
                "bbox_norm": face_det.get("bbox_norm", [0, 0, 0, 0]),
                "risk": round(face_risk, 3),
                "risk_percent": risk_pct,
                "status": f_status,
                "label": f_label,
                "color": f_color,
                "landmarks": lm_norm[:, :2].tolist() if lm_norm is not None else None
            })

        return LiveStreamPayload(
            timestamp=timestamp,
            manipulation_probability=raw_risk,
            smoothed_risk=smoothed_risk,
            classification=cls_name,
            classification_label=cls_label,
            confidence=conf,
            stage1={"risk": window_pred["stage1_score"]},
            stage2={"risk": window_pred["stage2_score"]},
            stage3={"risk": window_pred["stage3_score"]},
            signals=signals_dict,
            quality_gate={"quality_verdict": "PASS"},
            landmarks=landmarks_export,
            faces=faces_payload,
            top_anomaly=window_pred.get("top_anomaly")
        )

    def _compute_timeline_windows(
        self,
        frames: List[Dict[str, Any]],
        audio_energies: Optional[np.ndarray],
        meta_info: Dict[str, Any]
    ) -> Tuple[List[TimelineWindow], List[float]]:
        """
        Slices frames into rolling temporal windows (e.g. 1.5s window with 0.75s step).
        """
        windows = []
        window_risks = []
        frames_per_window = max(3, int(WINDOW_DURATION_SEC * ANALYSIS_FPS))
        step_frames = max(1, int(WINDOW_STEP_SEC * ANALYSIS_FPS))

        total_frames = len(frames)
        win_idx = 0

        for start_i in range(0, total_frames, step_frames):
            end_i = min(total_frames, start_i + frames_per_window)
            win_frames = frames[start_i:end_i]
            if len(win_frames) < 3:
                break

            det_win_frames = [f for f in win_frames if f["detected"]]
            if len(det_win_frames) < 2:
                continue

            geom_vectors = [f["geometry"]["raw_feature_vector"] for f in det_win_frames]
            left_ears = [f["geometry"]["left_ear"] for f in det_win_frames]
            right_ears = [f["geometry"]["right_ear"] for f in det_win_frames]
            mars = [f["geometry"]["mar"] for f in det_win_frames]
            mouth_widths = [f["geometry"]["mouth_width"] for f in det_win_frames]

            # Stage 1 Temporal & AV
            temp_res = self.lstm_temporal.analyze_sequence(geom_vectors)
            eye_res = self.eye_analyzer.analyze_sequence(left_ears, right_ears)
            mouth_res = self.mouth_analyzer.analyze_sequence(mars, mouth_widths)

            sub_audio = audio_energies[start_i:end_i] if audio_energies is not None else None
            lip_res = self.lip_sync_analyzer.analyze_synchrony(sub_audio, mars, ANALYSIS_FPS)

            # Stage 2 Forensics averages
            xc_score = float(np.mean([f["xception"]["visual_manipulation_prob"] for f in det_win_frames]))
            texture_score = float(np.mean([f["texture"]["texture_anomaly"] for f in det_win_frames]))
            noise_score = float(np.mean([f["noise"]["noise_anomaly"] for f in det_win_frames]))
            freq_score = float(np.mean([f["frequency"]["frequency_anomaly"] for f in det_win_frames]))
            geom_sym_score = float(np.mean([f["geom_symmetry"]["geometry_anomaly"] for f in det_win_frames]))

            signals_dict = {
                "facial_geometry": float(temp_res["jitter_score"] * 3.5),
                "eye_movement": float(eye_res["eye_movement_anomaly"]),
                "mouth_movement": float(mouth_res["mouth_movement_anomaly"]),
                "temporal_consistency": float(temp_res["temporal_anomaly"]),
                "lip_sync": float(lip_res["lip_sync_anomaly"]),
                "visual_model": xc_score,
                "texture": texture_score,
                "noise": noise_score,
                "frequency": freq_score,
                "geometry_consistency": geom_sym_score,
                "metadata_support": float(meta_info.get("metadata_support", 0.05))
            }

            pred = self.fusion_classifier.predict_window(signals_dict)

            start_t = win_frames[0]["timestamp"]
            end_t = win_frames[-1]["timestamp"]
            mins = int(start_t // 60)
            secs = int(start_t % 60)
            label = f"{mins:02d}:{secs:02d}"

            tw = TimelineWindow(
                window_index=win_idx,
                start_time=float(round(start_t, 2)),
                end_time=float(round(end_t, 2)),
                timestamp_label=label,
                risk=pred["risk"],
                stage1_score=pred["stage1_score"],
                stage2_score=pred["stage2_score"],
                stage3_score=pred["stage3_score"],
                status=pred["status"],
                signals=signals_dict,
                top_anomaly=pred["top_anomaly"]
            )
            windows.append(tw)
            window_risks.append(pred["risk"])
            win_idx += 1

        return windows, window_risks

    def _aggregate_global_signals(
        self,
        frames: List[Dict[str, Any]],
        audio_energies: Optional[np.ndarray],
        meta_info: Dict[str, Any]
    ) -> Dict[str, float]:
        det_frames = [f for f in frames if f["detected"]]
        if len(det_frames) < 3:
            return {k: 0.05 for k in self.fusion_classifier.weights}

        geom_vectors = [f["geometry"]["raw_feature_vector"] for f in det_frames]
        left_ears = [f["geometry"]["left_ear"] for f in det_frames]
        right_ears = [f["geometry"]["right_ear"] for f in det_frames]
        mars = [f["geometry"]["mar"] for f in det_frames]
        mouth_widths = [f["geometry"]["mouth_width"] for f in det_frames]

        temp_res = self.lstm_temporal.analyze_sequence(geom_vectors)
        eye_res = self.eye_analyzer.analyze_sequence(left_ears, right_ears)
        mouth_res = self.mouth_analyzer.analyze_sequence(mars, mouth_widths)
        lip_res = self.lip_sync_analyzer.analyze_synchrony(audio_energies, mars, ANALYSIS_FPS)

        xc_score = float(np.mean([f["xception"]["visual_manipulation_prob"] for f in det_frames]))
        texture_score = float(np.mean([f["texture"]["texture_anomaly"] for f in det_frames]))
        noise_score = float(np.mean([f["noise"]["noise_anomaly"] for f in det_frames]))
        freq_score = float(np.mean([f["frequency"]["frequency_anomaly"] for f in det_frames]))
        geom_sym_score = float(np.mean([f["geom_symmetry"]["geometry_anomaly"] for f in det_frames]))

        return {
            "facial_geometry": float(temp_res["jitter_score"] * 3.5),
            "eye_movement": float(eye_res["eye_movement_anomaly"]),
            "mouth_movement": float(mouth_res["mouth_movement_anomaly"]),
            "temporal_consistency": float(temp_res["temporal_anomaly"]),
            "lip_sync": float(lip_res["lip_sync_anomaly"]),
            "visual_model": xc_score,
            "texture": texture_score,
            "noise": noise_score,
            "frequency": freq_score,
            "geometry_consistency": geom_sym_score,
            "metadata_support": float(meta_info.get("metadata_support", 0.05))
        }

    def _extract_evidence_frames(
        self,
        raw_frames: List[Tuple[float, np.ndarray, Optional[Dict[str, Any]]]],
        timeline: List[TimelineWindow],
        evidence_dir: Path,
        session_id: str
    ) -> List[EvidenceFrame]:
        evidence_list = []
        if not raw_frames:
            return evidence_list

        sorted_windows = sorted(timeline, key=lambda w: w.risk, reverse=True)
        candidate_windows = sorted_windows[:3] if len(sorted_windows) >= 3 else sorted_windows

        for win in candidate_windows:
            target_time = (win.start_time + win.end_time) / 2.0
            best_frame_idx, best_item = min(
                enumerate(raw_frames),
                key=lambda x: abs(x[1][0] - target_time)
            )
            timestamp, frame_bgr, detection = best_item

            annotated_frame = frame_bgr.copy()
            if detection is not None and detection.get("detected", False):
                x, y, w, h = detection["bbox"]
                color = (0, 0, 255) if win.risk >= 0.65 else ((0, 200, 255) if win.risk >= 0.35 else (0, 255, 0))
                cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), color, 2)

                coords_pixel = detection.get("landmarks_pixel")
                if coords_pixel is not None:
                    key_indices = [33, 133, 362, 263, 61, 291, 13, 14, 1, 152]
                    for p_idx in key_indices:
                        if p_idx < len(coords_pixel):
                            px, py = int(coords_pixel[p_idx][0]), int(coords_pixel[p_idx][1])
                            cv2.circle(annotated_frame, (px, py), 2, (0, 255, 255), -1)

                risk_pct = int(win.risk * 100)
                label_text = f"RISK: {risk_pct}%"
                cv2.putText(
                    annotated_frame, label_text, (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
                )

            img_filename = f"evidence_{win.window_index}.jpg"
            img_path = evidence_dir / img_filename
            cv2.imwrite(str(img_path), annotated_frame)

            reasons = []
            if win.top_anomaly:
                reasons.append(win.top_anomaly)
            for k, val in win.signals.items():
                if val >= 0.40 and k in self.fusion_classifier.REASON_MAP:
                    reasons.append(f"{self.fusion_classifier.REASON_MAP[k]} ({int(val * 100)}%)")

            if len(reasons) == 0:
                reasons = ["Biometric facial parameters verified in this temporal window."]

            mins = int(timestamp // 60)
            secs = int(timestamp % 60)
            t_label = f"{mins:02d}:{secs:02d}"

            evidence_list.append(EvidenceFrame(
                frame_index=best_frame_idx,
                timestamp=float(round(timestamp, 2)),
                timestamp_label=t_label,
                risk=win.risk,
                image_url=f"/uploads/{session_id}/evidence/{img_filename}",
                reasons=reasons[:3],
                signals=win.signals
            ))

        return evidence_list

    def _handle_no_face_detected(
        self,
        session_id: str,
        filename: str,
        meta_info: Dict[str, Any],
        total_frames: int,
        elapsed: float
    ) -> AnalysisResult:
        zero_signals = SignalScores(
            facial_geometry=0.0, eye_movement=0.0, mouth_movement=0.0, temporal_consistency=0.0,
            lip_sync=0.0, visual_model=0.0, texture=0.0, noise=0.0, frequency=0.0, geometry_consistency=0.0, metadata_support=0.05
        )
        return AnalysisResult(
            session_id=session_id,
            filename=filename,
            duration=float(meta_info.get("duration", 0.0)),
            fps=float(meta_info.get("fps", 30.0)),
            total_frames=total_frames,
            analyzed_frames=total_frames,
            has_audio=False,
            face_detected=False,
            face_detection_rate=0.0,
            quality_gate=QualityGateScores(face_detected=False, face_size_ratio=0.0, blur_score=0.0, brightness_score=0.0, quality_verdict="INSUFFICIENT_EVIDENCE"),
            natural_probability=0.50,
            manipulation_probability=0.50,
            confidence=0.10,
            classification="SUSPICIOUS",
            classification_label="INSUFFICIENT EVIDENCE (NO FACE DETECTED)",
            stage1=Stage1Scores(overall=0.0, facial_geometry=0.0, eye_movement=0.0, mouth_movement=0.0, temporal_consistency=0.0, lip_sync=0.0, lip_sync_status="UNAVAILABLE"),
            stage2=Stage2Scores(overall=0.0, visual_model=0.0, texture=0.0, noise=0.0, frequency=0.0, geometry_consistency=0.0),
            stage3=Stage3Scores(overall=0.05, codec=meta_info.get("codec", "unknown"), fps=meta_info.get("fps", 30.0), resolution=meta_info.get("resolution", "unknown")),
            signals=zero_signals,
            timeline=[],
            evidence=[],
            reasons=["No discernible human face was detected across analyzed video frames."],
            processing_time_sec=float(round(elapsed, 2))
        )
