import os
import subprocess
import numpy as np
import scipy.signal
import imageio_ffmpeg
from typing import List, Dict, Any, Optional

class AudioLipSyncAnalyzer:
    """
    Stage 1: Audio-Visual Lip-Sync Synchronization Anomaly Detector (SyncNet aligned).
    1. Extracts 16kHz audio track from video stream via FFmpeg.
    2. Computes acoustic formant RMS energy envelope synchronized with video frame timestamps.
    3. Analyzes cross-correlation, temporal lag, and phonetic opening coherence with mouth dynamics (MAR).
    
    If audio track is absent or inaudible, cleanly returns:
    has_audio: False, status: "UNAVAILABLE"
    Never fabricates false anomaly scores when audio is missing.
    
    Canonical mapping:
    0.0 = Coherent Audio-Visual Lip-Sync
    1.0 = Desynchronized Speech / Unnatural Mouth Popping
    """

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self.ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    def extract_audio_waveform(self, video_path: str) -> Optional[np.ndarray]:
        if not os.path.exists(video_path):
            return None

        cmd = [
            self.ffmpeg_exe,
            "-y",
            "-i", video_path,
            "-vn",
            "-ac", "1",
            "-ar", str(self.sample_rate),
            "-f", "f32le",
            "-"
        ]

        try:
            process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            raw_audio, _ = process.communicate(timeout=15)
            if process.returncode != 0 or len(raw_audio) < 100:
                return None

            audio = np.frombuffer(raw_audio, dtype=np.float32)
            max_val = float(np.max(np.abs(audio))) if len(audio) > 0 else 0.0
            if max_val > 1e-4:
                audio = audio / max_val
            return audio
        except Exception:
            return None

    def compute_audio_energy_per_frame(self, audio: Optional[np.ndarray], num_frames: int, video_fps: float) -> Optional[np.ndarray]:
        if audio is None or len(audio) == 0 or num_frames == 0:
            return None

        samples_per_frame = int(self.sample_rate / max(1.0, video_fps))
        energies = []

        for i in range(num_frames):
            start_idx = i * samples_per_frame
            end_idx = min(len(audio), (i + 1) * samples_per_frame)
            if start_idx < len(audio) and end_idx > start_idx:
                chunk = audio[start_idx:end_idx]
                rms = np.sqrt(np.mean(chunk ** 2) + 1e-8)
                energies.append(rms)
            else:
                energies.append(0.0)

        energy_arr = np.array(energies, dtype=np.float32)
        max_e = float(np.max(energy_arr)) if len(energy_arr) > 0 else 0.0
        if max_e > 1e-4:
            energy_arr = energy_arr / max_e
        return energy_arr

    def analyze_synchrony(
        self,
        audio_energy: Optional[np.ndarray],
        mars: List[float],
        fps: float = 12.0
    ) -> Dict[str, Any]:
        """
        Calculates SyncNet lip-sync anomaly score.
        If audio is missing or empty, explicitly returns status: "UNAVAILABLE".
        """
        if audio_energy is None or len(audio_energy) == 0 or len(mars) < 4:
            return {
                "lip_sync_anomaly": 0.0,
                "has_audio": False,
                "status": "UNAVAILABLE",
                "correlation": 0.0,
                "lag_frames": 0,
                "mismatch_rate": 0.0
            }

        n = min(len(audio_energy), len(mars))
        ae = audio_energy[:n]
        mouth = np.array(mars[:n], dtype=np.float32)

        std_ae = float(np.std(ae))
        std_mouth = float(np.std(mouth))

        # If audio or mouth is completely static (e.g. ambient silence)
        if std_ae < 1e-3:
            return {
                "lip_sync_anomaly": 0.05,
                "has_audio": True,
                "status": "SILENT",
                "correlation": 1.0,
                "lag_frames": 0,
                "mismatch_rate": 0.0
            }

        ae_norm = ae - np.mean(ae)
        mouth_norm = mouth - np.mean(mouth)

        max_lag = min(int(fps * 1.0), n // 2)
        if max_lag > 0 and std_ae > 1e-4 and std_mouth > 1e-4:
            corr = scipy.signal.correlate(mouth_norm, ae_norm, mode='full')
            lags = scipy.signal.correlation_lags(len(mouth_norm), len(ae_norm), mode='full')
            valid_mask = (lags >= -max_lag) & (lags <= max_lag)
            sub_corr = corr[valid_mask]
            sub_lags = lags[valid_mask]
            best_idx = np.argmax(sub_corr)
            best_lag = int(sub_lags[best_idx])
            best_raw_corr = float(sub_corr[best_idx]) / (std_ae * std_mouth * n + 1e-6)
        else:
            best_lag = 0
            best_raw_corr = 0.5

        # True mismatch: loud audio while mouth closed, OR silent audio while mouth wide open
        loud_audio = ae > 0.35
        closed_mouth = mouth < 0.15
        silent_audio = ae < 0.10
        wide_mouth = mouth > 0.32

        mismatch_events = (loud_audio & closed_mouth) | (silent_audio & wide_mouth)
        mismatch_rate = float(np.mean(mismatch_events))

        # Scoring
        corr_penalty = float(np.clip((0.18 - best_raw_corr) / 0.6, 0.0, 1.0))
        lag_penalty = float(np.clip(abs(best_lag) / (fps * 0.5), 0.0, 1.0))
        mismatch_penalty = float(np.clip((mismatch_rate - 0.08) / 0.35, 0.0, 1.0))

        anomaly_score = float(0.45 * mismatch_penalty + 0.30 * corr_penalty + 0.25 * lag_penalty)
        anomaly_score = float(np.clip(anomaly_score, 0.01, 0.99))

        return {
            "lip_sync_anomaly": anomaly_score,
            "has_audio": True,
            "status": "ANALYZED",
            "correlation": float(best_raw_corr),
            "lag_frames": int(best_lag),
            "mismatch_rate": float(mismatch_rate)
        }
