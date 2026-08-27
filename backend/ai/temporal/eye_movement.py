import numpy as np
from typing import List, Dict, Any

class EyeMovementAnalyzer:
    """
    Stage 1: Temporal Eye Dynamics & Blink Consistency Analyzer.
    - Eye Aspect Ratio (EAR) fluctuations over temporal windows
    - Left-to-right eye blink synchrony (detects asynchronous twitching in frame-by-frame deepfakes)
    - Micro-tremor / unnatural coordinate jitter
    - Physiological blink morphology (natural blink duration ~100-300ms vs 1-frame synthetic collapses)
    
    Canonical mapping:
    0.0 = Authentic Natural Eye Dynamics
    1.0 = Asynchronous / Anomalous / Synthetic Eye Flashing
    """

    def __init__(self, fps: float = 12.0):
        self.fps = max(1.0, fps)

    def analyze_sequence(self, left_ears: List[float], right_ears: List[float]) -> Dict[str, float]:
        n = len(left_ears)
        if n < 4:
            return {
                "eye_movement_anomaly": 0.05,
                "asynchrony_score": 0.0,
                "ear_variance": 0.0,
                "jitter": 0.0
            }

        l_arr = np.array(left_ears, dtype=np.float32)
        r_arr = np.array(right_ears, dtype=np.float32)
        avg_ear = (l_arr + r_arr) / 2.0

        dynamic_range = float(np.max(avg_ear) - np.min(avg_ear))

        # 1. Blink Asynchrony: Only evaluated when active dynamic eye movement occurs (dynamic_range > 0.08)
        asynchrony = 0.0
        corr = 1.0
        if dynamic_range > 0.08 and np.std(l_arr) > 0.02 and np.std(r_arr) > 0.02:
            corr_mat = np.corrcoef(l_arr, r_arr)
            corr = float(corr_mat[0, 1])
            if not np.isnan(corr):
                # Authentic blinks have strong left-right correlation (> 0.75)
                if corr < 0.60:
                    asynchrony = float(np.clip((0.60 - corr) / 0.80, 0.0, 1.0))

        # 2. EAR Second Difference (Unnatural High-Frequency Landmark Jitter)
        diff2 = np.diff(avg_ear, n=2)
        jitter = float(np.mean(np.abs(diff2))) if len(diff2) > 0 else 0.0
        # Natural eye tracking has jitter in [0.005, 0.035]. Deepfakes jump with jitter > 0.085
        jitter_score = float(np.clip((jitter - 0.045) / 0.08, 0.0, 1.0))

        # 3. Unphysical 1-Frame Micro-Blink Collapses (e.g. 1-frame 80% collapse then instant jump)
        diff1 = np.abs(np.diff(avg_ear))
        extreme_jumps = float(np.sum(diff1 > 0.22)) / max(1, n)
        jump_score = float(np.clip((extreme_jumps - 0.05) / 0.20, 0.0, 1.0)) if extreme_jumps > 0.05 else 0.0

        # Combined Calibrated Eye Anomaly Score (Canonical: 0.0 = Real, 1.0 = Fake)
        combined = 0.45 * asynchrony + 0.35 * jitter_score + 0.20 * jump_score
        anomaly_score = float(np.clip(combined, 0.01, 0.99))

        return {
            "eye_movement_anomaly": anomaly_score,
            "asynchrony_score": asynchrony,
            "ear_variance": float(np.var(avg_ear)),
            "jitter": jitter_score,
            "correlation": corr
        }
