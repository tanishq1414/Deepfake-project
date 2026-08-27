import numpy as np
from typing import List, Dict, Any

class MouthMovementAnalyzer:
    def __init__(self, fps: float = 12.0):
        self.fps = max(1.0, fps)

    def analyze_sequence(self, mars: List[float], mouth_widths: List[float]) -> Dict[str, float]:
        n = len(mars)
        if n < 4:
            return {
                "mouth_movement_anomaly": 0.12,
                "jitter": 0.0,
                "pop_score": 0.0,
                "width_instability": 0.0,
                "mar_mean": 0.2,
                "mar_std": 0.05
            }

        mar_arr = np.array(mars, dtype=np.float32)
        width_arr = np.array(mouth_widths, dtype=np.float32)

        vel = np.diff(mar_arr)
        accel = np.diff(vel) if len(vel) > 1 else vel

        jitter = float(np.mean(np.abs(accel)))
        jitter_score = float(np.clip(jitter / 0.16, 0.0, 1.0))

        extreme_jumps = float(np.sum(np.abs(vel) > 0.28)) / max(1, n)
        pop_score = float(np.clip(extreme_jumps * 4.0, 0.0, 1.0))

        width_var = float(np.std(width_arr))
        width_instability = float(np.clip(width_var / 0.12, 0.0, 1.0))

        combined = 0.40 * jitter_score + 0.35 * pop_score + 0.25 * width_instability
        anomaly_score = float(np.clip(combined, 0.0, 1.0))

        return {
            "mouth_movement_anomaly": anomaly_score,
            "jitter": jitter_score,
            "pop_score": pop_score,
            "width_instability": width_instability,
            "mar_mean": float(np.mean(mar_arr)),
            "mar_std": float(np.std(mar_arr))
        }
