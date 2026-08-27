import numpy as np
from typing import List, Dict, Any

class TemporalFacialConsistency:
    def __init__(self, fps: float = 12.0):
        self.fps = max(1.0, fps)

    def analyze_sequence(self, feature_vectors: List[np.ndarray]) -> Dict[str, float]:
        if len(feature_vectors) < 3:
            return {
                "temporal_anomaly": 0.12,
                "velocity_variance": 0.0,
                "jitter_score": 0.0,
                "ocular_instability": 0.0,
                "pose_instability": 0.0
            }

        mat = np.array(feature_vectors)
        deltas = np.diff(mat, axis=0)
        accelerations = np.diff(deltas, axis=0) if len(deltas) > 1 else deltas

        geom_deltas = deltas[:, :4]
        geom_accels = accelerations[:, :4]
        pose_deltas = deltas[:, 4:]

        geom_jitter = float(np.mean(np.abs(geom_accels)))
        ocular_variance = float(np.std(mat[:, 0]))
        pose_speed = float(np.mean(np.linalg.norm(pose_deltas, axis=1)))
        velocity_std = float(np.mean(np.std(geom_deltas, axis=0)))

        jitter_component = np.clip(geom_jitter / 0.12, 0.0, 1.0)
        ocular_component = np.clip(ocular_variance / 0.06, 0.0, 1.0)
        vel_component = np.clip(velocity_std / 0.09, 0.0, 1.0)

        anomaly_score = float(0.40 * jitter_component + 0.35 * ocular_component + 0.25 * vel_component)

        return {
            "temporal_anomaly": float(np.clip(anomaly_score, 0.0, 1.0)),
            "velocity_variance": float(velocity_std),
            "jitter_score": float(geom_jitter),
            "ocular_instability": float(ocular_variance),
            "pose_instability": float(pose_speed)
        }
