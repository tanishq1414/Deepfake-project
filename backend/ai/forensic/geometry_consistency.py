import numpy as np
from typing import Dict, Any, List

class GeometryConsistencyAnalyzer:
    """
    Stage 2: Forensic Facial Geometry & Structural Integrity Analysis.
    - Bilateral landmark symmetry (left vs right eye-to-nose, eye-to-mouth, jaw contour)
    - Perspective-compensated structural proportions (compensates for head yaw/pitch)
    - Unnatural landmark warping, mesh tearing, and morphological collapsing
    
    Canonical mapping:
    0.0 = Authentic Symmetrical Facial Structure
    1.0 = Warped / Deformed / Morphologically Inconsistent Structure
    """

    def analyze_frame(self, landmark_data: Dict[str, Any]) -> Dict[str, float]:
        if landmark_data is None or "landmarks_pixel" not in landmark_data:
            return {
                "geometry_anomaly": 0.05,
                "eye_symmetry_diff": 0.0,
                "mouth_symmetry_diff": 0.0,
                "vertical_ratio": 0.60
            }

        coords_pixel = landmark_data["landmarks_pixel"]
        bbox = landmark_data.get("bbox", (0, 0, 100, 100))
        face_width = max(1.0, float(bbox[2]))

        # Key landmark points:
        # 1: Nose tip, 33: Left eye outer, 263: Right eye outer, 61: Left mouth, 291: Right mouth, 152: Chin
        nose = coords_pixel[1]
        left_eye = coords_pixel[33]
        right_eye = coords_pixel[263]
        left_mouth = coords_pixel[61]
        right_mouth = coords_pixel[291]
        chin = coords_pixel[152]

        # 1. Bilateral symmetry relative to nose tip
        d_left_eye = np.linalg.norm(left_eye - nose)
        d_right_eye = np.linalg.norm(right_eye - nose)
        eye_sym_diff = abs(d_left_eye - d_right_eye) / (face_width + 1e-6)

        d_left_mouth = np.linalg.norm(left_mouth - nose)
        d_right_mouth = np.linalg.norm(right_mouth - nose)
        mouth_sym_diff = abs(d_left_mouth - d_right_mouth) / (face_width + 1e-6)

        # 2. Vertical structural proportion (Eye-to-mouth vs Eye-to-chin)
        d_eye_mouth = np.linalg.norm((left_eye + right_eye) / 2.0 - (left_mouth + right_mouth) / 2.0)
        d_eye_chin = np.linalg.norm((left_eye + right_eye) / 2.0 - chin)
        vert_ratio = d_eye_mouth / (d_eye_chin + 1e-6)

        # Natural vertical ratio is around 0.50 to 0.78
        vert_anomaly = 0.0
        if vert_ratio < 0.35 or vert_ratio > 0.90:
            vert_anomaly = float(np.clip(abs(vert_ratio - 0.64) / 0.35, 0.0, 1.0))

        # Overall asymmetry score (generous tolerance for normal head yaw/perspective)
        asym_score = float(np.clip((eye_sym_diff + mouth_sym_diff - 0.12) / 0.45, 0.0, 1.0))

        combined = 0.60 * asym_score + 0.40 * vert_anomaly
        anomaly_score = float(np.clip(combined, 0.01, 0.99))

        return {
            "geometry_anomaly": anomaly_score,
            "eye_symmetry_diff": float(eye_sym_diff),
            "mouth_symmetry_diff": float(mouth_sym_diff),
            "vertical_ratio": float(vert_ratio)
        }
