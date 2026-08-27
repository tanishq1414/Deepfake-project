import cv2
import numpy as np
from typing import Dict, Any, Optional

class NoiseAnalyzer:
    """
    Stage 2: Forensic Sensor Noise Consistency & PRNU Residual Analyzer.
    Extracts high-frequency camera sensor noise residuals: R = |I - Filter(I)|
    Analyzes:
    - Residual variance & energy across authentic skin regions (avoiding anatomical edges)
    - Regional noise consistency between bilateral skin patches (left cheek, right cheek, forehead)
    - Residual distribution Gaussianity (real sensor noise is Gaussian/Poisson; GANs produce non-Gaussian or zero-noise patches)
    - High-frequency sensor noise suppression/over-smoothing detection
    
    Canonical mapping:
    0.0 = Authentic Camera Sensor Noise
    1.0 = Synthetic / Inconsistent / Manipulated Noise Residual
    """

    def analyze_crop(self, face_bgr: np.ndarray, landmark_coords: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        Analyze high-frequency noise residual on facial crop.
        """
        if face_bgr is None or face_bgr.size < 400:
            return {
                "noise_anomaly": 0.08,
                "residual_variance": 4.5,
                "residual_energy": 2.0,
                "spatial_inconsistency": 0.05,
                "non_gaussianity": 0.05
            }

        standard_face = cv2.resize(face_bgr, (160, 160), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(standard_face, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # 1. Extract High-Frequency Noise Residual via Guided / Bilateral Filter
        # Guided filter preserves structural edges and isolates true sensor grain
        smooth = cv2.bilateralFilter(gray.astype(np.uint8), d=5, sigmaColor=25, sigmaSpace=25).astype(np.float32)
        residual = gray - smooth

        h, w = gray.shape

        # 2. Extract Bilateral Pure Skin Patches (Avoiding eye pupils, mouth, and nostril contours)
        # Forehead patch: upper center
        forehead_patch = residual[int(h * 0.12) : int(h * 0.28), int(w * 0.30) : int(w * 0.70)]
        # Left cheek patch: lateral mid-left
        left_cheek_patch = residual[int(h * 0.45) : int(h * 0.70), int(w * 0.12) : int(w * 0.32)]
        # Right cheek patch: lateral mid-right
        right_cheek_patch = residual[int(h * 0.45) : int(h * 0.70), int(w * 0.68) : int(w * 0.88)]
        # Chin patch: lower center
        chin_patch = residual[int(h * 0.78) : int(h * 0.92), int(w * 0.35) : int(w * 0.65)]

        var_fh = float(np.var(forehead_patch)) if forehead_patch.size > 20 else 4.0
        var_lc = float(np.var(left_cheek_patch)) if left_cheek_patch.size > 20 else 4.0
        var_rc = float(np.var(right_cheek_patch)) if right_cheek_patch.size > 20 else 4.0
        var_ch = float(np.var(chin_patch)) if chin_patch.size > 20 else 4.0

        all_skin_vars = [var_fh, var_lc, var_rc, var_ch]
        mean_skin_var = float(np.mean(all_skin_vars))
        std_skin_var = float(np.std(all_skin_vars))

        # 3. Bilateral Skin Noise Consistency
        # In natural camera capture, sensor noise is uniform across all skin regions (low std / mean ratio)
        # In deepfake face swaps, the inner swapped region has differing noise / compression than cheeks
        noise_disparity = std_skin_var / (mean_skin_var + 3.0)
        disparity_anomaly = float(np.clip((noise_disparity - 0.25) / 0.65, 0.0, 1.0))

        # 4. Total Residual Energy & Variance
        global_res_var = float(np.var(residual))
        global_res_energy = float(np.mean(residual ** 2))

        # Zero-noise or synthetic over-smoothing check
        # Complete absence of noise (< 0.05) or extreme noise explosion (> 180) is anomalous
        noise_level_anomaly = 0.0
        if mean_skin_var < 0.08:
            noise_level_anomaly = float(np.clip((0.08 - mean_skin_var) / 0.08, 0.0, 1.0))
        elif mean_skin_var > 150.0:
            noise_level_anomaly = float(np.clip((mean_skin_var - 150.0) / 100.0, 0.0, 1.0))

        # 5. Non-Gaussian Kurtosis Anomaly
        # Authentic photon shot / thermal sensor noise has kurtosis ~ 3.0. Synthesized noise deviates significantly.
        combined_skin_res = np.concatenate([forehead_patch.ravel(), left_cheek_patch.ravel(), right_cheek_patch.ravel()])
        if len(combined_skin_res) > 50 and np.std(combined_skin_res) > 1e-4:
            kurt = float(np.mean(combined_skin_res ** 4) / ((np.mean(combined_skin_res ** 2) + 1e-6) ** 2))
            kurt_anomaly = float(np.clip(abs(kurt - 3.0) / 6.0, 0.0, 1.0))
        else:
            kurt_anomaly = 0.0

        # Combined Calibrated Noise Anomaly Score
        combined_anomaly = 0.50 * disparity_anomaly + 0.30 * noise_level_anomaly + 0.20 * kurt_anomaly
        anomaly_score = float(np.clip(combined_anomaly, 0.01, 0.99))

        return {
            "noise_anomaly": anomaly_score,
            "residual_variance": global_res_var,
            "residual_energy": global_res_energy,
            "spatial_inconsistency": disparity_anomaly,
            "non_gaussianity": kurt_anomaly,
            "mean_skin_noise": mean_skin_var
        }
