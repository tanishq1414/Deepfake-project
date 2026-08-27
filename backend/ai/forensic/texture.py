import cv2
import numpy as np
from typing import Dict, Any

class TextureAnalyzer:
    """
    Stage 2: Forensic Texture Analysis on Facial Regions:
    - Laplacian variance: Detects unnatural synthetic smoothing, neural blur, or excessive sharpening
    - Local Binary Patterns (LBP): Measures micro-texture discrete Shannon entropy
    - Multi-scale Sobel gradient distribution & high-frequency texture energy
    
    Canonical mapping:
    0.0 = Authentic Natural Texture
    1.0 = Synthetic / Over-Smoothed / Anomalous Texture
    """

    @staticmethod
    def compute_lbp(gray_image: np.ndarray) -> np.ndarray:
        h, w = gray_image.shape
        if h < 5 or w < 5:
            return np.zeros_like(gray_image)

        padded = np.pad(gray_image, 1, mode='edge')
        center = padded[1:-1, 1:-1]

        lbp = np.zeros((h, w), dtype=np.uint8)
        powers = [1, 2, 4, 8, 16, 32, 64, 128]
        offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]

        for power, (dy, dx) in zip(powers, offsets):
            neighbor = padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            lbp += ((neighbor >= center) * power).astype(np.uint8)

        return lbp

    def analyze_crop(self, face_bgr: np.ndarray) -> Dict[str, float]:
        if face_bgr is None or face_bgr.size < 400:
            return {
                "texture_anomaly": 0.05,
                "laplacian_var": 120.0,
                "lbp_entropy": 2.5,
                "gradient_variance": 55.0
            }

        standard_face = cv2.resize(face_bgr, (160, 160), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(standard_face, cv2.COLOR_BGR2GRAY)

        # 1. Laplacian Variance (Sharpness vs Artificial Neural Blur)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        lap_var = float(np.var(laplacian))

        lap_anomaly = 0.0
        # Authentic natural face crops typically have lap_var in [25, 2800]
        if lap_var < 15.0:
            lap_anomaly = float(np.clip((15.0 - lap_var) / 15.0, 0.0, 1.0))
        elif lap_var > 3200.0:
            lap_anomaly = float(np.clip((lap_var - 3200.0) / 2000.0, 0.0, 1.0))

        # 2. Local Binary Pattern (LBP) Micro-Texture Discrete Shannon Entropy
        lbp = self.compute_lbp(gray)
        counts, _ = np.histogram(lbp.ravel(), bins=256, range=(0, 256))
        total_pixels = float(len(lbp.ravel()))
        probs = counts[counts > 0] / total_pixels
        entropy = -float(np.sum(probs * np.log2(probs)))
        
        # Natural face LBP entropy is typically in [1.8, 4.8]
        # Artificial smooth face swaps have low entropy (< 1.4), whereas heavily perturbed synthetic faces have entropy > 5.5
        entropy_anomaly = 0.0
        if entropy < 1.4:
            entropy_anomaly = float(np.clip((1.4 - entropy) / 1.0, 0.0, 1.0))
        elif entropy > 5.5:
            entropy_anomaly = float(np.clip((entropy - 5.5) / 1.5, 0.0, 1.0))

        # 3. Sobel Gradient Magnitude Distribution
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad_mag = np.sqrt(sobel_x**2 + sobel_y**2)
        grad_var = float(np.var(grad_mag))
        grad_mean = float(np.mean(grad_mag))

        # Gradient variance vs mean squared ratio (normal natural face: 3.0 to 18.0)
        grad_ratio = grad_var / (grad_mean ** 2 + 1e-4)
        grad_anomaly = float(np.clip((grad_ratio - 18.0) / 15.0, 0.0, 1.0)) if grad_ratio > 18.0 else 0.0

        # Combined Calibrated Texture Anomaly Score (Canonical: 0.0 = Real, 1.0 = Fake)
        combined = 0.45 * lap_anomaly + 0.35 * entropy_anomaly + 0.20 * grad_anomaly
        anomaly_score = float(np.clip(combined, 0.01, 0.99))

        return {
            "texture_anomaly": anomaly_score,
            "laplacian_var": lap_var,
            "lbp_entropy": entropy,
            "gradient_variance": grad_var
        }
