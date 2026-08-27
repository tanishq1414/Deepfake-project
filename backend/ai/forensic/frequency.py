import cv2
import numpy as np
from typing import Dict, Any

class FrequencyAnalyzer:
    """
    Stage 2: Forensic Frequency Domain Analysis via 2D Fast Fourier Transform (FFT).
    - Computes 2D log magnitude power spectrum of face ROI.
    - Extracts 1D radial (azimuthal) power profile across frequency bands.
    - Measures 1/f natural power-law decay slope.
    - Identifies periodic spectral spikes and checkerboard artifacts from GAN / diffusion upsamplers.
    
    Canonical mapping:
    0.0 = Authentic Natural Frequency Spectrum
    1.0 = Synthetic / Periodic Artifacts / Abnormal Spectral Roll-off
    """

    @staticmethod
    def radial_profile(data: np.ndarray, center: tuple) -> np.ndarray:
        y, x = np.indices(data.shape)
        r = np.sqrt((x - center[0])**2 + (y - center[1])**2).astype(np.int32)

        max_r = int(np.min(center))
        r_flat = r.ravel()
        data_flat = data.ravel()

        valid = r_flat < max_r
        tbin = np.bincount(r_flat[valid], data_flat[valid])
        nr = np.bincount(r_flat[valid])
        radial_prof = tbin / np.maximum(nr, 1)
        return radial_prof

    def analyze_crop(self, face_bgr: np.ndarray) -> Dict[str, float]:
        if face_bgr is None or face_bgr.size < 400:
            return {
                "frequency_anomaly": 0.08,
                "high_freq_ratio": 0.20,
                "spectral_slope": -1.2,
                "peak_artifact_score": 0.0
            }

        standard_face = cv2.resize(face_bgr, (128, 128), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(standard_face, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # 2D FFT with 2D Hanning window to eliminate boundary spectral leakage
        h, w = gray.shape
        window = np.hanning(h)[:, None] * np.hanning(w)[None, :]
        windowed_gray = gray * window

        f_transform = np.fft.fft2(windowed_gray)
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = np.abs(f_shift)
        power_spectrum = np.log1p(magnitude_spectrum ** 2)

        center = (w // 2, h // 2)
        rad_profile = self.radial_profile(power_spectrum, center)

        if len(rad_profile) < 10:
            return {
                "frequency_anomaly": 0.08,
                "high_freq_ratio": 0.20,
                "spectral_slope": -1.2,
                "peak_artifact_score": 0.0
            }

        n = len(rad_profile)
        low_band = np.mean(rad_profile[: n // 4])
        mid_band = np.mean(rad_profile[n // 4 : 2 * n // 3])
        high_band = np.mean(rad_profile[2 * n // 3 :])

        high_freq_ratio = float(high_band / (mid_band + 1e-6))

        # Natural photographic images follow standard 1/f spectral roll-off (decay ~ 8.0 to 14.5)
        freq_decay = float(low_band - high_band)
        decay_anomaly = 0.0
        if freq_decay > 17.5:
            # Severe synthetic smoothing / artificial high-frequency suppression
            decay_anomaly = float(np.clip((freq_decay - 17.5) / 5.0, 0.0, 1.0))
        elif freq_decay < 4.0:
            # Excessive synthetic high-frequency noise injection
            decay_anomaly = float(np.clip((4.0 - freq_decay) / 3.5, 0.0, 1.0))

        # Periodic Artifacts (Transposed convolution checkerboard artifacts produce sharp radial spikes)
        diff_prof = np.diff(rad_profile)
        std_diff = float(np.std(diff_prof))
        spikes = int(np.sum(diff_prof > (std_diff * 2.5)))
        peak_score = float(np.clip(spikes / 4.0, 0.0, 1.0))

        # Combined Calibrated Frequency Anomaly Score (Canonical: 0.0 = Real, 1.0 = Fake)
        combined = 0.60 * decay_anomaly + 0.40 * peak_score
        anomaly_score = float(np.clip(combined, 0.01, 0.99))

        return {
            "frequency_anomaly": anomaly_score,
            "high_freq_ratio": high_freq_ratio,
            "spectral_slope": float(-freq_decay / len(rad_profile)),
            "peak_artifact_score": peak_score
        }
