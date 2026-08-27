import numpy as np
import pytest
from backend.ai.audio.lip_sync import AudioLipSyncAnalyzer

def test_lip_sync_analyzer_energy():
    analyzer = AudioLipSyncAnalyzer(sample_rate=16000)
    # Generate 1 sec 440 Hz tone
    t = np.linspace(0, 1.0, 16000, dtype=np.float32)
    tone = np.sin(2 * np.pi * 440 * t)
    
    energies = analyzer.compute_audio_energy_per_frame(tone, num_frames=12, video_fps=12.0)
    assert len(energies) == 12
    assert np.all(energies > 0.0)

def test_lip_sync_synchrony_analysis():
    analyzer = AudioLipSyncAnalyzer(sample_rate=16000)
    # Coherent speech envelope and mouth opening
    mars = [0.1, 0.12, 0.35, 0.40, 0.38, 0.15, 0.1, 0.3, 0.35, 0.1]
    audio_energies = np.array([0.05, 0.1, 0.8, 0.9, 0.85, 0.2, 0.05, 0.7, 0.8, 0.05], dtype=np.float32)
    
    res = analyzer.analyze_synchrony(audio_energies, mars, fps=12.0)
    assert res["has_audio"] is True
    assert res["lip_sync_anomaly"] <= 0.45

    # Completely desynchronized envelope (opposite phase / mismatch)
    desync_audio = np.array([0.9, 0.85, 0.05, 0.05, 0.05, 0.8, 0.9, 0.05, 0.05, 0.85], dtype=np.float32)
    res_desync = analyzer.analyze_synchrony(desync_audio, mars, fps=12.0)
    assert res_desync["lip_sync_anomaly"] > res["lip_sync_anomaly"]
