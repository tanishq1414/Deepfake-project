from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
SAMPLES_DIR = DATA_DIR / "samples"
MODELS_DIR = DATA_DIR / "models"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Risk Thresholds
THRESHOLD_LOW_MAX = 0.35
THRESHOLD_HIGH_MIN = 0.65

# Sampling configuration
MAX_ANALYSIS_FRAMES = 150
ANALYSIS_FPS = 12.0
WINDOW_DURATION_SEC = 1.5
WINDOW_STEP_SEC = 0.75
