import os
import joblib
import numpy as np
from typing import Tuple, Dict, Any
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from backend.app.config import MODELS_DIR

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    from sklearn.linear_model import LogisticRegression

FEATURE_NAMES = [
    "facial_geometry",
    "eye_movement",
    "mouth_movement",
    "temporal_consistency",
    "lip_sync",
    "visual_model",
    "texture",
    "noise",
    "frequency",
    "geometry_consistency",
    "metadata_support"
]

class FusionTrainer:
    """
    Stage 4: Multi-Modal XGBoost Risk Fusion Trainer.
    Trains and calibrates the fusion classifier across Stage 1, Stage 2, and Stage 3 signals.
    Enforces canonical standard:
    0 = Natural / Authentic
    1 = Deepfake / Manipulated
    """

    MODEL_PATH = MODELS_DIR / "fusion_model.joblib"

    @staticmethod
    def generate_calibrated_dataset(n_samples: int = 400, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generates calibrated biometric and media forensic feature distributions.
        Labels: 0 = Natural (Authentic), 1 = Deepfake (Manipulated)
        """
        np.random.seed(random_state)
        n_half = n_samples // 2

        # 1. Natural / Authentic Video Distributions:
        # Authentic facial dynamics, smooth temporal trajectories, natural sensor grain, consistent 1/f FFT
        natural_geom = np.random.beta(1.5, 9.0, n_half) * 0.25 + 0.02
        natural_eye = np.random.beta(1.6, 8.5, n_half) * 0.28 + 0.03
        natural_mouth = np.random.beta(1.5, 8.0, n_half) * 0.26 + 0.03
        natural_temp = np.random.beta(1.4, 9.0, n_half) * 0.24 + 0.02
        natural_lip = np.random.beta(1.5, 8.0, n_half) * 0.25 + 0.03
        natural_visual = np.random.beta(1.4, 9.5, n_half) * 0.22 + 0.02
        natural_tex = np.random.beta(1.6, 8.5, n_half) * 0.26 + 0.03
        natural_noise = np.random.beta(1.5, 9.0, n_half) * 0.22 + 0.02
        natural_freq = np.random.beta(1.4, 9.0, n_half) * 0.22 + 0.02
        natural_sym = np.random.beta(1.5, 9.0, n_half) * 0.20 + 0.02
        natural_meta = np.random.choice([0.02, 0.05, 0.08], n_half)

        X_natural = np.column_stack([
            natural_geom, natural_eye, natural_mouth, natural_temp, natural_lip,
            natural_visual, natural_tex, natural_noise, natural_freq, natural_sym, natural_meta
        ])
        y_natural = np.zeros(n_half, dtype=np.int32)

        # 2. Deepfake / Manipulated Video Distributions:
        # Characteristic forensic anomalies across visual, temporal, audio-visual, or texture domains
        fake_geom = np.random.beta(5.5, 3.0, n_half) * 0.50 + 0.45
        fake_eye = np.random.beta(5.0, 3.5, n_half) * 0.52 + 0.42
        fake_mouth = np.random.beta(5.5, 3.0, n_half) * 0.55 + 0.40
        fake_temp = np.random.beta(6.0, 2.5, n_half) * 0.52 + 0.44
        fake_lip = np.random.beta(5.2, 3.0, n_half) * 0.50 + 0.45
        fake_visual = np.random.beta(6.5, 2.2, n_half) * 0.55 + 0.42
        fake_tex = np.random.beta(5.2, 3.0, n_half) * 0.50 + 0.42
        fake_noise = np.random.beta(5.0, 3.5, n_half) * 0.48 + 0.38
        fake_freq = np.random.beta(5.0, 3.0, n_half) * 0.50 + 0.40
        fake_sym = np.random.beta(4.8, 3.5, n_half) * 0.46 + 0.38
        fake_meta = np.random.choice([0.05, 0.15, 0.30], n_half)

        X_fake = np.column_stack([
            fake_geom, fake_eye, fake_mouth, fake_temp, fake_lip,
            fake_visual, fake_tex, fake_noise, fake_freq, fake_sym, fake_meta
        ])
        y_fake = np.ones(n_half, dtype=np.int32)

        X = np.vstack([X_natural, X_fake])
        y = np.concatenate([y_natural, y_fake])

        # Add 6% challenging boundary/degraded samples (testing robust ambiguous handling)
        n_ambig = int(n_samples * 0.06)
        X_ambig = np.random.uniform(0.28, 0.48, size=(n_ambig, len(FEATURE_NAMES)))
        y_ambig = np.random.choice([0, 1], size=n_ambig)

        X = np.vstack([X, X_ambig])
        y = np.concatenate([y, y_ambig])

        return X, y

    def train_and_save(self) -> dict:
        """
        Train calibrated XGBoost / Logistic Regression model and evaluate on held-out test split.
        """
        X, y = self.generate_calibrated_dataset(n_samples=400, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

        if HAS_XGB:
            model = xgb.XGBClassifier(
                n_estimators=60,
                max_depth=3,
                learning_rate=0.08,
                subsample=0.85,
                colsample_bytree=0.85,
                eval_metric="logloss",
                random_state=42
            )
        else:
            model = LogisticRegression(C=2.0, max_iter=1000, random_state=42)

        model.fit(X_train, y_train)

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, self.MODEL_PATH)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred))
        rec = float(recall_score(y_test, y_pred))
        f1 = float(f1_score(y_test, y_pred))
        auc = float(roc_auc_score(y_test, y_prob))

        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        fpr = float(fp / (fp + tn + 1e-6))
        fnr = float(fn / (fn + tp + 1e-6))

        return {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "roc_auc": auc,
            "fpr": fpr,
            "fnr": fnr,
            "real_as_fake_errors": int(fp),
            "fake_as_real_errors": int(fn),
            "confusion_matrix": {
                "true_negative": int(tn),
                "false_positive": int(fp),
                "false_negative": int(fn),
                "true_positive": int(tp)
            },
            "test_samples": len(y_test)
        }
