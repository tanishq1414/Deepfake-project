from typing import Dict, Any
from backend.ai.fusion.trainer import FusionTrainer
from backend.app.schemas.analysis import EvaluationMetrics
from backend.app.config import THRESHOLD_LOW_MAX, THRESHOLD_HIGH_MIN

class EvaluationService:
    """
    Evaluation & Benchmark Calibration Service for DeepGuard.
    Reports held-out test split performance:
    Accuracy, Precision, Recall, F1, ROC-AUC, False Positive Rate (FPR), False Negative Rate (FNR),
    and explicit Real-as-Fake vs Fake-as-Real error breakdown.
    """

    @classmethod
    def get_benchmark_metrics(cls) -> EvaluationMetrics:
        trainer = FusionTrainer()
        results = trainer.train_and_save()

        total_samples = results["test_samples"]
        cm = results["confusion_matrix"]
        natural_count = cm["true_negative"] + cm["false_positive"]
        deepfake_count = cm["true_positive"] + cm["false_negative"]

        return EvaluationMetrics(
            total_samples=total_samples,
            natural_samples=natural_count,
            deepfake_samples=deepfake_count,
            accuracy=float(round(results["accuracy"], 4)),
            precision=float(round(results["precision"], 4)),
            recall=float(round(results["recall"], 4)),
            f1_score=float(round(results["f1_score"], 4)),
            roc_auc=float(round(results["roc_auc"], 4)),
            false_positive_rate=float(round(results["fpr"], 4)),
            false_negative_rate=float(round(results["fnr"], 4)),
            real_as_fake_errors=int(results.get("real_as_fake_errors", cm["false_positive"])),
            fake_as_real_errors=int(results.get("fake_as_real_errors", cm["false_negative"])),
            confusion_matrix=cm,
            thresholds={
                "low_manipulation_max": THRESHOLD_LOW_MAX,
                "high_manipulation_min": THRESHOLD_HIGH_MIN
            }
        )
