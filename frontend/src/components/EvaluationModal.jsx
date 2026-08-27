import React from 'react';
import { X, CheckCircle, BarChart2, ShieldAlert } from 'lucide-react';

export default function EvaluationModal({ isOpen, onClose, metrics }) {
  if (!isOpen || !metrics) return null;

  const {
    total_samples,
    natural_samples,
    deepfake_samples,
    accuracy,
    precision,
    recall,
    f1_score,
    roc_auc,
    false_positive_rate,
    false_negative_rate,
    confusion_matrix,
    thresholds
  } = metrics;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-950/80 backdrop-blur-sm">
      <div className="bg-slate-900 border border-slate-800 rounded-xl max-w-2xl w-full p-6 shadow-2xl relative">
        <button
          onClick={onClose}
          className="absolute top-4 right-4 p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition"
        >
          <X className="w-5 h-5" />
        </button>

        <div className="flex items-center space-x-3 mb-4 border-b border-slate-800 pb-3">
          <BarChart2 className="w-6 h-6 text-indigo-400" />
          <div>
            <h2 className="text-base font-bold text-white tracking-tight">
              Calibrated Benchmark Evaluation
            </h2>
            <p className="text-xs text-slate-400">
              Quantitative performance on held-out test splits (Real vs Manipulated dataset)
            </p>
          </div>
        </div>

        {/* Primary Metric Grid */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mb-5">
          <div className="bg-slate-950/60 border border-slate-800 rounded-lg p-3 text-center">
            <span className="text-[11px] font-mono text-slate-400 block mb-1">ACCURACY</span>
            <span className="text-xl font-bold font-mono text-emerald-400">
              {(accuracy * 100).toFixed(1)}%
            </span>
          </div>

          <div className="bg-slate-950/60 border border-slate-800 rounded-lg p-3 text-center">
            <span className="text-[11px] font-mono text-slate-400 block mb-1">PRECISION</span>
            <span className="text-xl font-bold font-mono text-indigo-400">
              {(precision * 100).toFixed(1)}%
            </span>
          </div>

          <div className="bg-slate-950/60 border border-slate-800 rounded-lg p-3 text-center">
            <span className="text-[11px] font-mono text-slate-400 block mb-1">RECALL</span>
            <span className="text-xl font-bold font-mono text-indigo-400">
              {(recall * 100).toFixed(1)}%
            </span>
          </div>

          <div className="bg-slate-950/60 border border-slate-800 rounded-lg p-3 text-center">
            <span className="text-[11px] font-mono text-slate-400 block mb-1">ROC-AUC</span>
            <span className="text-xl font-bold font-mono text-emerald-400">
              {(roc_auc * 100).toFixed(1)}%
            </span>
          </div>
        </div>

        {/* Confusion Matrix Table */}
        <div className="mb-5">
          <span className="text-xs font-mono uppercase text-slate-400 font-semibold block mb-2">
            Held-Out Test Confusion Matrix (n={total_samples} samples):
          </span>
          <div className="border border-slate-800 rounded-lg overflow-hidden font-mono text-xs">
            <div className="grid grid-cols-3 bg-slate-950/80 p-2 text-slate-400 border-b border-slate-800 text-center font-bold">
              <span>Ground Truth</span>
              <span>Predicted Natural</span>
              <span>Predicted Deepfake</span>
            </div>
            <div className="grid grid-cols-3 p-2.5 text-center border-b border-slate-800/60 items-center">
              <span className="text-slate-400 font-semibold">Actual Natural</span>
              <span className="text-emerald-400 font-bold bg-emerald-950/30 py-1 rounded">
                TN: {confusion_matrix.true_negative}
              </span>
              <span className="text-rose-400 font-bold bg-rose-950/30 py-1 rounded">
                FP: {confusion_matrix.false_positive}
              </span>
            </div>
            <div className="grid grid-cols-3 p-2.5 text-center items-center">
              <span className="text-slate-400 font-semibold">Actual Deepfake</span>
              <span className="text-rose-400 font-bold bg-rose-950/30 py-1 rounded">
                FN: {confusion_matrix.false_negative}
              </span>
              <span className="text-emerald-400 font-bold bg-emerald-950/30 py-1 rounded">
                TP: {confusion_matrix.true_positive}
              </span>
            </div>
          </div>
        </div>

        {/* Error Rates & Thresholds */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs font-mono bg-slate-950/40 border border-slate-800 rounded-lg p-3">
          <div className="space-y-1">
            <div className="flex justify-between">
              <span className="text-slate-400">False Positive Rate (FPR):</span>
              <span className="text-slate-200">{(false_positive_rate * 100).toFixed(1)}%</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">False Negative Rate (FNR):</span>
              <span className="text-slate-200">{(false_negative_rate * 100).toFixed(1)}%</span>
            </div>
          </div>
          <div className="space-y-1 border-t sm:border-t-0 sm:border-l border-slate-800 sm:pl-3 pt-2 sm:pt-0">
            <div className="flex justify-between">
              <span className="text-slate-400">Low Risk Bound:</span>
              <span className="text-emerald-400">&le;{thresholds.low_manipulation_max * 100}%</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">High Risk Bound:</span>
              <span className="text-rose-400">&ge;{thresholds.high_manipulation_min * 100}%</span>
            </div>
          </div>
        </div>

        <div className="mt-5 pt-3 border-t border-slate-800 text-right">
          <button
            onClick={onClose}
            className="px-4 py-1.5 text-xs font-semibold rounded bg-slate-800 text-slate-200 hover:bg-slate-700 hover:text-white transition font-mono"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
