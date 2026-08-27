import React from 'react';
import { ShieldCheck, AlertTriangle, AlertOctagon, CheckCircle2, Clock, Eye, Layers } from 'lucide-react';

export default function VerdictCard({ result }) {
  if (!result) return null;

  const {
    classification,
    classification_label,
    manipulation_probability,
    natural_probability,
    confidence,
    face_detected,
    face_detection_rate,
    analyzed_frames,
    duration,
    processing_time_sec,
    reasons
  } = result;

  const riskPercent = Math.round(manipulation_probability * 100);
  const naturalPercent = Math.round(natural_probability * 100);
  const confPercent = Math.round(confidence * 100);

  // Verdict theme
  let badgeConfig = {
    bg: 'bg-emerald-950/40 border-emerald-800/80 text-emerald-400',
    icon: ShieldCheck,
    title: 'NATURAL / LOW MANIPULATION RISK',
    dotColor: 'bg-emerald-500',
    meterColor: 'bg-emerald-500',
  };

  if (classification === 'HIGH_MANIPULATION_RISK') {
    badgeConfig = {
      bg: 'bg-rose-950/40 border-rose-800/80 text-rose-400',
      icon: AlertOctagon,
      title: 'LIKELY DEEPFAKE / HIGH MANIPULATION RISK',
      dotColor: 'bg-rose-500',
      meterColor: 'bg-rose-500',
    };
  } else if (classification === 'SUSPICIOUS') {
    badgeConfig = {
      bg: 'bg-amber-950/40 border-amber-800/80 text-amber-400',
      icon: AlertTriangle,
      title: 'SUSPICIOUS / INCONCLUSIVE',
      dotColor: 'bg-amber-500',
      meterColor: 'bg-amber-500',
    };
  }

  const IconComponent = badgeConfig.icon;

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 shadow-sm">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-6 pb-6 border-b border-slate-800">
        {/* Main Verdict Badge */}
        <div className="flex items-start space-x-4">
          <div className={`p-3 rounded-xl border ${badgeConfig.bg} shadow-inner`}>
            <IconComponent className="w-8 h-8" />
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <span className={`w-2.5 h-2.5 rounded-full ${badgeConfig.dotColor}`}></span>
              <span className="text-xs font-mono tracking-wider uppercase text-slate-400 font-semibold">
                VERDICT
              </span>
            </div>
            <h1 className="text-xl md:text-2xl font-bold text-white tracking-tight mt-1">
              {classification_label}
            </h1>
            <p className="text-xs text-slate-400 mt-1">
              Calibrated multi-modal forensic fusion across 3 verification stages
            </p>
          </div>
        </div>

        {/* Primary Probability Gauge */}
        <div className="bg-slate-950/60 border border-slate-800 rounded-lg p-4 min-w-[240px]">
          <div className="flex justify-between items-baseline mb-1">
            <span className="text-xs font-medium text-slate-400">Manipulation Risk</span>
            <span className="text-2xl font-bold font-mono text-white">{riskPercent}%</span>
          </div>
          <div className="w-full bg-slate-800 h-2 rounded-full overflow-hidden mb-2">
            <div
              className={`h-full ${badgeConfig.meterColor} transition-all duration-700`}
              style={{ width: `${riskPercent}%` }}
            ></div>
          </div>
          <div className="flex justify-between text-[11px] text-slate-400 font-mono">
            <span>Natural: {naturalPercent}%</span>
            <span>Confidence: {confPercent}%</span>
          </div>
        </div>
      </div>

      {/* Meta Stats Bar */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 mt-4 pt-2">
        <div className="flex items-center space-x-2 text-xs text-slate-300">
          <Clock className="w-4 h-4 text-slate-500" />
          <div>
            <span className="text-slate-500 block text-[10px]">DURATION</span>
            <span className="font-mono">{duration?.toFixed(1)}s ({processing_time_sec}s runtime)</span>
          </div>
        </div>

        <div className="flex items-center space-x-2 text-xs text-slate-300">
          <Eye className="w-4 h-4 text-slate-500" />
          <div>
            <span className="text-slate-500 block text-[10px]">FACE TRACKING</span>
            <span className="font-mono">
              {face_detected ? `${Math.round(face_detection_rate * 100)}% coverage` : 'No face found'}
            </span>
          </div>
        </div>

        <div className="flex items-center space-x-2 text-xs text-slate-300">
          <Layers className="w-4 h-4 text-slate-500" />
          <div>
            <span className="text-slate-500 block text-[10px]">FRAMES ANALYZED</span>
            <span className="font-mono">{analyzed_frames} samples</span>
          </div>
        </div>

        <div className="flex items-center space-x-2 text-xs text-slate-300">
          <CheckCircle2 className="w-4 h-4 text-slate-500" />
          <div>
            <span className="text-slate-500 block text-[10px]">DECISION BOUND</span>
            <span className="font-mono">&le;35% Natural / &ge;65% Fake</span>
          </div>
        </div>
      </div>

      {/* Top Evidence Summary */}
      {reasons && reasons.length > 0 && (
        <div className="mt-4 pt-3 border-t border-slate-800/60">
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-400 block mb-1.5 font-mono">
            Key Anomaly Drivers:
          </span>
          <div className="flex flex-wrap gap-1.5">
            {reasons.map((r, i) => (
              <span
                key={i}
                className="inline-flex items-center px-2.5 py-1 rounded bg-slate-800/80 text-slate-200 text-xs border border-slate-700 font-mono"
              >
                • {r}
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
