import React from 'react';
import { AlertCircle, CheckCircle, Image as ImageIcon } from 'lucide-react';

export default function EvidenceViewer({ evidence }) {
  if (!evidence || evidence.length === 0) {
    return (
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 shadow-sm">
        <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200 mb-2">
          5. Forensic Evidence Keyframes
        </h2>
        <div className="bg-slate-950/40 border border-slate-800 rounded-lg p-8 text-center text-slate-400 text-xs font-mono">
          <CheckCircle className="w-6 h-6 text-emerald-500 mx-auto mb-2" />
          <span>No suspicious frame anomalies detected. Video biometric flow is consistent.</span>
        </div>
      </div>
    );
  }

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 shadow-sm">
      <div className="flex items-center justify-between mb-4">
        <div>
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
            5. Forensic Evidence Keyframes
          </h2>
          <p className="text-xs text-slate-400">
            Representative video frames captured at peak anomaly intervals with bounding annotations
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
        {evidence.map((item, idx) => {
          const riskPct = Math.round(item.risk * 100);
          const isHigh = item.risk >= 0.65;
          const isSuspicious = item.risk >= 0.35 && item.risk < 0.65;

          return (
            <div
              key={idx}
              className="bg-slate-950/60 border border-slate-800 rounded-lg overflow-hidden flex flex-col justify-between"
            >
              <div className="relative aspect-[4/3] bg-slate-950 flex items-center justify-center overflow-hidden border-b border-slate-800">
                {item.image_url ? (
                  <img
                    src={item.image_url}
                    alt={`Evidence at ${item.timestamp_label}`}
                    className="w-full h-full object-contain"
                  />
                ) : (
                  <ImageIcon className="w-8 h-8 text-slate-600" />
                )}
                <div className="absolute top-2 left-2 px-2 py-0.5 rounded bg-slate-900/90 border border-slate-700 text-slate-200 text-[11px] font-mono font-bold">
                  {item.timestamp_label} (t={item.timestamp.toFixed(1)}s)
                </div>
                <div
                  className={`absolute top-2 right-2 px-2 py-0.5 rounded text-[11px] font-mono font-bold border ${
                    isHigh
                      ? 'bg-rose-950/90 text-rose-300 border-rose-700'
                      : isSuspicious
                      ? 'bg-amber-950/90 text-amber-300 border-amber-700'
                      : 'bg-emerald-950/90 text-emerald-300 border-emerald-700'
                  }`}
                >
                  RISK: {riskPct}%
                </div>
              </div>

              <div className="p-3.5 space-y-2">
                <span className="text-[10px] font-mono uppercase text-slate-500 font-bold block">
                  WHY FLAGGED AT THIS TIMESTAMP:
                </span>
                <ul className="space-y-1">
                  {item.reasons.map((reason, rIdx) => (
                    <li
                      key={rIdx}
                      className="text-xs text-slate-300 flex items-start space-x-1.5 font-mono"
                    >
                      <span className="text-indigo-400 mt-0.5">•</span>
                      <span>{reason}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
