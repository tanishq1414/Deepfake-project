import React from 'react';
import { UserCheck, Sparkles, HardDrive, AlertCircle } from 'lucide-react';

export default function StageBreakdown({ stage1, stage2, stage3 }) {
  if (!stage1 || !stage2 || !stage3) return null;

  const s1Pct = Math.round(stage1.overall * 100);
  const s2Pct = Math.round(stage2.overall * 100);
  const s3Pct = Math.round(stage3.overall * 100);

  const getBadgeColor = (pct) => {
    if (pct >= 65) return 'text-rose-400 bg-rose-950/40 border-rose-800/80';
    if (pct >= 35) return 'text-amber-400 bg-amber-950/40 border-amber-800/80';
    return 'text-emerald-400 bg-emerald-950/40 border-emerald-800/80';
  };

  const getBarColor = (pct) => {
    if (pct >= 65) return 'bg-rose-500';
    if (pct >= 35) return 'bg-amber-500';
    return 'bg-emerald-500';
  };

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 shadow-sm">
      <div className="flex items-center justify-between mb-4">
        <div>
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
            2. Multi-Stage Verification Pipeline
          </h2>
          <p className="text-xs text-slate-400">
            Hierarchical evaluation breakdown across 3 independent detection stages
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {/* Stage 1: Human / AV Consistency */}
        <div className="bg-slate-950/50 border border-slate-800 rounded-lg p-4 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-2">
              <div className="flex items-center space-x-2">
                <span className="w-5 h-5 rounded-full bg-indigo-950 text-indigo-400 border border-indigo-800 flex items-center justify-center text-xs font-mono font-bold">
                  1
                </span>
                <h3 className="text-xs font-bold text-slate-200 uppercase">Human / AV Consistency</h3>
              </div>
              <span className={`text-xs px-2 py-0.5 rounded font-mono font-bold border ${getBadgeColor(s1Pct)}`}>
                {s1Pct}% Anomaly
              </span>
            </div>

            <div className="w-full bg-slate-800 h-1.5 rounded-full overflow-hidden mb-3">
              <div className={`h-full ${getBarColor(s1Pct)}`} style={{ width: `${s1Pct}%` }}></div>
            </div>

            <div className="space-y-1.5 text-xs text-slate-400 font-mono">
              <div className="flex justify-between">
                <span>Facial Geometry:</span>
                <span className="text-slate-200">{Math.round(stage1.facial_geometry * 100)}%</span>
              </div>
              <div className="flex justify-between">
                <span>Eye Movement:</span>
                <span className="text-slate-200">{Math.round(stage1.eye_movement * 100)}%</span>
              </div>
              <div className="flex justify-between">
                <span>Mouth Dynamics:</span>
                <span className="text-slate-200">{Math.round(stage1.mouth_movement * 100)}%</span>
              </div>
              <div className="flex justify-between">
                <span>Temporal Jitter:</span>
                <span className="text-slate-200">{Math.round(stage1.temporal_consistency * 100)}%</span>
              </div>
              <div className="flex justify-between">
                <span>Lip-Sync Coherence:</span>
                <span className="text-slate-200">{Math.round(stage1.lip_sync * 100)}%</span>
              </div>
            </div>
          </div>
          <p className="text-[11px] text-slate-500 mt-3 pt-2 border-t border-slate-900">
            Biomechanical dynamics & audio-speech alignment.
          </p>
        </div>

        {/* Stage 2: Media Forensics */}
        <div className="bg-slate-950/50 border border-slate-800 rounded-lg p-4 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-2">
              <div className="flex items-center space-x-2">
                <span className="w-5 h-5 rounded-full bg-indigo-950 text-indigo-400 border border-indigo-800 flex items-center justify-center text-xs font-mono font-bold">
                  2
                </span>
                <h3 className="text-xs font-bold text-slate-200 uppercase">Media Forensics</h3>
              </div>
              <span className={`text-xs px-2 py-0.5 rounded font-mono font-bold border ${getBadgeColor(s2Pct)}`}>
                {s2Pct}% Anomaly
              </span>
            </div>

            <div className="w-full bg-slate-800 h-1.5 rounded-full overflow-hidden mb-3">
              <div className={`h-full ${getBarColor(s2Pct)}`} style={{ width: `${s2Pct}%` }}></div>
            </div>

            <div className="space-y-1.5 text-xs text-slate-400 font-mono">
              <div className="flex justify-between">
                <span>Texture Variance:</span>
                <span className="text-slate-200">{Math.round(stage2.texture * 100)}%</span>
              </div>
              <div className="flex justify-between">
                <span>Noise Residual:</span>
                <span className="text-slate-200">{Math.round(stage2.noise * 100)}%</span>
              </div>
              <div className="flex justify-between">
                <span>2D FFT Spectrum:</span>
                <span className="text-slate-200">{Math.round(stage2.frequency * 100)}%</span>
              </div>
              <div className="flex justify-between">
                <span>Bilateral Symmetry:</span>
                <span className="text-slate-200">{Math.round(stage2.geometry_consistency * 100)}%</span>
              </div>
            </div>
          </div>
          <p className="text-[11px] text-slate-500 mt-3 pt-2 border-t border-slate-900">
            Pixel synthesis, noise residual & frequency roll-off.
          </p>
        </div>

        {/* Stage 3: Stream & Metadata */}
        <div className="bg-slate-950/50 border border-slate-800 rounded-lg p-4 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-2">
              <div className="flex items-center space-x-2">
                <span className="w-5 h-5 rounded-full bg-indigo-950 text-indigo-400 border border-indigo-800 flex items-center justify-center text-xs font-mono font-bold">
                  3
                </span>
                <h3 className="text-xs font-bold text-slate-200 uppercase">Stream & Metadata</h3>
              </div>
              <span className={`text-xs px-2 py-0.5 rounded font-mono font-bold border ${getBadgeColor(s3Pct)}`}>
                {s3Pct}% Weight
              </span>
            </div>

            <div className="w-full bg-slate-800 h-1.5 rounded-full overflow-hidden mb-3">
              <div className={`h-full ${getBarColor(s3Pct)}`} style={{ width: `${s3Pct}%` }}></div>
            </div>

            <div className="space-y-1.5 text-xs text-slate-400 font-mono">
              <div className="flex justify-between">
                <span>Codec:</span>
                <span className="text-slate-200 uppercase">{stage3.codec || 'H.264'}</span>
              </div>
              <div className="flex justify-between">
                <span>Resolution:</span>
                <span className="text-slate-200">{stage3.resolution || '640x480'}</span>
              </div>
              <div className="flex justify-between">
                <span>Framerate:</span>
                <span className="text-slate-200">{stage3.fps?.toFixed(1)} fps</span>
              </div>
              <div className="flex justify-between">
                <span>Audio Stream:</span>
                <span className="text-slate-200">{stage3.audio_codec || 'None'}</span>
              </div>
            </div>
          </div>
          <p className="text-[11px] text-slate-500 mt-3 pt-2 border-t border-slate-900">
            Low-weight supporting container verification.
          </p>
        </div>
      </div>
    </div>
  );
}
