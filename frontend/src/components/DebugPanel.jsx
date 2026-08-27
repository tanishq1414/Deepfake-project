import React from 'react';
import { Terminal, X, CheckCircle, AlertCircle } from 'lucide-react';

export default function DebugPanel({ isOpen, onClose, telemetry, staticResult }) {
  if (!isOpen) return null;

  // Use live telemetry if available, otherwise fallback to static result
  const res = telemetry || staticResult;

  const s1 = res?.stage1 || {};
  const s2 = res?.stage2 || {};
  const s3 = res?.stage3 || {};
  const sig = res?.signals || {};
  const qg = res?.quality_gate || {};

  return (
    <div className="fixed bottom-4 right-4 z-50 w-96 max-w-full bg-slate-950/95 border border-slate-700 rounded-xl shadow-2xl p-4 font-mono text-xs text-slate-300 backdrop-blur-md">
      <div className="flex items-center justify-between border-b border-slate-800 pb-2 mb-3">
        <div className="flex items-center space-x-2 text-indigo-400">
          <Terminal className="w-4 h-4" />
          <span className="font-bold tracking-wider uppercase">DEVELOPER DEBUG CONSOLE</span>
        </div>
        <button onClick={onClose} className="p-1 hover:bg-slate-800 rounded text-slate-400 hover:text-white">
          <X className="w-4 h-4" />
        </button>
      </div>

      <div className="space-y-3 max-h-[460px] overflow-y-auto pr-1">
        {/* INPUT & QUALITY */}
        <div className="bg-slate-900/80 p-2 rounded border border-slate-800">
          <span className="text-[10px] uppercase text-indigo-400 font-bold block mb-1">INPUT & QUALITY GATE</span>
          <div className="grid grid-cols-2 gap-1 text-[11px]">
            <div>Face Detected: <span className="text-white">{res?.face_detected ? 'YES' : 'NO'}</span></div>
            <div>Quality: <span className="text-emerald-400">{qg.quality_verdict || 'PASS'}</span></div>
            <div>Blur Score: <span className="text-slate-300">{qg.blur_score ? Math.round(qg.blur_score) : '—'}</span></div>
            <div>Brightness: <span className="text-slate-300">{qg.brightness_score ? Math.round(qg.brightness_score) : '—'}</span></div>
          </div>
        </div>

        {/* STAGE 1 */}
        <div className="bg-slate-900/80 p-2 rounded border border-slate-800">
          <span className="text-[10px] uppercase text-emerald-400 font-bold block mb-1">STAGE 1: HUMAN / AV</span>
          <div className="grid grid-cols-2 gap-1 text-[11px]">
            <div>Geometry: <span className="text-white">{sig.face_geometry !== undefined ? `${Math.round(sig.face_geometry * 100)}%` : `${Math.round((sig.facial_geometry || 0) * 100)}%`}</span></div>
            <div>Temporal (LSTM): <span className="text-white">{sig.temporal !== undefined ? `${Math.round(sig.temporal * 100)}%` : `${Math.round((sig.temporal_consistency || 0) * 100)}%`}</span></div>
            <div>Lip Sync (SyncNet): <span className="text-white">{sig.lip_sync !== undefined ? `${Math.round(sig.lip_sync * 100)}%` : '—'}</span></div>
            <div>Stage 1 Total: <span className="text-indigo-300 font-bold">{s1.risk !== undefined ? `${Math.round(s1.risk * 100)}%` : `${Math.round((s1.overall || 0) * 100)}%`}</span></div>
          </div>
        </div>

        {/* STAGE 2 */}
        <div className="bg-slate-900/80 p-2 rounded border border-slate-800">
          <span className="text-[10px] uppercase text-rose-400 font-bold block mb-1">STAGE 2: MEDIA FORENSICS</span>
          <div className="grid grid-cols-2 gap-1 text-[11px]">
            <div>XceptionNet: <span className="text-white">{sig.visual_model !== undefined ? `${Math.round(sig.visual_model * 100)}%` : '—'}</span></div>
            <div>Texture (LBP/Lap): <span className="text-white">{sig.texture !== undefined ? `${Math.round(sig.texture * 100)}%` : '—'}</span></div>
            <div>Noise (PRNU): <span className="text-white">{sig.noise !== undefined ? `${Math.round(sig.noise * 100)}%` : '—'}</span></div>
            <div>Frequency (2D FFT): <span className="text-white">{sig.frequency !== undefined ? `${Math.round(sig.frequency * 100)}%` : '—'}</span></div>
            <div>Stage 2 Total: <span className="text-indigo-300 font-bold">{s2.risk !== undefined ? `${Math.round(s2.risk * 100)}%` : `${Math.round((s2.overall || 0) * 100)}%`}</span></div>
          </div>
        </div>

        {/* STAGE 3 */}
        <div className="bg-slate-900/80 p-2 rounded border border-slate-800">
          <span className="text-[10px] uppercase text-amber-400 font-bold block mb-1">STAGE 3: STREAM METADATA</span>
          <div className="grid grid-cols-2 gap-1 text-[11px]">
            <div>Codec: <span className="text-white">{s3.codec || 'h264'}</span></div>
            <div>FPS: <span className="text-white">{s3.fps || 30}</span></div>
            <div>Resolution: <span className="text-white">{s3.resolution || '640x480'}</span></div>
            <div>Support Weight: <span className="text-white">5%</span></div>
          </div>
        </div>

        {/* FUSION */}
        <div className="bg-slate-900/80 p-2 rounded border border-slate-800">
          <span className="text-[10px] uppercase text-indigo-400 font-bold block mb-1">XGBOOST FUSION OUTPUT</span>
          <div className="space-y-1 text-[11px]">
            <div className="flex justify-between">
              <span>Raw Probability:</span>
              <span className="text-white font-bold">{res?.manipulation_probability !== undefined ? `${Math.round(res.manipulation_probability * 100)}%` : '—'}</span>
            </div>
            <div className="flex justify-between">
              <span>Smoothed Risk:</span>
              <span className="text-emerald-400 font-bold">{res?.smoothed_risk !== undefined ? `${Math.round(res.smoothed_risk * 100)}%` : (res?.manipulation_probability !== undefined ? `${Math.round(res.manipulation_probability * 100)}%` : '—')}</span>
            </div>
            <div className="flex justify-between border-t border-slate-800 pt-1">
              <span>Classification:</span>
              <span className="text-white font-bold">{res?.classification || 'IDLE'}</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
