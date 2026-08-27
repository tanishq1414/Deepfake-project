import React from 'react';
import {
  Radar,
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  ResponsiveContainer,
  Tooltip
} from 'recharts';

export default function SignalAnalysis({ signals }) {
  if (!signals) return null;

  const signalItems = [
    { key: 'facial_geometry', label: 'Facial Geometry', value: signals.facial_geometry, desc: 'Landmark warping & stability' },
    { key: 'eye_movement', label: 'Eye Movement', value: signals.eye_movement, desc: 'Blink synchrony & tremors' },
    { key: 'mouth_movement', label: 'Mouth Movement', value: signals.mouth_movement, desc: 'Velocity & lip contour popping' },
    { key: 'temporal_consistency', label: 'Temporal Consistency', value: signals.temporal_consistency, desc: 'Inter-frame geometric jitter' },
    { key: 'lip_sync', label: 'Lip Sync Coherence', value: signals.lip_sync, desc: 'Audio energy vs mouth aperture' },
    { key: 'texture', label: 'Texture Variance', value: signals.texture, desc: 'Laplacian sharpness & LBP' },
    { key: 'noise', label: 'Noise Residual', value: signals.noise, desc: 'Sensor noise spatial disparity' },
    { key: 'frequency', label: 'Frequency Spectrum', value: signals.frequency, desc: '2D FFT high-freq roll-off' },
    { key: 'geometry_consistency', label: 'Geometry Symmetry', value: signals.geometry_consistency, desc: 'Bilateral facial ratios' },
  ];

  const radarData = signalItems.map(item => ({
    signal: item.label,
    value: Math.round(item.value * 100),
    fullMark: 100
  }));

  const getBarColor = (val) => {
    if (val >= 0.65) return 'bg-rose-500';
    if (val >= 0.35) return 'bg-amber-500';
    return 'bg-emerald-500';
  };

  const getBadgeStyle = (val) => {
    if (val >= 0.65) return 'text-rose-400 font-bold';
    if (val >= 0.35) return 'text-amber-400 font-bold';
    return 'text-emerald-400 font-medium';
  };

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 shadow-sm">
      <div className="flex items-center justify-between mb-4">
        <div>
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
            3. Forensic Signal Analysis
          </h2>
          <p className="text-xs text-slate-400">
            Extracted biometric and mathematical feature anomalies (0% = authentic, 100% = manipulated)
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
        {/* Signal Progress List */}
        <div className="lg:col-span-7 space-y-3">
          {signalItems.map((item) => {
            const pct = Math.round(item.value * 100);
            return (
              <div key={item.key} className="bg-slate-950/40 border border-slate-800/80 rounded-lg p-2.5">
                <div className="flex justify-between items-baseline text-xs mb-1">
                  <div>
                    <span className="font-semibold text-slate-200 font-mono">{item.label}</span>
                    <span className="text-slate-500 text-[11px] ml-2 hidden sm:inline">{item.desc}</span>
                  </div>
                  <span className={`font-mono text-xs ${getBadgeStyle(item.value)}`}>
                    {pct}%
                  </span>
                </div>
                <div className="w-full bg-slate-800 h-1.5 rounded-full overflow-hidden">
                  <div
                    className={`h-full ${getBarColor(item.value)} transition-all duration-500`}
                    style={{ width: `${pct}%` }}
                  ></div>
                </div>
              </div>
            );
          })}
        </div>

        {/* Radar Signature Chart */}
        <div className="lg:col-span-5 flex flex-col items-center justify-center bg-slate-950/40 border border-slate-800/80 rounded-lg p-4 h-[320px]">
          <span className="text-xs font-mono font-medium text-slate-400 mb-1">
            FORENSIC SIGNATURE RADAR
          </span>
          <div className="w-full h-[260px]">
            <ResponsiveContainer width="100%" height="100%">
              <RadarChart data={radarData} outerRadius="75%">
                <PolarGrid stroke="#334155" />
                <PolarAngleAxis dataKey="signal" tick={{ fill: '#94a3b8', fontSize: 10 }} />
                <PolarRadiusAxis angle={30} domain={[0, 100]} stroke="#475569" tick={{ fontSize: 9 }} />
                <Radar
                  name="Anomaly %"
                  dataKey="value"
                  stroke="#6366f1"
                  fill="#6366f1"
                  fillOpacity={0.4}
                />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '6px', fontSize: '12px' }}
                />
              </RadarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
