import React, { useState } from 'react';
import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine
} from 'recharts';
import { Clock, Info } from 'lucide-react';

export default function RiskTimeline({ timeline }) {
  const [selectedWindow, setSelectedWindow] = useState(timeline && timeline.length > 0 ? timeline[0] : null);

  if (!timeline || timeline.length === 0) return null;

  const chartData = timeline.map((w) => ({
    label: w.timestamp_label,
    time: w.start_time,
    risk: Math.round(w.risk * 100),
    stage1: Math.round(w.stage1_score * 100),
    stage2: Math.round(w.stage2_score * 100),
    status: w.status,
    raw: w
  }));

  const getNodeColor = (status) => {
    if (status === 'HIGH') return 'bg-rose-500 ring-rose-950';
    if (status === 'SUSPICIOUS') return 'bg-amber-500 ring-amber-950';
    return 'bg-emerald-500 ring-emerald-950';
  };

  const handleChartClick = (data) => {
    if (data && data.activePayload && data.activePayload[0]) {
      setSelectedWindow(data.activePayload[0].payload.raw);
    }
  };

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 shadow-sm">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-4">
        <div>
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
            4. Temporal Risk Timeline
          </h2>
          <p className="text-xs text-slate-400">
            Continuous windowed forensic risk tracking over video duration
          </p>
        </div>
        <div className="flex items-center space-x-3 text-[11px] font-mono text-slate-400">
          <span className="flex items-center space-x-1">
            <span className="w-2.5 h-2.5 rounded-full bg-emerald-500"></span>
            <span>&le;35% Low</span>
          </span>
          <span className="flex items-center space-x-1">
            <span className="w-2.5 h-2.5 rounded-full bg-amber-500"></span>
            <span>35-65% Suspicious</span>
          </span>
          <span className="flex items-center space-x-1">
            <span className="w-2.5 h-2.5 rounded-full bg-rose-500"></span>
            <span>&ge;65% High</span>
          </span>
        </div>
      </div>

      {/* Bubble Timeline Representation */}
      <div className="bg-slate-950/60 border border-slate-800 rounded-lg p-3 mb-5 overflow-x-auto">
        <span className="text-[10px] font-mono uppercase text-slate-500 block mb-2">
          TEMPORAL INTERVAL STATUS BUBBLES (CLICK TO SCRUB):
        </span>
        <div className="flex items-center space-x-3 min-w-max pb-1">
          {timeline.map((w, idx) => {
            const isSelected = selectedWindow?.window_index === w.window_index;
            return (
              <button
                key={idx}
                onClick={() => setSelectedWindow(w)}
                className={`flex flex-col items-center p-1.5 rounded transition ${
                  isSelected ? 'bg-slate-800 border border-slate-700' : 'hover:bg-slate-900'
                }`}
              >
                <div
                  className={`w-4 h-4 rounded-full ring-4 ${getNodeColor(
                    w.status
                  )} shadow-sm transition-transform ${isSelected ? 'scale-125' : ''}`}
                ></div>
                <span className="text-[10px] font-mono text-slate-400 mt-1.5">
                  {w.timestamp_label}
                </span>
                <span className="text-[9px] font-mono font-bold text-slate-300">
                  {Math.round(w.risk * 100)}%
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Interactive Recharts Graph */}
      <div className="h-64 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={chartData} onClick={handleChartClick}>
            <defs>
              <linearGradient id="riskGrad" x1="0" y1="0" x2="0" y2="1">
                <stop offset="5%" stopColor="#ef4444" stopOpacity={0.4} />
                <stop offset="50%" stopColor="#f59e0b" stopOpacity={0.2} />
                <stop offset="95%" stopColor="#10b981" stopOpacity={0.0} />
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
            <XAxis dataKey="label" stroke="#64748b" fontSize={11} fontStyle="mono" />
            <YAxis domain={[0, 100]} stroke="#64748b" fontSize={11} unit="%" />
            <Tooltip
              content={({ active, payload }) => {
                if (active && payload && payload.length) {
                  const data = payload[0].payload;
                  return (
                    <div className="custom-chart-tooltip font-mono text-xs">
                      <p className="font-bold text-slate-200">{data.label} (t={data.time.toFixed(1)}s)</p>
                      <p className="text-rose-400 font-bold mt-1">Manipulation Risk: {data.risk}%</p>
                      <p className="text-slate-400">Stage 1 (AV Sync): {data.stage1}%</p>
                      <p className="text-slate-400">Stage 2 (Forensics): {data.stage2}%</p>
                      {data.raw.top_anomaly && (
                        <p className="text-amber-400 text-[11px] mt-1 border-t border-slate-700 pt-1">
                          • {data.raw.top_anomaly}
                        </p>
                      )}
                    </div>
                  );
                }
                return null;
              }}
            />
            <ReferenceLine y={65} stroke="#ef4444" strokeDasharray="3 3" label={{ value: 'High Risk (65%)', fill: '#ef4444', fontSize: 10, position: 'insideTopRight' }} />
            <ReferenceLine y={35} stroke="#10b981" strokeDasharray="3 3" label={{ value: 'Natural Bound (35%)', fill: '#10b981', fontSize: 10, position: 'insideBottomRight' }} />
            <Area
              type="monotone"
              dataKey="risk"
              stroke="#ef4444"
              strokeWidth={2}
              fillOpacity={1}
              fill="url(#riskGrad)"
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>

      {/* Selected Window Inspector */}
      {selectedWindow && (
        <div className="mt-4 p-3 bg-slate-950/40 border border-slate-800 rounded-lg flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs font-mono">
          <div className="flex items-center space-x-2">
            <Clock className="w-4 h-4 text-indigo-400" />
            <span className="text-slate-400">Selected Interval:</span>
            <strong className="text-slate-200">
              {selectedWindow.timestamp_label} ({selectedWindow.start_time.toFixed(1)}s – {selectedWindow.end_time.toFixed(1)}s)
            </strong>
          </div>
          <div className="flex items-center space-x-4">
            <span>
              Risk: <strong className="text-slate-100">{Math.round(selectedWindow.risk * 100)}%</strong>
            </span>
            <span>
              Top Flag: <strong className="text-amber-400">{selectedWindow.top_anomaly || 'None (Normal)'}</strong>
            </span>
          </div>
        </div>
      )}
    </div>
  );
}
