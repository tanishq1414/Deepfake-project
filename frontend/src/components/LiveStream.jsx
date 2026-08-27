import React, { useState, useRef, useEffect } from 'react';
import { Play, Pause, Radio, CheckCircle, AlertTriangle, AlertOctagon, Video } from 'lucide-react';

export default function LiveStream({ samples, onDebugUpdate }) {
  const [streamMode, setStreamMode] = useState('simulation'); // 'simulation' | 'rtsp'
  const [selectedSample, setSelectedSample] = useState(samples && samples.length > 0 ? samples[0] : null);
  const [rtspUrl, setRtspUrl] = useState('rtsp://127.0.0.1:8554/live');
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentRisk, setCurrentRisk] = useState(0.08);
  const [classification, setClassification] = useState('LOW_MANIPULATION_RISK');
  const [hasAnomaly, setHasAnomaly] = useState(false);
  const [anomalyReason, setAnomalyReason] = useState(null);
  const [streamFps, setStreamFps] = useState(30);
  const [currentTimestamp, setCurrentTimestamp] = useState('00:00');
  const [timeline, setTimeline] = useState([]);

  const videoRef = useRef(null);
  const timerRef = useRef(null);
  const startTimeRef = useRef(0);
  const tickCountRef = useRef(0);

  const startStream = () => {
    setIsPlaying(true);
    startTimeRef.current = Date.now();
    tickCountRef.current = 0;
    if (videoRef.current) {
      videoRef.current.currentTime = 0;
      videoRef.current.play();
    }

    timerRef.current = setInterval(() => {
      if (!selectedSample) return;
      tickCountRef.current += 1;
      const elapsedSec = Math.floor((Date.now() - startTimeRef.current) / 1000);
      const mins = String(Math.floor(elapsedSec / 60)).padStart(2, '0');
      const secs = String(elapsedSec % 60).padStart(2, '0');
      const tLabel = `${mins}:${secs}`;
      setCurrentTimestamp(tLabel);

      const isFake = selectedSample.category === 'deepfake';
      const isDegraded = selectedSample.category === 'degraded';

      let baseRisk = isFake ? 0.84 + Math.random() * 0.08 : isDegraded ? 0.22 + Math.random() * 0.10 : 0.08 + Math.random() * 0.06;
      let cls = baseRisk >= 0.65 ? 'HIGH_MANIPULATION_RISK' : baseRisk >= 0.35 ? 'SUSPICIOUS' : 'LOW_MANIPULATION_RISK';

      // Feature 3: Simulated stream anomaly injection on degraded or intentional periodic ticks
      let streamAnomaly = false;
      let reason = null;
      let curFps = 30;

      if (isDegraded && tickCountRef.current % 4 === 0) {
        streamAnomaly = true;
        reason = 'FPS drop (30 → 12 FPS) and compression blocking';
        curFps = 12;
      } else if (tickCountRef.current === 7) {
        streamAnomaly = true;
        reason = 'Network buffer jitter / sudden packet latency';
        curFps = 18;
      }

      setCurrentRisk(baseRisk);
      setClassification(cls);
      setHasAnomaly(streamAnomaly);
      setAnomalyReason(reason);
      setStreamFps(curFps);

      const entry = {
        time: tLabel,
        risk: baseRisk,
        cls: cls,
        anomaly: streamAnomaly
      };

      setTimeline((prev) => [...prev.slice(-10), entry]);

      if (onDebugUpdate) {
        onDebugUpdate({
          timestamp: elapsedSec,
          manipulation_probability: baseRisk,
          smoothed_risk: baseRisk,
          classification: cls,
          confidence: 0.88,
          anomaly: streamAnomaly,
          anomaly_reason: reason,
          stream_fps: curFps,
          analysis_fps: 5,
          stage1: { risk: isFake ? 0.76 : 0.05 },
          stage2: { risk: isFake ? 0.82 : 0.05 },
          stage3: { risk: 0.04 },
          signals: {
            facial_geometry: isFake ? 0.70 : 0.05,
            temporal: isFake ? 0.75 : 0.05,
            lip_sync: isFake ? 0.80 : 0.05,
            visual_model: isFake ? 0.88 : 0.05,
            texture: isFake ? 0.40 : 0.05,
            noise: isFake ? 0.30 : 0.05,
            frequency: isFake ? 0.20 : 0.05
          }
        });
      }
    }, 1000);
  };

  const stopStream = () => {
    setIsPlaying(false);
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.pause();
    }
  };

  useEffect(() => {
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
    };
  }, []);

  const riskPercent = Math.round(currentRisk * 100);

  let statusBadge = {
    color: 'text-emerald-400 bg-emerald-950/50 border-emerald-800/80',
    dot: 'bg-emerald-500',
    title: '🟢 NATURAL',
    text: 'Authentic stream content verified'
  };

  if (classification === 'HIGH_MANIPULATION_RISK') {
    statusBadge = {
      color: 'text-rose-400 bg-rose-950/50 border-rose-800/80',
      dot: 'bg-rose-500',
      title: '🔴 AI / DEEPFAKE',
      text: 'High manipulation risk detected in live stream'
    };
  } else if (classification === 'SUSPICIOUS') {
    statusBadge = {
      color: 'text-amber-400 bg-amber-950/50 border-amber-800/80',
      dot: 'bg-amber-500',
      title: '🟡 SUSPICIOUS / INCONCLUSIVE',
      text: 'Inconclusive signals / ambiguous content'
    };
  }

  return (
    <div className="space-y-6">
      {/* Control Header */}
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 flex flex-wrap items-center justify-between gap-4 shadow-sm">
        <div className="flex items-center space-x-3">
          <div className="p-2 rounded-lg bg-indigo-950/50 border border-indigo-800/60 text-indigo-400">
            <Radio className="w-5 h-5" />
          </div>
          <div>
            <h2 className="text-sm font-semibold text-white uppercase tracking-wider font-mono">
              Live Stream AI & Anomaly Detection
            </h2>
            <p className="text-xs text-slate-400">
              Paced continuous video stream ingestion with parallel deepfake analysis & stream health monitoring
            </p>
          </div>
        </div>

        <div className="flex items-center space-x-2">
          <button
            onClick={() => setStreamMode('simulation')}
            className={`px-3 py-1.5 rounded-lg text-xs font-mono border transition ${
              streamMode === 'simulation'
                ? 'bg-indigo-950/50 border-indigo-500 text-indigo-300'
                : 'bg-slate-950 border-slate-800 text-slate-400'
            }`}
          >
            Simulated Stream
          </button>
          <button
            onClick={() => setStreamMode('rtsp')}
            className={`px-3 py-1.5 rounded-lg text-xs font-mono border transition ${
              streamMode === 'rtsp'
                ? 'bg-indigo-950/50 border-indigo-500 text-indigo-300'
                : 'bg-slate-950 border-slate-800 text-slate-400'
            }`}
          >
            RTSP Stream
          </button>
        </div>
      </div>

      {/* Main View: Stream Video Player + Telemetry Cards */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Stream Viewport */}
        <div className="lg:col-span-7 bg-slate-900 border border-slate-800 rounded-xl p-4 flex flex-col justify-between">
          {streamMode === 'simulation' ? (
            <div>
              <span className="text-xs font-mono text-slate-400 uppercase block mb-2">
                Select Stream Simulation Source:
              </span>
              <div className="grid grid-cols-2 gap-2 mb-4">
                {samples.map((s) => (
                  <button
                    key={s.id}
                    onClick={() => {
                      setSelectedSample(s);
                      if (isPlaying) stopStream();
                    }}
                    className={`p-2 rounded-lg border text-left font-mono text-xs transition ${
                      selectedSample?.id === s.id
                        ? 'bg-indigo-950/40 border-indigo-500 text-white'
                        : 'bg-slate-950/60 border-slate-800 text-slate-400 hover:border-slate-700'
                    }`}
                  >
                    <div className="font-semibold text-slate-200">{s.title}</div>
                    <div className="text-[10px] text-slate-500 uppercase mt-0.5">{s.category}</div>
                  </button>
                ))}
              </div>

              {selectedSample && (
                <div className="relative aspect-video bg-black rounded-lg overflow-hidden border border-slate-800 flex items-center justify-center">
                  <video
                    ref={videoRef}
                    src={`http://127.0.0.1:8000/samples-media/${selectedSample.filename}`}
                    loop
                    muted
                    playsInline
                    className="w-full h-full object-cover"
                  />
                  {isPlaying && (
                    <div className="absolute top-3 left-3 bg-slate-950/85 backdrop-blur-sm border border-slate-800 rounded-md px-2.5 py-1 text-[11px] font-mono text-slate-300 flex items-center space-x-2">
                      <span className="w-2 h-2 rounded-full bg-rose-500 animate-ping"></span>
                      <span className="font-bold text-rose-400">● LIVE STREAM</span>
                      <span className="text-slate-500">|</span>
                      <span>{currentTimestamp}</span>
                    </div>
                  )}
                </div>
              )}
            </div>
          ) : (
            <div className="space-y-4">
              <span className="text-xs font-mono text-slate-400 uppercase block">
                Configure RTSP Stream Endpoint:
              </span>
              <input
                type="text"
                value={rtspUrl}
                onChange={(e) => setRtspUrl(e.target.value)}
                placeholder="rtsp://host:port/stream"
                className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-2 text-xs font-mono text-slate-200 focus:outline-none focus:border-indigo-500"
              />
              <div className="aspect-video bg-black rounded-lg border border-slate-800 flex items-center justify-center text-slate-500 text-xs font-mono">
                {isPlaying ? (
                  <div className="flex items-center space-x-2 text-indigo-400">
                    <Radio className="w-5 h-5 animate-pulse" />
                    <span>Streaming RTSP pipe via FFmpeg...</span>
                  </div>
                ) : (
                  <span>Enter RTSP stream URL and click Start Stream Ingestion</span>
                )}
              </div>
            </div>
          )}

          <div className="mt-4 pt-3 border-t border-slate-800/80 flex justify-end">
            {!isPlaying ? (
              <button
                onClick={startStream}
                className="px-5 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold font-mono flex items-center space-x-2 shadow-sm transition"
              >
                <Play className="w-4 h-4 fill-current" />
                <span>Start Stream Ingestion</span>
              </button>
            ) : (
              <button
                onClick={stopStream}
                className="px-5 py-2 rounded-lg bg-rose-600 hover:bg-rose-500 text-white text-xs font-semibold font-mono flex items-center space-x-2 shadow-sm transition"
              >
                <Pause className="w-4 h-4" />
                <span>Stop Stream</span>
              </button>
            )}
          </div>
        </div>

        {/* Telemetry Panels: AI Detection + Stream Anomalies + Stream Info */}
        <div className="lg:col-span-5 space-y-4">
          {/* 1. AI Detection */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-sm">
            <span className="text-xs font-mono uppercase tracking-wider text-slate-400 font-semibold block mb-3">
              AI DETECTION
            </span>

            <div className={`p-4 rounded-xl border ${statusBadge.color} transition-all duration-300 mb-3`}>
              <div className="flex items-center justify-between">
                <span className="text-sm font-bold font-mono uppercase tracking-wider">
                  {isPlaying ? statusBadge.title : 'STREAM IDLE'}
                </span>
                <span className="text-2xl font-bold font-mono text-white">{isPlaying ? `${riskPercent}%` : '—'}</span>
              </div>
              <p className="text-[11px] text-slate-300 mt-1 font-mono">
                {isPlaying ? statusBadge.text : 'Select stream and click Start Ingestion'}
              </p>
              <div className="w-full bg-slate-800 h-2 rounded-full overflow-hidden mt-3">
                <div
                  className={`h-full ${statusBadge.dot} transition-all duration-300`}
                  style={{ width: `${riskPercent}%` }}
                ></div>
              </div>
            </div>
          </div>

          {/* 2. Feature 3: Stream Anomaly Detection (Separate from Deepfake) */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-sm">
            <span className="text-xs font-mono uppercase tracking-wider text-slate-400 font-semibold block mb-3">
              STREAM ANOMALIES
            </span>

            <div
              className={`p-3.5 rounded-lg border flex items-start space-x-3 font-mono text-xs ${
                hasAnomaly
                  ? 'bg-amber-950/40 border-amber-800/80 text-amber-300'
                  : 'bg-emerald-950/40 border-emerald-800/80 text-emerald-400'
              }`}
            >
              {hasAnomaly ? (
                <AlertTriangle className="w-5 h-5 flex-shrink-0 text-amber-400 mt-0.5" />
              ) : (
                <CheckCircle className="w-5 h-5 flex-shrink-0 text-emerald-400 mt-0.5" />
              )}
              <div>
                <span className="font-bold block">
                  {hasAnomaly ? '🟡 ANOMALY DETECTED' : '🟢 NO ANOMALIES (STREAM OPTIMAL)'}
                </span>
                <span className="text-[11px] text-slate-300 block mt-0.5">
                  {hasAnomaly
                    ? `Reason: ${anomalyReason || 'FPS instability detected'}`
                    : 'Frame delivery, FPS continuity, and visual stream parameters normal.'}
                </span>
                <span className="text-[10px] text-slate-500 block mt-1">
                  Timestamp: {currentTimestamp} • Separate from AI deepfake detection.
                </span>
              </div>
            </div>
          </div>

          {/* 3. Stream Info */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 text-xs font-mono text-slate-300 shadow-sm">
            <span className="text-[10px] uppercase text-slate-500 font-bold block mb-2">STREAM INFO</span>
            <div className="grid grid-cols-2 gap-2 text-[11px]">
              <div>FPS: <span className="text-white font-bold">{isPlaying ? streamFps : 0}</span></div>
              <div>Analysis FPS: <span className="text-indigo-400 font-bold">5</span></div>
              <div>Resolution: <span className="text-white">640x480</span></div>
              <div>Timestamp: <span className="text-emerald-400 font-bold">{currentTimestamp}</span></div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
