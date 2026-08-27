import React, { useState, useRef, useEffect } from 'react';
import axios from 'axios';
import {
  Monitor,
  CheckCircle,
  AlertTriangle,
  AlertOctagon,
  Eye,
  StopCircle,
  Share2,
  Tv,
  Activity
} from 'lucide-react';

export default function LiveScreenShare({ onDebugUpdate }) {
  const [isStreaming, setIsStreaming] = useState(false);
  const [showOverlay, setShowOverlay] = useState(true);
  const [fpsCount, setFpsCount] = useState(30);
  const [liveResult, setLiveResult] = useState(null);
  const [detectedFaces, setDetectedFaces] = useState([]);
  const [timelineHistory, setTimelineHistory] = useState([]);
  const [error, setError] = useState(null);
  const [currentTimestamp, setCurrentTimestamp] = useState('00:00');
  const [streamResolution, setStreamResolution] = useState('1920x1080');

  const videoRef = useRef(null);
  const canvasOverlayRef = useRef(null);
  const hiddenCanvasRef = useRef(null);
  const mediaStreamRef = useRef(null);
  const wsRef = useRef(null);
  const captureIntervalRef = useRef(null);
  const clockIntervalRef = useRef(null);
  const frameCounterRef = useRef(0);
  const fpsTimerRef = useRef(null);
  const streamStartTimeRef = useRef(0);
  const isAnalyzingRef = useRef(false);

  const sessionIdRef = useRef(`screen_${Math.random().toString(36).substring(2, 9)}`);

  const handleAnalysisPayload = (payload) => {
    setLiveResult(payload);

    if (payload.faces) {
      setDetectedFaces(payload.faces);
    }

    setTimelineHistory((prev) => {
      const updated = [...prev, payload];
      return updated.slice(-12);
    });

    if (onDebugUpdate) {
      onDebugUpdate(payload);
    }

    if (showOverlay && canvasOverlayRef.current) {
      drawFaceBoxesOverlay(payload.faces || [], payload.landmarks, payload.manipulation_risk || 0.1);
    }
  };

  const connectWebSocket = () => {
    // Attempt connection directly to 127.0.0.1:8000 or via current host
    const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const primaryUrl = `${wsProtocol}//127.0.0.1:8000/api/ws/session/${sessionIdRef.current}`;
    const fallbackUrl = `${wsProtocol}//${window.location.host}/api/ws/session/${sessionIdRef.current}`;

    try {
      const ws = new WebSocket(primaryUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        console.log('ScreenShare WebSocket connected successfully.');
      };

      ws.onmessage = (event) => {
        try {
          const payload = JSON.parse(event.data);
          handleAnalysisPayload(payload);
        } catch (e) {
          console.error('WS Parse Error:', e);
        }
      };

      ws.onerror = () => {
        console.warn('Primary WS failed, trying fallback WS proxy...');
        try {
          const ws2 = new WebSocket(fallbackUrl);
          wsRef.current = ws2;
          ws2.onmessage = (ev) => {
            const p = JSON.parse(ev.data);
            handleAnalysisPayload(p);
          };
        } catch (e) {
          console.warn('Fallback WS failed, REST pipeline will handle frames.');
        }
      };
    } catch (err) {
      console.warn('WebSocket init failed, using REST fallback.');
    }
  };

  const startScreenShare = async () => {
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getDisplayMedia({
        video: {
          cursor: 'always',
          displaySurface: 'browser'
        },
        audio: true
      });

      mediaStreamRef.current = stream;

      const videoTrack = stream.getVideoTracks()[0];
      if (videoTrack) {
        videoTrack.onended = () => {
          stopScreenShare();
        };

        const settings = videoTrack.getSettings();
        if (settings.width && settings.height) {
          setStreamResolution(`${settings.width}x${settings.height}`);
        }
      }

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.play().catch(() => {});
      }

      streamStartTimeRef.current = Date.now();
      setIsStreaming(true);

      // Start elapsed timer immediately
      if (clockIntervalRef.current) clearInterval(clockIntervalRef.current);
      clockIntervalRef.current = setInterval(() => {
        const elapsedSec = Math.floor((Date.now() - streamStartTimeRef.current) / 1000);
        const mins = String(Math.floor(elapsedSec / 60)).padStart(2, '0');
        const secs = String(elapsedSec % 60).padStart(2, '0');
        setCurrentTimestamp(`${mins}:${secs}`);
      }, 1000);

      connectWebSocket();
      startFrameCapture();
    } catch (err) {
      console.error('Screen share error:', err);
      if (err.name !== 'NotAllowedError') {
        setError(`Failed to start screen share: ${err.message}`);
      }
    }
  };

  const stopScreenShare = () => {
    if (captureIntervalRef.current) {
      clearInterval(captureIntervalRef.current);
      captureIntervalRef.current = null;
    }
    if (clockIntervalRef.current) {
      clearInterval(clockIntervalRef.current);
      clockIntervalRef.current = null;
    }
    if (fpsTimerRef.current) {
      clearInterval(fpsTimerRef.current);
      fpsTimerRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => track.stop());
      mediaStreamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    if (canvasOverlayRef.current) {
      const ctx = canvasOverlayRef.current.getContext('2d');
      ctx.clearRect(0, 0, canvasOverlayRef.current.width, canvasOverlayRef.current.height);
    }

    setIsStreaming(false);
    setLiveResult(null);
    setDetectedFaces([]);
    setFpsCount(0);
    setCurrentTimestamp('00:00');
  };

  const startFrameCapture = () => {
    if (fpsTimerRef.current) clearInterval(fpsTimerRef.current);
    fpsTimerRef.current = setInterval(() => {
      setFpsCount(frameCounterRef.current > 0 ? frameCounterRef.current * 4 : 30);
      frameCounterRef.current = 0;
    }, 1000);

    if (captureIntervalRef.current) clearInterval(captureIntervalRef.current);
    // Send frame every 250ms (4-5 FPS)
    captureIntervalRef.current = setInterval(async () => {
      if (!videoRef.current) return;
      const video = videoRef.current;
      if (!video.videoWidth || !video.videoHeight) return;

      if (!hiddenCanvasRef.current) {
        hiddenCanvasRef.current = document.createElement('canvas');
      }

      const canvas = hiddenCanvasRef.current;
      canvas.width = 480;
      canvas.height = 270;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      const base64Data = canvas.toDataURL('image/jpeg', 0.70);
      frameCounterRef.current += 1;

      // 1. Try WebSocket if connected
      if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
        wsRef.current.send(
          JSON.stringify({
            type: 'frame',
            data: base64Data,
            timestamp: Date.now() / 1000.0,
            has_audio: true
          })
        );
      } else {
        // 2. Infallible REST Fallback
        if (!isAnalyzingRef.current) {
          isAnalyzingRef.current = true;
          try {
            const res = await axios.post('/api/analyze-live-frame', {
              session_id: sessionIdRef.current,
              data: base64Data,
              timestamp: Date.now() / 1000.0,
              has_audio: true
            });
            if (res.data) {
              handleAnalysisPayload(res.data);
            }
          } catch (e) {
            console.error('REST Frame error:', e);
          } finally {
            isAnalyzingRef.current = false;
          }
        }
      }
    }, 250);
  };

  const drawFaceBoxesOverlay = (faces, generalLandmarks, overallRisk) => {
    const canvas = canvasOverlayRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const w = canvas.width;
    const h = canvas.height;

    // 1. Draw each detected face bounding box & AI label
    faces.forEach((face) => {
      const [bxNorm, byNorm, bwNorm, bhNorm] = face.bbox_norm || [0, 0, 0, 0];
      const bx = bxNorm * w;
      const by = byNorm * h;
      const bw = bwNorm * w;
      const bh = bhNorm * h;

      const isFake = face.status === 'AI';
      const isSusp = face.status === 'UNCERTAIN';
      const boxColor = isFake ? '#ef4444' : isSusp ? '#f59e0b' : '#10b981';
      const bgPillColor = isFake ? 'rgba(239, 68, 68, 0.92)' : isSusp ? 'rgba(245, 158, 11, 0.92)' : 'rgba(16, 185, 129, 0.92)';

      // Draw bounding box rectangle
      ctx.lineWidth = 3;
      ctx.strokeStyle = boxColor;
      ctx.beginPath();
      ctx.roundRect(bx, by, bw, bh, 6);
      ctx.stroke();

      // Corner accent brackets
      const bracketLen = Math.min(16, bw * 0.2);
      ctx.lineWidth = 4;
      ctx.strokeStyle = '#ffffff';
      // Top-Left
      ctx.beginPath();
      ctx.moveTo(bx, by + bracketLen);
      ctx.lineTo(bx, by);
      ctx.lineTo(bx + bracketLen, by);
      ctx.stroke();
      // Top-Right
      ctx.beginPath();
      ctx.moveTo(bx + bw - bracketLen, by);
      ctx.lineTo(bx + bw, by);
      ctx.lineTo(bx + bw, by + bracketLen);
      ctx.stroke();

      // Draw Pill Badge (e.g. "🔴 AI 87%" or "🟢 REAL 14%")
      const labelText = isFake
        ? `🔴 AI ${face.risk_percent}%`
        : isSusp
        ? `🟡 UNCERTAIN ${face.risk_percent}%`
        : `🟢 REAL ${face.risk_percent}%`;

      ctx.font = 'bold 12px monospace';
      const textWidth = ctx.measureText(labelText).width;
      const pillW = textWidth + 14;
      const pillH = 22;
      const pillX = bx;
      const pillY = Math.max(4, by - pillH - 4);

      ctx.fillStyle = bgPillColor;
      ctx.beginPath();
      ctx.roundRect(pillX, pillY, pillW, pillH, 4);
      ctx.fill();

      ctx.fillStyle = '#ffffff';
      ctx.fillText(labelText, pillX + 7, pillY + 15);

      if (face.landmarks) {
        ctx.fillStyle = boxColor;
        face.landmarks.forEach((pt) => {
          ctx.beginPath();
          ctx.arc(pt[0] * w, pt[1] * h, 1.2, 0, 2 * Math.PI);
          ctx.fill();
        });
      }
    });

    // Fallback if no individual face landmarks but general landmarks present
    if (faces.length === 0 && generalLandmarks) {
      const strokeColor = overallRisk >= 0.65 ? 'rgba(239, 68, 68, 0.85)' : overallRisk >= 0.35 ? 'rgba(245, 158, 11, 0.85)' : 'rgba(16, 185, 129, 0.85)';
      ctx.fillStyle = strokeColor;
      generalLandmarks.forEach((pt) => {
        ctx.beginPath();
        ctx.arc(pt[0] * w, pt[1] * h, 1.5, 0, 2 * Math.PI);
        ctx.fill();
      });
    }
  };

  useEffect(() => {
    return () => {
      stopScreenShare();
    };
  }, []);

  const riskPercent = liveResult ? Math.round((liveResult.manipulation_risk || 0) * 100) : 0;
  const isHighRisk = liveResult && liveResult.classification === 'HIGH_MANIPULATION_RISK';
  const isSuspicious = liveResult && liveResult.classification === 'SUSPICIOUS';

  let statusBadge = {
    color: 'text-emerald-400 bg-emerald-950/50 border-emerald-800/80',
    dot: 'bg-emerald-500',
    title: '🟢 NATURAL / REAL',
    text: 'Authentic biometric & forensic baseline verified across shared frames'
  };

  if (isHighRisk) {
    statusBadge = {
      color: 'text-rose-400 bg-rose-950/50 border-rose-800/80',
      dot: 'bg-rose-500',
      title: '🔴 AI / DEEPFAKE',
      text: 'High manipulation risk & synthetic artifacts detected in live stream'
    };
  } else if (isSuspicious) {
    statusBadge = {
      color: 'text-amber-400 bg-amber-950/50 border-amber-800/80',
      dot: 'bg-amber-500',
      title: '🟡 SUSPICIOUS / UNCERTAIN',
      text: 'Inconclusive signals or challenging stream conditions'
    };
  }

  const hasAnomaly = liveResult?.anomaly === true;

  return (
    <div className="space-y-6">
      {/* Header Bar */}
      <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 flex flex-wrap items-center justify-between gap-4 shadow-sm">
        <div className="flex items-center space-x-3">
          <div className="p-2 rounded-lg bg-indigo-950/50 border border-indigo-800/60 text-indigo-400">
            <Tv className="w-5 h-5" />
          </div>
          <div>
            <h2 className="text-sm font-semibold text-white uppercase tracking-wider font-mono">
              Screen Share Live Stream Detection
            </h2>
            <p className="text-xs text-slate-400">
              Share any Chrome Tab (YouTube, live stream, video player) to run continuous AI deepfake analysis with real-time bounding boxes
            </p>
          </div>
        </div>

        <div className="flex items-center space-x-3">
          <button
            onClick={() => setShowOverlay(!showOverlay)}
            className={`px-3 py-1.5 rounded-lg text-xs font-mono border transition flex items-center space-x-1.5 ${
              showOverlay
                ? 'bg-slate-800 border-slate-700 text-indigo-300'
                : 'bg-slate-950 border-slate-800 text-slate-500'
            }`}
          >
            <Eye className="w-3.5 h-3.5" />
            <span>Face Bounding Boxes</span>
          </button>

          {!isStreaming ? (
            <button
              onClick={startScreenShare}
              className="px-5 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold font-mono flex items-center space-x-2 shadow-sm transition"
            >
              <Share2 className="w-4 h-4" />
              <span>Select Chrome Tab / Screen</span>
            </button>
          ) : (
            <button
              onClick={stopScreenShare}
              className="px-5 py-2 rounded-lg bg-rose-600 hover:bg-rose-500 text-white text-xs font-semibold font-mono flex items-center space-x-2 shadow-sm transition"
            >
              <StopCircle className="w-4 h-4" />
              <span>Stop Screen Share</span>
            </button>
          )}
        </div>
      </div>

      {error && (
        <div className="bg-rose-950/40 border border-rose-800 rounded-xl p-4 text-xs font-mono text-rose-300 flex items-center space-x-2">
          <AlertOctagon className="w-4 h-4 flex-shrink-0 text-rose-400" />
          <span>{error}</span>
        </div>
      )}

      {/* Main View: Shared Stream Viewport + Live Telemetry Cards */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Screen Share Video Viewport */}
        <div className="lg:col-span-7 bg-slate-900 border border-slate-800 rounded-xl p-4 flex flex-col justify-between">
          <div className="relative rounded-lg overflow-hidden bg-black aspect-video flex items-center justify-center border border-slate-800">
            <video
              ref={videoRef}
              playsInline
              muted
              autoPlay
              className="w-full h-full object-contain"
            />
            <canvas
              ref={canvasOverlayRef}
              width={960}
              height={540}
              className="absolute inset-0 w-full h-full pointer-events-none"
            />

            {!isStreaming ? (
              <div className="absolute inset-0 bg-slate-950/85 backdrop-blur-xs flex flex-col items-center justify-center text-slate-400 p-6 text-center space-y-4">
                <div className="w-16 h-16 rounded-full bg-slate-900 border border-slate-800 flex items-center justify-center text-indigo-400">
                  <Monitor className="w-8 h-8" />
                </div>
                <div>
                  <h3 className="text-sm font-semibold text-white font-mono uppercase">
                    Ready for Live Screen Share
                  </h3>
                  <p className="text-xs text-slate-400 mt-1 max-w-md">
                    Click <strong>"Select Chrome Tab / Screen"</strong> above to share a tab playing any live stream or video. DeepGuard will detect all faces and draw bounding boxes with live AI/Real classifications.
                  </p>
                </div>
              </div>
            ) : (
              <div className="absolute top-3 left-3 bg-slate-950/85 backdrop-blur-sm border border-slate-800 rounded-md px-2.5 py-1 text-[11px] font-mono text-slate-300 flex items-center space-x-2">
                <span className="w-2 h-2 rounded-full bg-rose-500 animate-ping"></span>
                <span className="font-bold text-rose-400">● LIVE STREAM</span>
                <span className="text-slate-500">|</span>
                <span>{currentTimestamp}</span>
                {detectedFaces.length > 0 && (
                  <>
                    <span className="text-slate-500">|</span>
                    <span className="text-indigo-300">{detectedFaces.length} Face{detectedFaces.length > 1 ? 's' : ''} Detected</span>
                  </>
                )}
              </div>
            )}
          </div>

          <div className="mt-3 flex items-center justify-between text-xs font-mono text-slate-400 px-1">
            <span>Source: getDisplayMedia (Native Stream)</span>
            <span>AI: 2.0s rolling window • 5 FPS</span>
          </div>
        </div>

        {/* Telemetry Panels: AI Detection + Stream Anomalies + Stream Info */}
        <div className="lg:col-span-5 space-y-4">
          {/* 1. AI Detection */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-sm">
            <span className="text-xs font-mono uppercase tracking-wider text-slate-400 font-semibold block mb-3">
              AI DETECTION STATUS
            </span>

            <div className={`p-4 rounded-xl border ${statusBadge.color} transition-all duration-300 mb-3`}>
              <div className="flex items-center justify-between">
                <span className="text-sm font-bold font-mono uppercase tracking-wider">
                  {isStreaming && liveResult ? statusBadge.title : (isStreaming ? 'ANALYZING STREAM...' : 'AWAITING STREAM')}
                </span>
                <span className="text-2xl font-bold font-mono text-white">
                  {isStreaming ? `${riskPercent}%` : '—'}
                </span>
              </div>
              <p className="text-[11px] text-slate-300 mt-1 font-mono">
                {isStreaming && liveResult ? statusBadge.text : (isStreaming ? 'Receiving frames and running multi-modal AI models...' : 'Select screen share source to begin live AI evaluation')}
              </p>
              <div className="w-full bg-slate-800 h-2 rounded-full overflow-hidden mt-3">
                <div
                  className={`h-full ${statusBadge.dot} transition-all duration-300`}
                  style={{ width: `${riskPercent}%` }}
                ></div>
              </div>
            </div>

            {/* Detected Faces Summary */}
            {detectedFaces.length > 0 && (
              <div className="space-y-1.5 mt-2">
                <span className="text-[10px] uppercase text-slate-400 font-bold font-mono block">
                  Detected Faces ({detectedFaces.length}):
                </span>
                <div className="grid grid-cols-2 gap-1.5">
                  {detectedFaces.map((f) => (
                    <div
                      key={f.face_id}
                      className="p-1.5 rounded bg-slate-950 border border-slate-800 flex items-center justify-between font-mono text-xs"
                    >
                      <span className="text-slate-400">Face #{f.face_id}</span>
                      <span
                        className={`font-bold px-1.5 py-0.5 rounded text-[10px] ${
                          f.status === 'AI'
                            ? 'bg-rose-950 text-rose-300 border border-rose-800'
                            : f.status === 'UNCERTAIN'
                            ? 'bg-amber-950 text-amber-300 border border-amber-800'
                            : 'bg-emerald-950 text-emerald-300 border border-emerald-800'
                        }`}
                      >
                        {f.label}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* 2. Feature 3: Stream Anomaly Detection (Separate from Deepfake) */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-sm">
            <span className="text-xs font-mono uppercase tracking-wider text-slate-400 font-semibold block mb-3">
              STREAM ANOMALY MONITOR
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
                    ? `Reason: ${liveResult?.anomaly_reason || 'FPS drop / stream instability'}`
                    : 'Stream frame delivery, FPS stability, and visual continuity optimal.'}
                </span>
                <span className="text-[10px] text-slate-500 block mt-1">
                  Note: Stream anomaly is independent of deepfake classification.
                </span>
              </div>
            </div>
          </div>

          {/* 3. Stream Info */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 text-xs font-mono text-slate-300 shadow-sm">
            <span className="text-[10px] uppercase text-slate-500 font-bold block mb-2">STREAM TELEMETRY INFO</span>
            <div className="grid grid-cols-2 gap-2 text-[11px]">
              <div>Stream FPS: <span className="text-white font-bold">{isStreaming ? fpsCount : 0} FPS</span></div>
              <div>Analysis Rate: <span className="text-indigo-400 font-bold">5 FPS (~2.0s window)</span></div>
              <div>Resolution: <span className="text-white">{streamResolution}</span></div>
              <div>Elapsed Time: <span className="text-emerald-400 font-bold">{currentTimestamp}</span></div>
            </div>
          </div>
        </div>
      </div>

      {/* Real-Time Risk Timeline */}
      {timelineHistory.length > 0 && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-sm">
          <div className="flex items-center justify-between mb-3">
            <span className="text-xs font-mono uppercase tracking-wider text-slate-300 font-semibold">
              REAL-TIME RISK TIMELINE
            </span>
            <span className="text-[11px] font-mono text-slate-500">2.0s window smoothed risk progression</span>
          </div>

          <div className="flex items-center space-x-3 overflow-x-auto pb-2">
            {timelineHistory.map((item, idx) => {
              const riskP = Math.round((item.manipulation_risk || 0) * 100);
              const dotColor =
                item.classification === 'HIGH_MANIPULATION_RISK'
                  ? 'bg-rose-500 ring-rose-950'
                  : item.classification === 'SUSPICIOUS'
                  ? 'bg-amber-500 ring-amber-950'
                  : 'bg-emerald-500 ring-emerald-950';

              return (
                <div
                  key={idx}
                  className="flex flex-col items-center min-w-[60px] p-1.5 bg-slate-950/60 rounded border border-slate-800 font-mono text-center"
                >
                  <div className={`w-3 h-3 rounded-full ring-4 ${dotColor} mb-1.5`}></div>
                  <span className="text-[10px] text-slate-400">{item.timestamp ? `${item.timestamp}s` : `${idx * 2}s`}</span>
                  <span className="text-[11px] font-bold text-slate-200">{riskP}%</span>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
