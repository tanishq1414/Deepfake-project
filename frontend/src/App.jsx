import React, { useState, useEffect } from 'react';
import Header from './components/Header';
import VideoUploader from './components/VideoUploader';
import LiveCamera from './components/LiveCamera';
import LiveScreenShare from './components/LiveScreenShare';
import VerdictCard from './components/VerdictCard';
import StageBreakdown from './components/StageBreakdown';
import SignalAnalysis from './components/SignalAnalysis';
import RiskTimeline from './components/RiskTimeline';
import EvidenceViewer from './components/EvidenceViewer';
import EvaluationModal from './components/EvaluationModal';
import DebugPanel from './components/DebugPanel';
import {
  getSamples,
  analyzeUploadedVideo,
  analyzeSampleVideo,
  getEvaluationMetrics
} from './services/api';
import { AlertCircle, Upload, Camera, Monitor } from 'lucide-react';

export default function App() {
  const [activeTab, setActiveTab] = useState('upload'); // 'upload' | 'camera' | 'screenshare'
  const [samples, setSamples] = useState([]);
  const [selectedSample, setSelectedSample] = useState(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [analysisStep, setAnalysisStep] = useState('');
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [isEvaluationOpen, setIsEvaluationOpen] = useState(false);
  const [evaluationMetrics, setEvaluationMetrics] = useState(null);
  const [isDebugOpen, setIsDebugOpen] = useState(false);
  const [liveTelemetry, setLiveTelemetry] = useState(null);

  // Load sample test videos and evaluation metrics on mount
  useEffect(() => {
    async function init() {
      try {
        const sampleList = await getSamples();
        setSamples(sampleList);
        if (sampleList.length > 0) {
          setSelectedSample(sampleList[0]);
        }
        const metrics = await getEvaluationMetrics();
        setEvaluationMetrics(metrics);
      } catch (err) {
        console.error('Initialization error:', err);
      }
    }
    init();
  }, []);

  const handleSelectSample = (sample) => {
    setSelectedSample(sample);
    setSelectedFile(null);
    setError(null);
  };

  const handleSelectFile = (file) => {
    setSelectedFile(file);
    setSelectedSample(null);
    setError(null);
  };

  const handleAnalyze = async () => {
    setIsAnalyzing(true);
    setError(null);
    setAnalysisStep('Ingesting stream and extracting frames...');

    try {
      let analysisResult;
      if (selectedFile) {
        setAnalysisStep('Uploading and running multi-modal detection...');
        analysisResult = await analyzeUploadedVideo(selectedFile);
      } else if (selectedSample) {
        setAnalysisStep(`Analyzing ${selectedSample.title}...`);
        analysisResult = await analyzeSampleVideo(selectedSample.id);
      }

      setResult(analysisResult);
      setAnalysisStep('Complete');
    } catch (err) {
      console.error('Analysis failed:', err);
      setError(
        err.response?.data?.detail ||
          err.message ||
          'Failed to complete video verification analysis. Please try again.'
      );
    } finally {
      setIsAnalyzing(false);
      setAnalysisStep('');
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col justify-between">
      <div>
        <Header
          onOpenEvaluation={() => setIsEvaluationOpen(true)}
          onToggleDebug={() => setIsDebugOpen(!isDebugOpen)}
          isDebugOpen={isDebugOpen}
          isAnalyzing={isAnalyzing}
        />

        <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">
          {/* Top Source Mode Selector */}
          <div className="flex items-center justify-center">
            <div className="bg-slate-900 border border-slate-800 p-1 rounded-xl flex space-x-1 shadow-sm">
              <button
                onClick={() => setActiveTab('upload')}
                className={`px-5 py-2 rounded-lg text-xs font-mono font-semibold flex items-center space-x-2 transition ${
                  activeTab === 'upload'
                    ? 'bg-indigo-600 text-white shadow-sm'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                }`}
              >
                <Upload className="w-3.5 h-3.5" />
                <span>Upload Video</span>
              </button>

              <button
                onClick={() => setActiveTab('camera')}
                className={`px-5 py-2 rounded-lg text-xs font-mono font-semibold flex items-center space-x-2 transition ${
                  activeTab === 'camera'
                    ? 'bg-indigo-600 text-white shadow-sm'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                }`}
              >
                <Camera className="w-3.5 h-3.5" />
                <span>Live Camera</span>
              </button>

              <button
                onClick={() => setActiveTab('screenshare')}
                className={`px-5 py-2 rounded-lg text-xs font-mono font-semibold flex items-center space-x-2 transition ${
                  activeTab === 'screenshare'
                    ? 'bg-indigo-600 text-white shadow-sm'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60'
                }`}
              >
                <Monitor className="w-3.5 h-3.5" />
                <span>Screen Share</span>
              </button>
            </div>
          </div>

          {/* TAB 1: UPLOAD VIDEO */}
          {activeTab === 'upload' && (
            <div className="space-y-8 animate-fadeIn">
              <VideoUploader
                samples={samples}
                selectedSample={selectedSample}
                onSelectSample={handleSelectSample}
                selectedFile={selectedFile}
                onSelectFile={handleSelectFile}
                onAnalyze={handleAnalyze}
                isAnalyzing={isAnalyzing}
                analysisStep={analysisStep}
              />

              {error && (
                <div className="bg-rose-950/40 border border-rose-800/80 rounded-xl p-4 flex items-center space-x-3 text-rose-300 text-xs font-mono">
                  <AlertCircle className="w-5 h-5 flex-shrink-0 text-rose-400" />
                  <span>{error}</span>
                </div>
              )}

              {result && (
                <div className="space-y-8 animate-fadeIn">
                  <VerdictCard result={result} />
                  <StageBreakdown
                    stage1={result.stage1}
                    stage2={result.stage2}
                    stage3={result.stage3}
                  />
                  <SignalAnalysis signals={result.signals} />
                  <RiskTimeline timeline={result.timeline} />
                  <EvidenceViewer evidence={result.evidence} />
                </div>
              )}
            </div>
          )}

          {/* TAB 2: LIVE CAMERA */}
          {activeTab === 'camera' && (
            <div className="animate-fadeIn">
              <LiveCamera onDebugUpdate={(tel) => setLiveTelemetry(tel)} />
            </div>
          )}

          {/* TAB 3: SCREEN SHARE */}
          {activeTab === 'screenshare' && (
            <div className="animate-fadeIn">
              <LiveScreenShare onDebugUpdate={(tel) => setLiveTelemetry(tel)} />
            </div>
          )}
        </main>
      </div>

      {/* Footer */}
      <footer className="border-t border-slate-800/80 py-6 text-center text-xs text-slate-500 font-mono">
        <p>SIH 2026 USICT028 • DeepGuard Real-Time Deepfake Detection Platform</p>
      </footer>

      {/* Developer Debug Console */}
      <DebugPanel
        isOpen={isDebugOpen}
        onClose={() => setIsDebugOpen(false)}
        telemetry={liveTelemetry}
        staticResult={result}
      />

      {/* Evaluation Modal */}
      <EvaluationModal
        isOpen={isEvaluationOpen}
        onClose={() => setIsEvaluationOpen(false)}
        metrics={evaluationMetrics}
      />
    </div>
  );
}
