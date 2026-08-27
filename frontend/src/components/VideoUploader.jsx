import React, { useState, useRef } from 'react';
import { Upload, FileVideo, CheckCircle2, Play, AlertCircle, Loader2 } from 'lucide-react';

export default function VideoUploader({
  samples,
  selectedSample,
  onSelectSample,
  selectedFile,
  onSelectFile,
  onAnalyze,
  isAnalyzing,
  analysisStep
}) {
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef(null);

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      const file = e.dataTransfer.files[0];
      onSelectFile(file);
    }
  };

  const handleFileInputChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      onSelectFile(e.target.files[0]);
    }
  };

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-6 shadow-sm">
      <div className="flex items-center justify-between mb-4">
        <div>
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
            1. Media Ingestion
          </h2>
          <p className="text-xs text-slate-400">
            Upload a video file (.mp4, .mov, .webm) or select a calibrated test sample
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Upload Dropzone */}
        <div className="lg:col-span-6 flex flex-col justify-between">
          <div
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            className={`border-2 border-dashed rounded-lg p-6 text-center cursor-pointer transition flex flex-col items-center justify-center min-h-[170px] ${
              isDragging
                ? 'border-indigo-500 bg-indigo-950/20'
                : selectedFile
                ? 'border-slate-700 bg-slate-800/40'
                : 'border-slate-800 hover:border-slate-700 bg-slate-950/40'
            }`}
          >
            <input
              type="file"
              ref={fileInputRef}
              onChange={handleFileInputChange}
              accept="video/mp4,video/quicktime,video/webm"
              className="hidden"
            />
            {selectedFile ? (
              <div className="flex flex-col items-center">
                <FileVideo className="w-8 h-8 text-indigo-400 mb-2" />
                <p className="text-sm font-medium text-slate-200 truncate max-w-[280px]">
                  {selectedFile.name}
                </p>
                <p className="text-xs text-slate-400 mt-1">
                  {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB • Ready to analyze
                </p>
              </div>
            ) : (
              <div className="flex flex-col items-center">
                <Upload className="w-8 h-8 text-slate-500 mb-2" />
                <p className="text-sm font-medium text-slate-300">
                  Click to browse or drop video file here
                </p>
                <p className="text-xs text-slate-500 mt-1">
                  Supports MP4, MOV, WEBM (Max 150 frames analyzed)
                </p>
              </div>
            )}
          </div>
        </div>

        {/* Quick Sample Selector */}
        <div className="lg:col-span-6 flex flex-col justify-between">
          <div>
            <span className="text-xs font-medium text-slate-400 mb-2 block">
              Or Choose Benchmark Verification Sample:
            </span>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              {samples.map((s) => {
                const isSelected = selectedSample?.id === s.id && !selectedFile;
                return (
                  <button
                    key={s.id}
                    onClick={() => onSelectSample(s)}
                    className={`p-2.5 rounded-lg border text-left transition flex flex-col justify-between ${
                      isSelected
                        ? 'border-indigo-500 bg-indigo-950/30 text-white'
                        : 'border-slate-800 bg-slate-950/40 text-slate-300 hover:border-slate-700 hover:bg-slate-800/40'
                    }`}
                  >
                    <div className="flex items-center justify-between w-full mb-1">
                      <span className="text-xs font-semibold truncate">{s.title}</span>
                      <span
                        className={`text-[10px] px-1.5 py-0.5 rounded font-mono ${
                          s.category === 'natural'
                            ? 'bg-emerald-950/60 text-emerald-400 border border-emerald-800/50'
                            : s.category === 'deepfake'
                            ? 'bg-rose-950/60 text-rose-400 border border-rose-800/50'
                            : 'bg-amber-950/60 text-amber-400 border border-amber-800/50'
                        }`}
                      >
                        {s.category.toUpperCase()}
                      </span>
                    </div>
                    <p className="text-[11px] text-slate-400 line-clamp-2">{s.description}</p>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </div>

      {/* Action Footer */}
      <div className="mt-5 pt-4 border-t border-slate-800/80 flex flex-col sm:flex-row items-center justify-between gap-3">
        <div className="text-xs text-slate-400 flex items-center space-x-2">
          {isAnalyzing ? (
            <div className="flex items-center space-x-2 text-indigo-400 font-mono">
              <Loader2 className="w-4 h-4 animate-spin" />
              <span>{analysisStep || 'Analyzing multi-modal forensic signals...'}</span>
            </div>
          ) : (
            <span className="text-slate-400 font-mono text-xs">
              Selected:{' '}
              <strong className="text-slate-200">
                {selectedFile ? selectedFile.name : selectedSample ? selectedSample.title : 'None'}
              </strong>
            </span>
          )}
        </div>

        <button
          onClick={onAnalyze}
          disabled={isAnalyzing || (!selectedFile && !selectedSample)}
          className={`w-full sm:w-auto px-6 py-2.5 rounded-lg text-sm font-semibold flex items-center justify-center space-x-2 transition shadow-sm ${
            isAnalyzing || (!selectedFile && !selectedSample)
              ? 'bg-slate-800 text-slate-500 cursor-not-allowed border border-slate-700'
              : 'bg-indigo-600 hover:bg-indigo-500 text-white border border-indigo-500'
          }`}
        >
          {isAnalyzing ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin" />
              <span>Analyzing Video...</span>
            </>
          ) : (
            <>
              <Play className="w-4 h-4 fill-current" />
              <span>Run Verification Analysis</span>
            </>
          )}
        </button>
      </div>
    </div>
  );
}
