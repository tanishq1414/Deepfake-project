import React from 'react';
import { Shield, BarChart3, Terminal } from 'lucide-react';

export default function Header({ onOpenEvaluation, onToggleDebug, isDebugOpen }) {
  return (
    <header className="border-b border-slate-800 bg-slate-900/90 sticky top-0 z-40 backdrop-blur-sm shadow-sm">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
        <div className="flex items-center space-x-3">
          <div className="w-10 h-10 rounded-lg bg-slate-800 border border-slate-700 flex items-center justify-center text-slate-100 shadow-sm">
            <Shield className="w-5 h-5 text-emerald-400" />
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <span className="text-lg font-bold tracking-tight text-white font-mono">DEEPGUARD</span>
              <span className="text-xs px-2 py-0.5 rounded bg-slate-800 text-slate-300 font-medium border border-slate-700 font-mono">
                PHASE 1 MVP
              </span>
            </div>
            <p className="text-xs text-slate-400">AI Media Verification & Forensics Platform</p>
          </div>
        </div>

        <div className="flex items-center space-x-3">
          <div className="hidden sm:flex items-center space-x-2 text-xs text-slate-400 border-r border-slate-800 pr-3 font-mono">
            <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse"></span>
            <span className="text-slate-300">ENGINE ONLINE</span>
            <span>•</span>
            <span>SIH 2026</span>
          </div>

          <button
            onClick={onToggleDebug}
            className={`inline-flex items-center space-x-1.5 px-2.5 py-1.5 text-xs font-medium rounded-md font-mono border transition ${
              isDebugOpen
                ? 'bg-indigo-950/60 border-indigo-500 text-indigo-300'
                : 'bg-slate-800 text-slate-300 hover:bg-slate-700 hover:text-white border-slate-700'
            }`}
            title="Toggle Developer Debug Console"
          >
            <Terminal className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">Debug</span>
          </button>

          <button
            onClick={onOpenEvaluation}
            className="inline-flex items-center space-x-2 px-3 py-1.5 text-xs font-medium rounded-md bg-slate-800 text-slate-200 hover:bg-slate-700 hover:text-white border border-slate-700 transition font-mono"
          >
            <BarChart3 className="w-4 h-4 text-indigo-400" />
            <span>Benchmark Metrics</span>
          </button>
        </div>
      </div>
    </header>
  );
}
