import React, { useState } from 'react';
import { ShieldCheck, Eye, Lock, User, ArrowRight, Activity, Cpu, Radar } from 'lucide-react';
import { apiFetch, setAuthSession } from '../api';

export default function Login({ onLoginSuccess }) {
  const [username, setUsername] = useState('admin');
  const [password, setPassword] = useState('trackvision2026');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');
    setLoading(true);
    try {
      const data = await apiFetch('/api/auth/login', {
        method: 'POST',
        body: JSON.stringify({ username, password }),
      });
      setAuthSession(data.access_token, data.user);
      onLoginSuccess(data.user);
    } catch (err) {
      setError(err.message || 'Authentication failed');
    } finally {
      setLoading(false);
    }
  };

  const fillDemo = (u, p) => {
    setUsername(u);
    setPassword(p);
    setError('');
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex items-center justify-center p-6 relative overflow-hidden">
      {/* Subtle tactical grid backdrop */}
      <div
        className="absolute inset-0 opacity-20 pointer-events-none"
        style={{
          backgroundImage:
            'radial-gradient(circle at 20% 20%, rgba(6, 182, 212, 0.25), transparent 45%), radial-gradient(circle at 80% 80%, rgba(16, 185, 129, 0.18), transparent 45%)',
        }}
      />

      <div className="relative z-10 w-full max-w-5xl grid grid-cols-1 lg:grid-cols-12 rounded-2xl border border-slate-800/90 bg-slate-900/80 backdrop-blur-xl shadow-2xl overflow-hidden">
        {/* Left brand showcase */}
        <div className="lg:col-span-7 p-8 lg:p-10 bg-gradient-to-br from-slate-900 via-slate-900 to-cyan-950/40 border-b lg:border-b-0 lg:border-r border-slate-800 flex flex-col justify-between">
          <div>
            <div className="inline-flex items-center gap-2.5 px-3 py-1.5 rounded-full bg-cyan-500/10 border border-cyan-500/30 text-cyan-300 text-xs font-medium tracking-wide mb-6">
              <Radar className="w-3.5 h-3.5" />
              INTELLIGENT SURVEILLANCE & MOT RESEARCH PLATFORM
            </div>

            <div className="flex items-center gap-3 mb-4">
              <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-cyan-500 to-emerald-500 flex items-center justify-center shadow-lg shadow-cyan-500/20">
                <Eye className="w-6 h-6 text-slate-950" />
              </div>
              <div>
                <h1 className="text-2xl lg:text-3xl font-bold tracking-tight text-white">
                  TrackVision <span className="text-cyan-400">AI</span>
                </h1>
                <p className="text-xs text-slate-400">
                  Adaptive Data Preprocessing & Augmentation Analytics
                </p>
              </div>
            </div>

            <p className="text-sm text-slate-300 leading-relaxed mt-4 max-w-xl">
              Enterprise-grade multi-object pedestrian tracking for shopping malls, airports,
              university campuses, and industrial facilities — combining YOLO detection, DeepSORT
              identity re-identification, and controlled MOT17 ablation experimentation.
            </p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 mt-8">
            <div className="p-3.5 rounded-xl bg-slate-950/70 border border-slate-800">
              <Activity className="w-4 h-4 text-cyan-400 mb-2" />
              <div className="text-xs font-semibold text-white">DeepSORT + Kalman</div>
              <div className="text-[11px] text-slate-400 mt-0.5">
                Handles partial & full occlusions with ID recovery
              </div>
            </div>
            <div className="p-3.5 rounded-xl bg-slate-950/70 border border-slate-800">
              <Cpu className="w-4 h-4 text-emerald-400 mb-2" />
              <div className="text-xs font-semibold text-white">Adaptive Prep</div>
              <div className="text-[11px] text-slate-400 mt-0.5">
                Auto-detects low-light, noisy & crowded scenes
              </div>
            </div>
            <div className="p-3.5 rounded-xl bg-slate-950/70 border border-slate-800">
              <ShieldCheck className="w-4 h-4 text-amber-400 mb-2" />
              <div className="text-xs font-semibold text-white">MOT17 Benchmarks</div>
              <div className="text-[11px] text-slate-400 mt-0.5">
                MOTA, IDF1, IDSW & PDF/CSV reporting
              </div>
            </div>
          </div>
        </div>

        {/* Right login form */}
        <div className="lg:col-span-5 p-8 lg:p-10 flex flex-col justify-center">
          <h2 className="text-xl font-semibold text-white">Sign in to Console</h2>
          <p className="text-xs text-slate-400 mt-1 mb-6">
            Access live camera tracking, preprocessing lab & experiment reports.
          </p>

          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">Username</label>
              <div className="relative">
                <User className="w-4 h-4 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  className="w-full pl-9 pr-3 py-2.5 rounded-lg bg-slate-950 border border-slate-800 text-sm text-white focus:outline-none focus:border-cyan-500 transition"
                  placeholder="admin"
                  required
                />
              </div>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">Password</label>
              <div className="relative">
                <Lock className="w-4 h-4 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  className="w-full pl-9 pr-3 py-2.5 rounded-lg bg-slate-950 border border-slate-800 text-sm text-white focus:outline-none focus:border-cyan-500 transition"
                  placeholder="••••••••"
                  required
                />
              </div>
            </div>

            {error && (
              <div className="p-2.5 rounded-lg bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs">
                {error}
              </div>
            )}

            <button
              type="submit"
              disabled={loading}
              className="w-full py-2.5 px-4 rounded-lg bg-gradient-to-r from-cyan-500 to-teal-500 hover:from-cyan-400 hover:to-teal-400 text-slate-950 font-semibold text-sm flex items-center justify-center gap-2 transition shadow-lg shadow-cyan-500/20 disabled:opacity-60"
            >
              {loading ? 'Authenticating...' : 'Access TrackVision Console'}
              <ArrowRight className="w-4 h-4" />
            </button>
          </form>

          <div className="mt-6 pt-5 border-t border-slate-800">
            <div className="text-[11px] uppercase tracking-wider text-slate-500 font-semibold mb-2">
              Quick Demo Accounts
            </div>
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                onClick={() => fillDemo('admin', 'trackvision2026')}
                className="p-2 rounded-lg bg-slate-950 border border-slate-800 hover:border-cyan-500/50 text-left transition"
              >
                <div className="text-xs font-medium text-cyan-300">Admin Engineer</div>
                <div className="text-[10px] text-slate-400 font-mono">admin / trackvision2026</div>
              </button>
              <button
                type="button"
                onClick={() => fillDemo('researcher', 'research2026')}
                className="p-2 rounded-lg bg-slate-950 border border-slate-800 hover:border-emerald-500/50 text-left transition"
              >
                <div className="text-xs font-medium text-emerald-300">CV Researcher</div>
                <div className="text-[10px] text-slate-400 font-mono">researcher / research2026</div>
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
