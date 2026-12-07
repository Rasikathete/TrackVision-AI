import React, { useEffect, useState } from 'react';
import {
  Activity,
  Camera,
  CheckCircle2,
  Clock,
  Eye,
  Film,
  Gauge,
  GitCompareArrows,
  Play,
  RefreshCw,
  ShieldAlert,
  Users,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { apiFetch } from '../api';

const ENV_BADGE = {
  low_light: 'bg-indigo-500/15 text-indigo-300 border-indigo-500/30',
  crowded: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  noisy: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
  normal: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
};

export default function Dashboard({ onNavigate, onOpenJob }) {
  const [summary, setSummary] = useState(null);
  const [experiments, setExperiments] = useState([]);
  const [loading, setLoading] = useState(true);

  const loadData = async () => {
    setLoading(true);
    try {
      const [dash, exp] = await Promise.all([
        apiFetch('/api/dashboard/summary'),
        apiFetch('/api/experiments/latest'),
      ]);
      setSummary(dash);
      setExperiments(exp.experiments || []);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  const kpis = summary?.kpis || {};
  const activity = summary?.recent_activity || [];

  const cards = [
    {
      label: 'Total Videos Processed',
      value: kpis.total_videos_processed ?? 0,
      sub: 'Completed CCTV jobs',
      icon: Film,
      accent: 'text-cyan-400 bg-cyan-500/10 border-cyan-500/20',
    },
    {
      label: 'Unique People Tracked',
      value: kpis.total_unique_people_tracked ?? 0,
      sub: 'Cumulative DeepSORT IDs',
      icon: Users,
      accent: 'text-emerald-400 bg-emerald-500/10 border-emerald-500/20',
    },
    {
      label: 'Avg Tracking Accuracy',
      value: `${kpis.average_tracking_accuracy ?? 0}%`,
      sub: `Avg IDF1: ${kpis.average_idf1 ?? 0}%`,
      icon: Activity,
      accent: 'text-sky-400 bg-sky-500/10 border-sky-500/20',
    },
    {
      label: 'Current Processing FPS',
      value: `${kpis.current_fps ?? 0}`,
      sub: 'Latest pipeline throughput',
      icon: Gauge,
      accent: 'text-amber-400 bg-amber-500/10 border-amber-500/20',
    },
    {
      label: 'Identity Switches',
      value: kpis.number_of_identity_switches ?? 0,
      sub: 'Total IDSW across feeds',
      icon: GitCompareArrows,
      accent: 'text-rose-400 bg-rose-500/10 border-rose-500/20',
    },
    {
      label: 'Detected People (Peak)',
      value: kpis.number_of_detected_people ?? 0,
      sub: 'Concurrent pedestrians',
      icon: Eye,
      accent: 'text-violet-400 bg-violet-500/10 border-violet-500/20',
    },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">
            Surveillance Command Dashboard
          </h1>
          <p className="text-sm text-slate-400">
            Real-time multi-object tracking telemetry, identity consistency, and research metrics.
          </p>
        </div>
        <div className="flex items-center gap-2.5">
          <button
            onClick={loadData}
            className="px-3 py-2 rounded-lg bg-slate-900 border border-slate-800 hover:border-slate-700 text-xs font-medium text-slate-300 flex items-center gap-1.5 transition"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
          <button
            onClick={() => onNavigate('upload')}
            className="px-4 py-2 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 text-xs font-semibold flex items-center gap-1.5 transition shadow-lg shadow-cyan-500/20"
          >
            <Camera className="w-3.5 h-3.5" />
            Analyze New Footage
          </button>
        </div>
      </div>

      {/* 6 KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6 gap-4">
        {cards.map((c) => {
          const Icon = c.icon;
          return (
            <div
              key={c.label}
              className="p-4 rounded-xl bg-slate-900/75 border border-slate-800/90 hover:border-slate-700 transition"
            >
              <div className="flex items-center justify-between mb-3">
                <span className="text-[11px] font-medium text-slate-400 uppercase tracking-wider">
                  {c.label}
                </span>
                <div className={`p-1.5 rounded-lg border ${c.accent}`}>
                  <Icon className="w-4 h-4" />
                </div>
              </div>
              <div className="text-2xl font-bold text-white font-mono">{c.value}</div>
              <div className="text-[11px] text-slate-400 mt-1">{c.sub}</div>
            </div>
          );
        })}
      </div>

      {/* Chart + Active Environments */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <div className="xl:col-span-7 p-5 rounded-xl bg-slate-900/75 border border-slate-800">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h2 className="text-sm font-semibold text-white">
                Research Benchmark Overview (E1–E7)
              </h2>
              <p className="text-xs text-slate-400">
                Measured MOTA & IDF1 across preprocessing and augmentation configurations
              </p>
            </div>
            <button
              onClick={() => onNavigate('experiments')}
              className="text-xs text-cyan-400 hover:text-cyan-300 font-medium"
            >
              Full Comparison →
            </button>
          </div>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={experiments}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="code" stroke="#94a3b8" fontSize={12} />
                <YAxis stroke="#94a3b8" fontSize={12} domain={[0, 100]} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    borderColor: '#334155',
                    borderRadius: '8px',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Bar dataKey="mota_mean" name="MOTA (%)" fill="#06b6d4" radius={[4, 4, 0, 0]} />
                <Bar dataKey="idf1_mean" name="IDF1 (%)" fill="#34d399" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="xl:col-span-5 p-5 rounded-xl bg-slate-900/75 border border-slate-800 flex flex-col justify-between">
          <div>
            <h2 className="text-sm font-semibold text-white mb-1">
              Multi-Site Surveillance Coverage
            </h2>
            <p className="text-xs text-slate-400 mb-4">
              Monitored CCTV deployments and adaptive scene diagnostics
            </p>
            <div className="space-y-2.5">
              {[
                { site: 'Shopping Mall Atrium', cond: 'crowded', desc: 'High density & pillar occlusion' },
                { site: 'Airport Terminal Concourse', cond: 'crowded', desc: 'Multi-lane crossing trajectories' },
                { site: 'University Campus Walkway', cond: 'normal', desc: 'Balanced illumination, scale variance' },
                { site: 'Manufacturing Bay Cam 04', cond: 'low_light', desc: 'Low-light & high sensor noise' },
              ].map((s) => (
                <div
                  key={s.site}
                  className="p-3 rounded-lg bg-slate-950/70 border border-slate-800/80 flex items-center justify-between"
                >
                  <div>
                    <div className="text-xs font-semibold text-white">{s.site}</div>
                    <div className="text-[11px] text-slate-400">{s.desc}</div>
                  </div>
                  <span
                    className={`px-2 py-0.5 rounded-full text-[10px] font-medium border uppercase ${
                      ENV_BADGE[s.cond]
                    }`}
                  >
                    {s.cond.replace('_', ' ')}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Recent Video Processing Activity */}
      <div className="rounded-xl bg-slate-900/75 border border-slate-800 overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-800 flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold text-white">Recent Video Processing Activity</h2>
            <p className="text-xs text-slate-400">
              Click any completed job to launch the Live Tracking Interface
            </p>
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-950/60 text-slate-400 uppercase tracking-wider text-[11px]">
              <tr>
                <th className="px-5 py-3">Video Feed</th>
                <th className="px-4 py-3">Location</th>
                <th className="px-4 py-3">Environment</th>
                <th className="px-4 py-3">Profile</th>
                <th className="px-4 py-3">People</th>
                <th className="px-4 py-3">IDSW</th>
                <th className="px-4 py-3">MOTA / IDF1</th>
                <th className="px-4 py-3">FPS</th>
                <th className="px-4 py-3">Status</th>
                <th className="px-5 py-3 text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {activity.length === 0 ? (
                <tr>
                  <td colSpan={10} className="px-5 py-8 text-center text-slate-400">
                    No processing jobs recorded yet. Upload or select a dataset video to begin.
                  </td>
                </tr>
              ) : (
                activity.map((row) => (
                  <tr key={row.job_id} className="hover:bg-slate-800/30 transition">
                    <td className="px-5 py-3.5 font-medium text-white">{row.video_name}</td>
                    <td className="px-4 py-3.5 text-slate-300">{row.camera_location}</td>
                    <td className="px-4 py-3.5">
                      <span
                        className={`px-2 py-0.5 rounded-full text-[10px] border uppercase ${
                          ENV_BADGE[row.environment_condition] || ENV_BADGE.normal
                        }`}
                      >
                        {(row.environment_condition || 'normal').replace('_', ' ')}
                      </span>
                    </td>
                    <td className="px-4 py-3.5 font-mono text-cyan-300">{row.profile_code}</td>
                    <td className="px-4 py-3.5 font-mono text-white">{row.unique_people_tracked}</td>
                    <td className="px-4 py-3.5 font-mono text-amber-300">{row.identity_switches}</td>
                    <td className="px-4 py-3.5 font-mono text-emerald-300">
                      {row.mota}% / {row.idf1}%
                    </td>
                    <td className="px-4 py-3.5 font-mono text-slate-200">{row.processing_fps}</td>
                    <td className="px-4 py-3.5">
                      {row.status === 'completed' ? (
                        <span className="inline-flex items-center gap-1 text-emerald-400 font-medium">
                          <CheckCircle2 className="w-3.5 h-3.5" /> Done
                        </span>
                      ) : row.status === 'failed' ? (
                        <span className="inline-flex items-center gap-1 text-rose-400 font-medium">
                          <ShieldAlert className="w-3.5 h-3.5" /> Failed
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 text-cyan-400 font-medium">
                          <Clock className="w-3.5 h-3.5 animate-pulse" /> {row.progress_pct}%
                        </span>
                      )}
                    </td>
                    <td className="px-5 py-3.5 text-right">
                      {row.status === 'completed' && (
                        <button
                          onClick={() => onOpenJob(row.job_id)}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-300 border border-cyan-500/30 font-medium transition"
                        >
                          <Play className="w-3 h-3" /> Track View
                        </button>
                      )}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
