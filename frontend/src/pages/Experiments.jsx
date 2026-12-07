import React, { useEffect, useState } from 'react';
import {
  Award,
  FlaskConical,
  GitCompareArrows,
  Play,
  Sparkles,
  TrendingUp,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { apiFetch } from '../api';

export default function Experiments() {
  const [data, setData] = useState(null);
  const [viewMode, setViewMode] = useState('E1-E7'); // 'E1-E7' | 'A-D'
  const [running, setRunning] = useState(false);

  const loadExperiments = async () => {
    const res = await apiFetch('/api/experiments/latest');
    setData(res);
  };

  useEffect(() => {
    loadExperiments();
  }, []);

  const handleRerunSuite = async () => {
    setRunning(true);
    try {
      const res = await apiFetch('/api/experiments/run', {
        method: 'POST',
        body: JSON.stringify({ seeds: [42, 108], max_frames: 50 }),
      });
      setData(res);
    } catch (err) {
      console.error(err);
    } finally {
      setRunning(false);
    }
  };

  const allExps = data?.experiments || [];
  const abcdMap = data?.abcd_mapping || { A: 'E1', B: 'E2', C: 'E5', D: 'E7' };
  const abcdLabels = {
    A: 'Original Images',
    B: 'Preprocessing Only',
    C: 'Augmentation Only',
    D: 'Preprocessing + Augmentation',
  };

  const displayedExps =
    viewMode === 'E1-E7'
      ? allExps
      : Object.entries(abcdMap)
          .map(([letter, code]) => {
            const match = allExps.find((e) => e.code === code);
            if (!match) return null;
            return {
              ...match,
              code: `${letter} (${code})`,
              name: abcdLabels[letter],
            };
          })
          .filter(Boolean);

  const rec = data?.recommendation || {};

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">
            Performance Comparison & Research Ablation
          </h1>
          <p className="text-sm text-slate-400">
            Multi-seed MOT17 evaluation comparing MOTA, IDF1, Identity Switches, and FPS across
            preprocessing and augmentation strategies.
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <div className="p-1 rounded-lg bg-slate-900 border border-slate-800 flex text-xs">
            <button
              onClick={() => setViewMode('E1-E7')}
              className={`px-3 py-1.5 rounded-md font-medium transition ${
                viewMode === 'E1-E7' ? 'bg-cyan-500 text-slate-950 font-semibold' : 'text-slate-400'
              }`}
            >
              7-Stage Suite (E1–E7)
            </button>
            <button
              onClick={() => setViewMode('A-D')}
              className={`px-3 py-1.5 rounded-md font-medium transition ${
                viewMode === 'A-D' ? 'bg-cyan-500 text-slate-950 font-semibold' : 'text-slate-400'
              }`}
            >
              4-Way Matrix (A–D)
            </button>
          </div>

          <button
            onClick={handleRerunSuite}
            disabled={running}
            className="px-4 py-2 rounded-lg bg-gradient-to-r from-cyan-500 to-emerald-500 hover:from-cyan-400 hover:to-emerald-400 text-slate-950 text-xs font-bold flex items-center gap-1.5 transition disabled:opacity-60"
          >
            <Play className="w-3.5 h-3.5 fill-current" />
            {running ? 'Running Multi-Seed Eval...' : 'Re-Run Experiment Suite'}
          </button>
        </div>
      </div>

      {/* Experiment Recommendation Engine Card */}
      {rec.recommended_code && (
        <div className="p-5 rounded-xl bg-gradient-to-r from-cyan-950/50 via-slate-900 to-emerald-950/40 border border-cyan-500/35 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div className="space-y-1.5">
            <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-cyan-300 uppercase tracking-wider">
              <Sparkles className="w-4 h-4" />
              Experiment Recommendation Engine
            </div>
            <p className="text-sm text-slate-200 leading-relaxed max-w-4xl">{rec.summary}</p>
          </div>
          <div className="flex flex-wrap gap-2 shrink-0">
            <div className="px-3 py-2 rounded-lg bg-slate-950/80 border border-cyan-500/30 text-center">
              <div className="text-[10px] text-slate-400 uppercase">Best Balance</div>
              <div className="text-sm font-bold font-mono text-cyan-300">{rec.recommended_code}</div>
            </div>
            <div className="px-3 py-2 rounded-lg bg-slate-950/80 border border-emerald-500/30 text-center">
              <div className="text-[10px] text-slate-400 uppercase">Peak MOTA</div>
              <div className="text-sm font-bold font-mono text-emerald-300">{rec.best_mota_code}</div>
            </div>
            <div className="px-3 py-2 rounded-lg bg-slate-950/80 border border-amber-500/30 text-center">
              <div className="text-[10px] text-slate-400 uppercase">Fastest FPS</div>
              <div className="text-sm font-bold font-mono text-amber-300">{rec.fastest_code}</div>
            </div>
          </div>
        </div>
      )}

      {/* Charts Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {/* MOTA & IDF1 Bar Chart */}
        <div className="p-5 rounded-xl bg-slate-900/75 border border-slate-800">
          <div className="flex items-center gap-2 mb-4">
            <TrendingUp className="w-4 h-4 text-cyan-400" />
            <h2 className="text-sm font-semibold text-white">MOTA & IDF1 Accuracy Comparison (%)</h2>
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={displayedExps}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="code" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} domain={[0, 100]} />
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

        {/* Identity Consistency & FPS Line Chart */}
        <div className="p-5 rounded-xl bg-slate-900/75 border border-slate-800">
          <div className="flex items-center gap-2 mb-4">
            <GitCompareArrows className="w-4 h-4 text-amber-400" />
            <h2 className="text-sm font-semibold text-white">
              Identity Consistency (Switches) & Processing FPS
            </h2>
          </div>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={displayedExps}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="code" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0f172a',
                    borderColor: '#334155',
                    borderRadius: '8px',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Line
                  type="monotone"
                  dataKey="id_switches_mean"
                  name="Identity Switches (Lower Better)"
                  stroke="#fb7185"
                  strokeWidth={2.5}
                  dot={{ r: 4 }}
                />
                <Line
                  type="monotone"
                  dataKey="fps_mean"
                  name="Throughput (FPS)"
                  stroke="#f59e0b"
                  strokeWidth={2.5}
                  dot={{ r: 4 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Detailed Comparison Table */}
      <div className="rounded-xl bg-slate-900/75 border border-slate-800 overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-800 flex items-center gap-2">
          <FlaskConical className="w-4 h-4 text-cyan-400" />
          <h2 className="text-sm font-semibold text-white">Measured Experiment Matrix</h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-950/70 text-slate-400 uppercase tracking-wider text-[11px]">
              <tr>
                <th className="px-5 py-3">Exp</th>
                <th className="px-4 py-3">Configuration</th>
                <th className="px-4 py-3">Preprocessing</th>
                <th className="px-4 py-3">Augmentation</th>
                <th className="px-4 py-3">MOTA</th>
                <th className="px-4 py-3">IDF1</th>
                <th className="px-4 py-3">Identity Switches</th>
                <th className="px-4 py-3">Precision / Recall</th>
                <th className="px-5 py-3">FPS</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {displayedExps.map((row) => {
                const isRec = row.code.startsWith(rec.recommended_code);
                return (
                  <tr
                    key={row.code}
                    className={isRec ? 'bg-cyan-500/5 hover:bg-cyan-500/10' : 'hover:bg-slate-800/30'}
                  >
                    <td className="px-5 py-3.5 font-mono font-bold text-cyan-300 flex items-center gap-1.5">
                      {row.code}
                      {isRec && <Award className="w-3.5 h-3.5 text-amber-400" />}
                    </td>
                    <td className="px-4 py-3.5 font-medium text-white">{row.name}</td>
                    <td className="px-4 py-3.5 text-slate-300">{row.preprocessing_label}</td>
                    <td className="px-4 py-3.5 text-slate-300">{row.augmentation_label}</td>
                    <td className="px-4 py-3.5 font-mono text-cyan-300">
                      {row.mota_mean}%{' '}
                      <span className="text-slate-500 text-[10px]">±{row.mota_std}</span>
                    </td>
                    <td className="px-4 py-3.5 font-mono text-emerald-300">
                      {row.idf1_mean}%{' '}
                      <span className="text-slate-500 text-[10px]">±{row.idf1_std}</span>
                    </td>
                    <td className="px-4 py-3.5 font-mono text-rose-300">{row.id_switches_mean}</td>
                    <td className="px-4 py-3.5 font-mono text-slate-300">
                      {row.precision_mean}% / {row.recall_mean}%
                    </td>
                    <td className="px-5 py-3.5 font-mono text-amber-300">{row.fps_mean}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
