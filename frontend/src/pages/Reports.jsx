import React, { useEffect, useState } from 'react';
import { Award, Download, FileSpreadsheet, FileText } from 'lucide-react';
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
import { apiFetch, downloadProtectedFile } from '../api';

export default function Reports() {
  const [jobs, setJobs] = useState([]);
  const [selectedJobId, setSelectedJobId] = useState('');
  const [report, setReport] = useState(null);
  const [downloading, setDownloading] = useState('');

  useEffect(() => {
    apiFetch('/api/jobs').then((list) => {
      const done = list.filter((j) => j.status === 'completed');
      setJobs(done);
      if (done.length > 0) setSelectedJobId(String(done[0].id));
    });
  }, []);

  useEffect(() => {
    const q = selectedJobId ? `?job_id=${selectedJobId}` : '';
    apiFetch(`/api/reports/summary${q}`).then(setReport).catch(console.error);
  }, [selectedJobId]);

  const handleExport = async (type) => {
    setDownloading(type);
    try {
      const q = selectedJobId ? `?job_id=${selectedJobId}` : '';
      if (type === 'pdf') {
        await downloadProtectedFile(`/api/reports/export/pdf${q}`, 'TrackVision_AI_Report.pdf');
      } else {
        await downloadProtectedFile(`/api/reports/export/csv${q}`, 'TrackVision_AI_Report.csv');
      }
    } finally {
      setDownloading('');
    }
  };

  const job = report?.job;
  const experiments = report?.experiments || [];
  const rec = report?.recommendation || {};

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">
            Analytics Reports & Export Center
          </h1>
          <p className="text-sm text-slate-400">
            Comprehensive evaluation report combining video telemetry, configurations, and MOT17
            research findings.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <select
            value={selectedJobId}
            onChange={(e) => setSelectedJobId(e.target.value)}
            className="px-3 py-2 rounded-lg bg-slate-900 border border-slate-800 text-xs text-white"
          >
            {jobs.map((j) => (
              <option key={j.id} value={j.id}>
                Job #{j.id} — {j.video_name} ({j.profile_code})
              </option>
            ))}
          </select>

          <button
            onClick={() => handleExport('csv')}
            disabled={downloading === 'csv'}
            className="px-3.5 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-white flex items-center gap-1.5 transition"
          >
            <FileSpreadsheet className="w-3.5 h-3.5 text-emerald-400" />
            {downloading === 'csv' ? 'Exporting...' : 'Export CSV'}
          </button>

          <button
            onClick={() => handleExport('pdf')}
            disabled={downloading === 'pdf'}
            className="px-4 py-2 rounded-lg bg-gradient-to-r from-cyan-500 to-emerald-500 hover:from-cyan-400 hover:to-emerald-400 text-slate-950 text-xs font-bold flex items-center gap-1.5 transition"
          >
            <Download className="w-3.5 h-3.5" />
            {downloading === 'pdf' ? 'Building PDF...' : 'Download PDF Report'}
          </button>
        </div>
      </div>

      {/* Report Document Preview */}
      <div className="p-6 rounded-2xl bg-slate-900/80 border border-slate-800 space-y-6">
        <div className="flex items-center justify-between border-b border-slate-800 pb-4">
          <div className="flex items-center gap-2.5">
            <FileText className="w-5 h-5 text-cyan-400" />
            <div>
              <h2 className="text-base font-bold text-white">
                TrackVision AI Evaluation Summary Report
              </h2>
              <p className="text-xs text-slate-400">
                Ready for client demonstration & academic evaluation
              </p>
            </div>
          </div>
          {rec.recommended_code && (
            <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-emerald-500/15 border border-emerald-500/30 text-xs font-semibold text-emerald-300">
              <Award className="w-3.5 h-3.5" />
              Best Config: {rec.recommended_code}
            </span>
          )}
        </div>

        {job && (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            <div className="p-4 rounded-xl bg-slate-950 border border-slate-800 space-y-2 text-xs">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-cyan-400">
                Video Information
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Video Name</span>
                <span className="text-white font-medium">{job.video_name}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Location</span>
                <span className="text-white">{job.camera_location}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Resolution / FPS</span>
                <span className="font-mono text-white">
                  {job.resolution} @ {job.source_fps} FPS
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Environment</span>
                <span className="uppercase text-amber-300 font-semibold">
                  {job.environment_condition}
                </span>
              </div>
            </div>

            <div className="p-4 rounded-xl bg-slate-950 border border-slate-800 space-y-2 text-xs">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-emerald-400">
                Tracking Metrics
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Objects Tracked</span>
                <span className="font-mono text-white font-bold">{job.unique_people_tracked}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Identity Switches</span>
                <span className="font-mono text-rose-300 font-bold">{job.identity_switches}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">MOTA / IDF1</span>
                <span className="font-mono text-emerald-300 font-bold">
                  {job.mota}% / {job.idf1}%
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Processing Speed</span>
                <span className="font-mono text-cyan-300 font-bold">{job.processing_fps} FPS</span>
              </div>
            </div>

            <div className="p-4 rounded-xl bg-slate-950 border border-slate-800 space-y-2 text-xs">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-amber-400">
                Pipeline Configuration ({job.profile_code})
              </div>
              <div className="text-slate-300">
                <span className="text-slate-400">Resize:</span>{' '}
                {job.preprocessing_config?.resize_preset || 'native'} |{' '}
                <span className="text-slate-400">Norm:</span>{' '}
                {String(job.preprocessing_config?.normalization ?? false)}
              </div>
              <div className="text-slate-300">
                <span className="text-slate-400">Denoise:</span>{' '}
                {String(job.preprocessing_config?.noise_reduction ?? false)} |{' '}
                <span className="text-slate-400">CLAHE:</span>{' '}
                {String(job.preprocessing_config?.clahe_contrast ?? false)}
              </div>
              <div className="text-slate-300">
                <span className="text-slate-400">Train Flip/Scale:</span>{' '}
                {String(job.augmentation_config?.horizontal_flip ?? false)} /{' '}
                {String(job.augmentation_config?.scaling ?? false)}
              </div>
              <div className="text-slate-300">
                <span className="text-slate-400">Occlusion Sim:</span>{' '}
                {String(job.augmentation_config?.occlusion_simulation ?? false)}
              </div>
            </div>
          </div>
        )}

        {/* Comparison Graph */}
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">
            Experiment Comparison Graph (MOTA vs IDF1)
          </h3>
          <div className="h-64 bg-slate-950/60 p-3 rounded-xl border border-slate-800">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={experiments}>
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

        {/* Best Performing Conclusion */}
        <div className="p-4 rounded-xl bg-emerald-950/25 border border-emerald-500/30">
          <div className="text-xs font-semibold text-emerald-300 uppercase mb-1">
            Best-Performing Configuration Conclusion
          </div>
          <p className="text-sm text-slate-200">{rec.summary}</p>
        </div>
      </div>
    </div>
  );
}
