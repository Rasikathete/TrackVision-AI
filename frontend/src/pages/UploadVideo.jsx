import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Database,
  FileVideo,
  Play,
  Sparkles,
  Upload,
} from 'lucide-react';
import { apiFetch } from '../api';

const LOCATIONS = ['Shopping Mall', 'Airport', 'University Campus', 'Manufacturing Facility'];

export default function UploadVideo({ onJobCompleted, preselectedConfig }) {
  const [videos, setVideos] = useState([]);
  const [profiles, setProfiles] = useState([]);
  const [mode, setMode] = useState('dataset'); // 'dataset' | 'upload'
  const [selectedVideoId, setSelectedVideoId] = useState('');
  const [videoName, setVideoName] = useState('');
  const [cameraLocation, setCameraLocation] = useState('Shopping Mall');
  const [profileCode, setProfileCode] = useState(preselectedConfig?.profileCode || 'E6');

  const [file, setFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [activeJob, setActiveJob] = useState(null);
  const [error, setError] = useState('');

  const loadInitial = async () => {
    try {
      const [vList, pData] = await Promise.all([apiFetch('/api/videos'), apiFetch('/api/profiles')]);
      setVideos(vList);
      setProfiles(pData.profiles || []);
      if (vList.length > 0 && !selectedVideoId) {
        setSelectedVideoId(String(vList[0].id));
        setVideoName(vList[0].name);
        setCameraLocation(vList[0].camera_location);
      }
    } catch (err) {
      setError(err.message);
    }
  };

  useEffect(() => {
    loadInitial();
  }, []);

  const selectedVideo = videos.find((v) => String(v.id) === String(selectedVideoId));

  // Poll running job status
  useEffect(() => {
    if (!activeJob || activeJob.status === 'completed' || activeJob.status === 'failed') return;
    const timer = setInterval(async () => {
      try {
        const updated = await apiFetch(`/api/jobs/${activeJob.id}`);
        setActiveJob(updated);
        if (updated.status === 'completed') {
          clearInterval(timer);
        }
      } catch (err) {
        console.error(err);
      }
    }, 900);
    return () => clearInterval(timer);
  }, [activeJob]);

  const handleSelectDataset = (id) => {
    setSelectedVideoId(id);
    const v = videos.find((item) => String(item.id) === String(id));
    if (v) {
      setVideoName(v.name);
      setCameraLocation(v.camera_location);
      if (v.environment_details?.recommended_profile) {
        setProfileCode(v.environment_details.recommended_profile);
      }
    }
  };

  const handleUploadFile = async (e) => {
    const picked = e.target.files?.[0];
    if (!picked) return;
    setFile(picked);
    setError('');
    setUploading(true);
    try {
      const form = new FormData();
      form.append('file', picked);
      form.append('name', videoName || picked.name.replace(/\.[^.]+$/, ''));
      form.append('camera_location', cameraLocation);
      const uploaded = await apiFetch('/api/videos/upload', {
        method: 'POST',
        body: form,
      });
      await loadInitial();
      setSelectedVideoId(String(uploaded.id));
      setVideoName(uploaded.name);
      setMode('dataset');
      if (uploaded.environment_details?.recommended_profile) {
        setProfileCode(uploaded.environment_details.recommended_profile);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  };

  const handleStartProcessing = async () => {
    if (!selectedVideoId) {
      setError('Please upload or select a video first.');
      return;
    }
    setError('');
    try {
      const body = {
        video_id: Number(selectedVideoId),
        video_name: videoName,
        camera_location: cameraLocation,
        profile_code: profileCode,
      };
      if (preselectedConfig?.preprocessing) {
        body.preprocessing = preselectedConfig.preprocessing;
      }
      if (preselectedConfig?.augmentation) {
        body.augmentation = preselectedConfig.augmentation;
      }
      const job = await apiFetch('/api/jobs/start', {
        method: 'POST',
        body: JSON.stringify(body),
      });
      setActiveJob(job);
    } catch (err) {
      setError(err.message);
    }
  };

  const env = selectedVideo?.environment_details;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-white tracking-tight">
          Video Ingestion & Tracking Job Setup
        </h1>
        <p className="text-sm text-slate-400">
          Upload MP4/AVI surveillance footage or select a benchmark MOT17 scene, inspect frame
          diagnostics, and launch adaptive tracking.
        </p>
      </div>

      {error && (
        <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left: Source Selection & Metadata */}
        <div className="lg:col-span-7 space-y-5">
          <div className="p-5 rounded-xl bg-slate-900/75 border border-slate-800 space-y-4">
            <div className="flex items-center gap-2 border-b border-slate-800 pb-3">
              <button
                onClick={() => setMode('dataset')}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 transition ${
                  mode === 'dataset'
                    ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                <Database className="w-3.5 h-3.5" />
                Sample Dataset (MOT17 Scenes)
              </button>
              <button
                onClick={() => setMode('upload')}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 transition ${
                  mode === 'upload'
                    ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                <Upload className="w-3.5 h-3.5" />
                Upload MP4 / AVI File
              </button>
            </div>

            {mode === 'upload' ? (
              <label className="block border-2 border-dashed border-slate-700 hover:border-cyan-500/60 rounded-xl p-8 text-center cursor-pointer bg-slate-950/50 transition">
                <Upload className="w-8 h-8 text-cyan-400 mx-auto mb-2" />
                <div className="text-sm font-medium text-white">
                  {uploading ? 'Probing video metadata & analyzing lighting...' : 'Click to choose MP4 or AVI video'}
                </div>
                <div className="text-xs text-slate-400 mt-1">
                  Supported formats: .mp4, .avi, .mov — automatic resolution, FPS & environment probe
                </div>
                {file && (
                  <div className="mt-3 text-xs text-emerald-400 font-mono">Selected: {file.name}</div>
                )}
                <input
                  type="file"
                  accept=".mp4,.avi,.mov,.mkv"
                  onChange={handleUploadFile}
                  className="hidden"
                />
              </label>
            ) : (
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-2">
                  Select Surveillance Footage
                </label>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                  {videos.map((v) => {
                    const active = String(v.id) === String(selectedVideoId);
                    return (
                      <button
                        key={v.id}
                        type="button"
                        onClick={() => handleSelectDataset(String(v.id))}
                        className={`p-3 rounded-xl border text-left transition ${
                          active
                            ? 'bg-cyan-500/10 border-cyan-500/60'
                            : 'bg-slate-950/60 border-slate-800 hover:border-slate-700'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-xs font-semibold text-white truncate">{v.name}</span>
                          <FileVideo className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
                        </div>
                        <div className="text-[11px] text-slate-400 mt-1">
                          {v.camera_location} • {v.resolution} @ {v.fps} FPS
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-2">
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1.5">
                  Video Name
                </label>
                <input
                  type="text"
                  value={videoName}
                  onChange={(e) => setVideoName(e.target.value)}
                  className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-800 text-xs text-white focus:outline-none focus:border-cyan-500"
                  placeholder="e.g. Atrium Entrance Cam 01"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-300 mb-1.5">
                  Camera Location
                </label>
                <select
                  value={cameraLocation}
                  onChange={(e) => setCameraLocation(e.target.value)}
                  className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-800 text-xs text-white focus:outline-none focus:border-cyan-500"
                >
                  {LOCATIONS.map((loc) => (
                    <option key={loc} value={loc}>
                      {loc}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          </div>

          {/* Metadata & Intelligent Environment Detection */}
          {selectedVideo && (
            <div className="p-5 rounded-xl bg-slate-900/75 border border-slate-800 space-y-4">
              <h2 className="text-sm font-semibold text-white">
                Video Properties & Intelligent Environment Detection
              </h2>
              <div className="grid grid-cols-3 gap-3">
                <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                  <div className="text-[11px] text-slate-400">Duration</div>
                  <div className="text-base font-bold font-mono text-white">
                    {selectedVideo.duration_sec}s
                  </div>
                </div>
                <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                  <div className="text-[11px] text-slate-400">Resolution</div>
                  <div className="text-base font-bold font-mono text-white">
                    {selectedVideo.resolution}
                  </div>
                </div>
                <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                  <div className="text-[11px] text-slate-400">Frame Rate</div>
                  <div className="text-base font-bold font-mono text-white">
                    {selectedVideo.fps} FPS
                  </div>
                </div>
              </div>

              {env && (
                <div className="p-4 rounded-xl bg-gradient-to-r from-cyan-950/40 to-slate-950 border border-cyan-500/30">
                  <div className="flex items-center justify-between gap-2 mb-1.5">
                    <div className="flex items-center gap-2 text-xs font-semibold text-cyan-300">
                      <Sparkles className="w-4 h-4" />
                      Detected Environment: <span className="uppercase">{env.condition?.replace('_', ' ')}</span>
                    </div>
                    <span className="px-2 py-0.5 rounded-full bg-cyan-500/20 text-cyan-200 text-[11px] font-mono">
                      Recommended: {env.recommended_profile}
                    </span>
                  </div>
                  <p className="text-xs text-slate-300 leading-relaxed">{env.reasoning}</p>
                  <div className="flex flex-wrap gap-4 mt-2.5 text-[11px] text-slate-400 font-mono">
                    <span>Luminance: {env.mean_brightness}/255</span>
                    <span>Noise σ: {env.noise_score}</span>
                    <span>Crowd Density: {env.estimated_crowd_density}</span>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Right: Tracking Configuration & Execution */}
        <div className="lg:col-span-5 space-y-5">
          <div className="p-5 rounded-xl bg-slate-900/75 border border-slate-800 space-y-4">
            <div className="flex items-center gap-2">
              <Cpu className="w-4 h-4 text-cyan-400" />
              <h2 className="text-sm font-semibold text-white">Select Tracking Configuration</h2>
            </div>

            <div className="space-y-2 max-h-80 overflow-y-auto pr-1">
              {profiles.map((p) => {
                const active = profileCode === p.code;
                return (
                  <button
                    key={p.code}
                    type="button"
                    onClick={() => setProfileCode(p.code)}
                    className={`w-full p-3 rounded-xl border text-left transition ${
                      active
                        ? 'bg-cyan-500/15 border-cyan-500/60'
                        : 'bg-slate-950/60 border-slate-800 hover:border-slate-700'
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-semibold text-white">
                        <span className="font-mono text-cyan-400 mr-1.5">{p.code}</span>
                        {p.name}
                      </span>
                      {env?.recommended_profile === p.code && (
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300">
                          Recommended
                        </span>
                      )}
                    </div>
                    <div className="text-[11px] text-slate-400 mt-1">{p.description}</div>
                  </button>
                );
              })}
            </div>

            <button
              type="button"
              onClick={handleStartProcessing}
              disabled={activeJob && activeJob.status === 'processing'}
              className="w-full py-3 px-4 rounded-xl bg-gradient-to-r from-cyan-500 to-emerald-500 hover:from-cyan-400 hover:to-emerald-400 text-slate-950 font-bold text-sm flex items-center justify-center gap-2 transition shadow-lg shadow-cyan-500/20 disabled:opacity-60"
            >
              <Play className="w-4 h-4 fill-current" />
              {activeJob?.status === 'processing' ? 'Processing Video...' : 'Start Tracking Analysis'}
            </button>

            {activeJob && (
              <div className="p-4 rounded-xl bg-slate-950 border border-slate-800 space-y-2.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-slate-300 font-medium">
                    Job #{activeJob.id} ({activeJob.profile_code})
                  </span>
                  <span className="font-mono text-cyan-300">{activeJob.progress_pct}%</span>
                </div>
                <div className="w-full h-2 rounded-full bg-slate-800 overflow-hidden">
                  <div
                    className="h-full bg-gradient-to-r from-cyan-500 to-emerald-400 transition-all duration-300"
                    style={{ width: `${activeJob.progress_pct}%` }}
                  />
                </div>

                {activeJob.status === 'completed' && (
                  <div className="pt-2 flex items-center justify-between">
                    <span className="text-xs text-emerald-400 flex items-center gap-1.5 font-medium">
                      <CheckCircle2 className="w-4 h-4" />
                      Tracked {activeJob.unique_people_tracked} people @ {activeJob.processing_fps} FPS
                    </span>
                    <button
                      onClick={() => onJobCompleted(activeJob.id)}
                      className="px-3 py-1.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 text-xs font-bold transition"
                    >
                      Open Live Tracking →
                    </button>
                  </div>
                )}

                {activeJob.status === 'failed' && (
                  <div className="text-xs text-rose-400">{activeJob.error_message}</div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
