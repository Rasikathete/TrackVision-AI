import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  Download,
  Eye,
  EyeOff,
  GitCompareArrows,
  Pause,
  Play,
  Square,
  Users,
} from 'lucide-react';
import { apiFetch } from '../api';

export default function LiveTracking({ selectedJobId }) {
  const [jobs, setJobs] = useState([]);
  const [currentJobId, setCurrentJobId] = useState(selectedJobId || null);
  const [telemetry, setTelemetry] = useState(null);
  const [frameIdx, setFrameIdx] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [showBoxes, setShowBoxes] = useState(true);
  const [showTrails, setShowTrails] = useState(true);
  const [speed, setSpeed] = useState(1);

  const canvasRef = useRef(null);
  const imgCacheRef = useRef({});

  useEffect(() => {
    const loadJobs = async () => {
      const list = await apiFetch('/api/jobs');
      const done = list.filter((j) => j.status === 'completed');
      setJobs(done);
      if (selectedJobId) {
        setCurrentJobId(selectedJobId);
      } else if (done.length > 0 && !currentJobId) {
        setCurrentJobId(done[0].id);
      }
    };
    loadJobs();
  }, [selectedJobId]);

  useEffect(() => {
    if (!currentJobId) return;
    imgCacheRef.current = {};
    setFrameIdx(0);
    setPlaying(true);
    apiFetch(`/api/jobs/${currentJobId}/telemetry`)
      .then((data) => {
        setTelemetry(data);
      })
      .catch((err) => console.error(err));
  }, [currentJobId]);

  const frames = telemetry?.frames || [];
  const totalFrames = frames.length;
  const currentFrame = frames[frameIdx] || null;
  const summary = telemetry?.summary || {};
  const jobInfo = telemetry?.job || {};

  // Playback loop
  useEffect(() => {
    if (!playing || totalFrames === 0) return;
    const baseFps = Math.max(8, Math.min(30, jobInfo.source_fps || 20));
    const intervalMs = Math.round(1000 / (baseFps * speed));
    const timer = setInterval(() => {
      setFrameIdx((prev) => (prev + 1) % totalFrames);
    }, intervalMs);
    return () => clearInterval(timer);
  }, [playing, totalFrames, speed, jobInfo.source_fps]);

  // Draw current frame + colored bounding boxes + trails on canvas
  useEffect(() => {
    if (!currentJobId || !currentFrame || !canvasRef.current) return;
    const fNum = currentFrame.frame;
    const url = `/api/jobs/${currentJobId}/frame/${fNum}`;

    const drawOverlay = (img) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);
      ctx.drawImage(img, 0, 0, w, h);

      if (!showBoxes && !showTrails) return;

      for (const trk of currentFrame.tracks || []) {
        const col = trk.color || '#22d3ee';

        if (showTrails && trk.trajectory_norm?.length >= 2) {
          ctx.save();
          ctx.strokeStyle = col;
          ctx.lineWidth = 2;
          ctx.beginPath();
          trk.trajectory_norm.forEach(([nx, ny], idx) => {
            const px = nx * w;
            const py = ny * h;
            if (idx === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.stroke();
          ctx.restore();
        }

        if (showBoxes && trk.bbox_norm) {
          const [nx1, ny1, nx2, ny2] = trk.bbox_norm;
          const x1 = nx1 * w;
          const y1 = ny1 * h;
          const bw = (nx2 - nx1) * w;
          const bh = (ny2 - ny1) * h;

          ctx.save();
          ctx.strokeStyle = col;
          ctx.lineWidth = 2.2;
          if (trk.status === 'Occluded') {
            ctx.setLineDash([6, 4]);
          }
          ctx.strokeRect(x1, y1, bw, bh);

          // Label badge
          const label = `Person ID ${String(trk.id).padStart(2, '0')} • ${trk.status}`;
          ctx.font = '600 11px Inter, sans-serif';
          const tw = ctx.measureText(label).width;
          const ly = Math.max(18, y1);
          ctx.fillStyle = col;
          ctx.fillRect(x1, ly - 18, tw + 10, 18);
          ctx.fillStyle = '#060a13';
          ctx.fillText(label, x1 + 5, ly - 5);
          ctx.restore();
        }
      }
    };

    if (imgCacheRef.current[fNum]) {
      drawOverlay(imgCacheRef.current[fNum]);
    } else {
      const img = new Image();
      img.onload = () => {
        imgCacheRef.current[fNum] = img;
        drawOverlay(img);
      };
      img.src = url;
    }

    // Prefetch next 2 frames for silky playback
    for (let offset = 1; offset <= 2; offset++) {
      const nextF = frames[(frameIdx + offset) % totalFrames]?.frame;
      if (nextF && !imgCacheRef.current[nextF]) {
        const pre = new Image();
        pre.onload = () => {
          imgCacheRef.current[nextF] = pre;
        };
        pre.src = `/api/jobs/${currentJobId}/frame/${nextF}`;
      }
    }
  }, [currentJobId, currentFrame, showBoxes, showTrails, frameIdx, frames, totalFrames]);

  const handleStop = () => {
    setPlaying(false);
    setFrameIdx(0);
  };

  const activeTracks = currentFrame?.tracks || [];

  return (
    <div className="space-y-5">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">
            Live Multi-Object Tracking Interface
          </h1>
          <p className="text-sm text-slate-400">
            Real-time DeepSORT bounding boxes, trajectory trails, and Kalman occlusion recovery.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <select
            value={currentJobId || ''}
            onChange={(e) => setCurrentJobId(Number(e.target.value))}
            className="px-3 py-2 rounded-lg bg-slate-900 border border-slate-800 text-xs text-white focus:outline-none focus:border-cyan-500"
          >
            {jobs.map((j) => (
              <option key={j.id} value={j.id}>
                #{j.id} — {j.video_name} ({j.profile_code})
              </option>
            ))}
          </select>

          {jobInfo.processed_video_url && (
            <a
              href={jobInfo.processed_video_url}
              download
              className="px-3 py-2 rounded-lg bg-slate-900 border border-slate-700 hover:border-cyan-500/60 text-xs font-medium text-cyan-300 flex items-center gap-1.5 transition"
            >
              <Download className="w-3.5 h-3.5" />
              Export MP4
            </a>
          )}
        </div>
      </div>

      {/* Live Telemetry Counter Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
        <div className="p-3.5 rounded-xl bg-slate-900/80 border border-slate-800">
          <div className="text-[11px] text-slate-400 uppercase">Objects Detected</div>
          <div className="text-2xl font-bold font-mono text-cyan-400 mt-0.5">
            {currentFrame?.detected_count ?? 0}
          </div>
        </div>
        <div className="p-3.5 rounded-xl bg-slate-900/80 border border-slate-800">
          <div className="text-[11px] text-slate-400 uppercase">Processing FPS</div>
          <div className="text-2xl font-bold font-mono text-emerald-400 mt-0.5">
            {summary.processing_fps ?? 0}
          </div>
        </div>
        <div className="p-3.5 rounded-xl bg-slate-900/80 border border-slate-800">
          <div className="text-[11px] text-slate-400 uppercase">Occluded Now</div>
          <div className="text-2xl font-bold font-mono text-amber-400 mt-0.5">
            {currentFrame?.occluded_count ?? 0}
          </div>
        </div>
        <div className="p-3.5 rounded-xl bg-slate-900/80 border border-slate-800">
          <div className="text-[11px] text-slate-400 uppercase">Identity Switches</div>
          <div className="text-2xl font-bold font-mono text-rose-400 mt-0.5">
            {summary.identity_switches ?? 0}
          </div>
        </div>
        <div className="p-3.5 rounded-xl bg-slate-900/80 border border-slate-800">
          <div className="text-[11px] text-slate-400 uppercase">MOTA / IDF1</div>
          <div className="text-xl font-bold font-mono text-white mt-0.5">
            {summary.mota ?? 0}% / {summary.idf1 ?? 0}%
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        {/* Video Viewport + Controls */}
        <div className="xl:col-span-8 rounded-xl bg-slate-900/80 border border-slate-800 overflow-hidden">
          <div className="bg-black flex items-center justify-center relative">
            <canvas ref={canvasRef} width={960} height={540} className="w-full h-auto block" />
            <div className="absolute top-3 left-3 px-2.5 py-1 rounded-md bg-slate-950/85 border border-slate-700/80 text-[11px] font-mono text-cyan-300 flex items-center gap-2">
              <span className={`w-2 h-2 rounded-full ${playing ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'}`} />
              FRAME {String(currentFrame?.frame ?? 0).padStart(4, '0')} / {totalFrames} • PROFILE{' '}
              {jobInfo.profile_code}
            </div>
          </div>

          {/* Playback Controls */}
          <div className="p-4 border-t border-slate-800 space-y-3">
            <input
              type="range"
              min={0}
              max={Math.max(0, totalFrames - 1)}
              value={frameIdx}
              onChange={(e) => setFrameIdx(Number(e.target.value))}
              className="w-full accent-cyan-500 cursor-pointer"
            />
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <button
                  onClick={() => setPlaying(true)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 transition ${
                    playing
                      ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                      : 'bg-cyan-500 text-slate-950'
                  }`}
                >
                  <Play className="w-3.5 h-3.5" /> Play
                </button>
                <button
                  onClick={() => setPlaying(false)}
                  className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-white flex items-center gap-1.5 transition"
                >
                  <Pause className="w-3.5 h-3.5" /> Pause
                </button>
                <button
                  onClick={handleStop}
                  className="px-3 py-1.5 rounded-lg bg-rose-500/15 hover:bg-rose-500/25 text-rose-300 border border-rose-500/30 text-xs font-semibold flex items-center gap-1.5 transition"
                >
                  <Square className="w-3.5 h-3.5" /> Stop
                </button>
              </div>

              <div className="flex items-center gap-2">
                <button
                  onClick={() => setShowBoxes((v) => !v)}
                  className={`px-2.5 py-1.5 rounded-lg text-xs border flex items-center gap-1 ${
                    showBoxes
                      ? 'bg-cyan-500/15 border-cyan-500/40 text-cyan-300'
                      : 'bg-slate-950 border-slate-800 text-slate-400'
                  }`}
                >
                  {showBoxes ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
                  Boxes
                </button>
                <button
                  onClick={() => setShowTrails((v) => !v)}
                  className={`px-2.5 py-1.5 rounded-lg text-xs border flex items-center gap-1 ${
                    showTrails
                      ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-300'
                      : 'bg-slate-950 border-slate-800 text-slate-400'
                  }`}
                >
                  <Activity className="w-3.5 h-3.5" /> Trails
                </button>
                <select
                  value={speed}
                  onChange={(e) => setSpeed(Number(e.target.value))}
                  className="px-2 py-1.5 rounded-lg bg-slate-950 border border-slate-800 text-xs text-slate-200"
                >
                  <option value={0.5}>0.5x</option>
                  <option value={1}>1.0x</option>
                  <option value={1.5}>1.5x</option>
                  <option value={2}>2.0x</option>
                </select>
              </div>
            </div>
          </div>
        </div>

        {/* Right: Active Tracked Persons Roster */}
        <div className="xl:col-span-4 rounded-xl bg-slate-900/80 border border-slate-800 flex flex-col max-h-[620px]">
          <div className="px-4 py-3.5 border-b border-slate-800 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Users className="w-4 h-4 text-cyan-400" />
              <h2 className="text-sm font-semibold text-white">Tracked Person Identities</h2>
            </div>
            <span className="text-xs font-mono text-slate-400">
              {activeTracks.length} active
            </span>
          </div>

          <div className="p-3 space-y-2 overflow-y-auto flex-1">
            {activeTracks.length === 0 ? (
              <div className="text-xs text-slate-400 text-center py-8">
                No active person tracks in this frame.
              </div>
            ) : (
              activeTracks.map((trk) => (
                <div
                  key={trk.id}
                  className="p-3 rounded-lg bg-slate-950/75 border border-slate-800/90 flex items-center justify-between"
                >
                  <div className="flex items-center gap-2.5">
                    <span
                      className="w-3 h-3 rounded-full shrink-0"
                      style={{ backgroundColor: trk.color || '#22d3ee' }}
                    />
                    <div>
                      <div className="text-xs font-semibold text-white font-mono">
                        Person ID {String(trk.id).padStart(2, '0')}
                      </div>
                      <div className="text-[10px] text-slate-400 font-mono">
                        Conf: {(trk.confidence * 100).toFixed(0)}%
                      </div>
                    </div>
                  </div>
                  <span
                    className={`px-2 py-0.5 rounded-full text-[10px] font-semibold border ${
                      trk.status === 'Occluded'
                        ? 'bg-amber-500/15 text-amber-300 border-amber-500/40'
                        : 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40'
                    }`}
                  >
                    {trk.status}
                  </span>
                </div>
              ))
            )}
          </div>

          <div className="p-3.5 border-t border-slate-800 bg-slate-950/50 text-[11px] text-slate-400 flex items-center gap-2">
            <GitCompareArrows className="w-4 h-4 text-cyan-400 shrink-0" />
            Dashed boxes indicate Kalman-predicted positions while a pedestrian is partially or
            fully occluded.
          </div>
        </div>
      </div>
    </div>
  );
}
