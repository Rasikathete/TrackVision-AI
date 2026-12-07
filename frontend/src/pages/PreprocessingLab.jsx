import React, { useEffect, useState } from 'react';
import { Eye, Info, Layers, Play, Sliders, Sparkles } from 'lucide-react';
import { apiFetch } from '../api';

export default function PreprocessingLab({ onApplyToUpload }) {
  const [videos, setVideos] = useState([]);
  const [videoId, setVideoId] = useState('');
  const [frameIndex, setFrameIndex] = useState(18);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);

  const [prep, setPrep] = useState({
    resize_preset: '640x360',
    normalization: true,
    noise_reduction: true,
    noise_method: 'bilateral',
    clahe_contrast: true,
    contrast_factor: 1.12,
    brightness_delta: 0,
    gamma: 0.9,
  });

  const [aug, setAug] = useState({
    horizontal_flip: true,
    scaling: true,
    brightness_variation: 'medium',
    contrast_adjustable: 1.25,
    occlusion_simulation: true,
    seed: 42,
  });

  useEffect(() => {
    apiFetch('/api/videos').then((list) => {
      setVideos(list);
      if (list.length > 0) setVideoId(String(list[0].id));
    });
  }, []);

  const runPreview = async () => {
    setLoading(true);
    try {
      const data = await apiFetch('/api/preprocessing/preview', {
        method: 'POST',
        body: JSON.stringify({
          video_id: videoId ? Number(videoId) : null,
          frame_index: Number(frameIndex),
          preprocessing: prep,
          augmentation: aug,
        }),
      });
      setPreview(data);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (videoId) {
      runPreview();
    }
  }, [videoId]);

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">
            Preprocessing & Augmentation Configuration Lab
          </h1>
          <p className="text-sm text-slate-400">
            Configure deterministic inference preprocessing vs training-only Albumentations
            augmentations.
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <button
            onClick={runPreview}
            disabled={loading}
            className="px-4 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-white flex items-center gap-1.5 transition"
          >
            <Eye className="w-3.5 h-3.5 text-cyan-400" />
            {loading ? 'Rendering...' : 'Render Live Preview'}
          </button>
          <button
            onClick={() =>
              onApplyToUpload({
                profileCode: 'E7',
                preprocessing: prep,
                augmentation: aug,
              })
            }
            className="px-4 py-2 rounded-lg bg-gradient-to-r from-cyan-500 to-emerald-500 hover:from-cyan-400 hover:to-emerald-400 text-slate-950 text-xs font-bold flex items-center gap-1.5 transition"
          >
            <Play className="w-3.5 h-3.5 fill-current" />
            Apply to Video Pipeline
          </button>
        </div>
      </div>

      {/* Research Rule Banner */}
      <div className="p-3.5 rounded-xl bg-cyan-950/35 border border-cyan-500/30 flex items-start gap-3 text-xs text-cyan-100">
        <Info className="w-4 h-4 text-cyan-400 shrink-0 mt-0.5" />
        <div>
          <span className="font-semibold text-cyan-300">Research Separation Guarantee:</span>{' '}
          Augmentations (horizontal flip, scaling, brightness jitter, occlusion cutout) are
          applied strictly to <strong>training images and bounding-box annotations</strong>. They
          never randomly flip or hide people in a live surveillance stream; at inference time,
          only deterministic preprocessing is applied consistently.
        </div>
      </div>

      {/* Config Controls Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {/* Inference Preprocessing */}
        <div className="p-5 rounded-xl bg-slate-900/75 border border-slate-800 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <div className="flex items-center gap-2">
              <Sliders className="w-4 h-4 text-cyan-400" />
              <h2 className="text-sm font-semibold text-white">
                Inference Preprocessing (Live Video Stream)
              </h2>
            </div>
            <span className="text-[10px] px-2 py-0.5 rounded-full bg-cyan-500/15 text-cyan-300 border border-cyan-500/30 uppercase">
              Deterministic
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
            <div>
              <label className="block text-slate-300 font-medium mb-1">
                Resizing (Standard Dimensions)
              </label>
              <select
                value={prep.resize_preset}
                onChange={(e) => setPrep({ ...prep, resize_preset: e.target.value })}
                className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-800 text-white"
              >
                <option value="native">Native (Original)</option>
                <option value="640x360">640 x 360 (16:9 Fast)</option>
                <option value="640x640">640 x 640 (YOLO Standard)</option>
                <option value="1280x720">1280 x 720 (HD)</option>
                <option value="416x416">416 x 416 (Edge)</option>
              </select>
            </div>

            <div>
              <label className="block text-slate-300 font-medium mb-1">Noise Reduction Filter</label>
              <select
                value={prep.noise_method}
                onChange={(e) => setPrep({ ...prep, noise_method: e.target.value })}
                className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-800 text-white"
              >
                <option value="bilateral">Bilateral (Edge-Preserving)</option>
                <option value="gaussian">Gaussian Blur</option>
                <option value="nlm">Non-Local Means Denoise</option>
              </select>
            </div>

            <label className="flex items-center justify-between p-3 rounded-lg bg-slate-950 border border-slate-800 cursor-pointer">
              <span className="text-slate-200 font-medium">Normalization</span>
              <input
                type="checkbox"
                checked={prep.normalization}
                onChange={(e) => setPrep({ ...prep, normalization: e.target.checked })}
                className="accent-cyan-500 w-4 h-4"
              />
            </label>

            <label className="flex items-center justify-between p-3 rounded-lg bg-slate-950 border border-slate-800 cursor-pointer">
              <span className="text-slate-200 font-medium">Noise Reduction</span>
              <input
                type="checkbox"
                checked={prep.noise_reduction}
                onChange={(e) => setPrep({ ...prep, noise_reduction: e.target.checked })}
                className="accent-cyan-500 w-4 h-4"
              />
            </label>

            <label className="flex items-center justify-between p-3 rounded-lg bg-slate-950 border border-slate-800 cursor-pointer">
              <span className="text-slate-200 font-medium">CLAHE Adaptive Contrast</span>
              <input
                type="checkbox"
                checked={prep.clahe_contrast}
                onChange={(e) => setPrep({ ...prep, clahe_contrast: e.target.checked })}
                className="accent-cyan-500 w-4 h-4"
              />
            </label>

            <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
              <div className="flex justify-between text-slate-300 mb-1">
                <span>Gamma Correction</span>
                <span className="font-mono text-cyan-300">{prep.gamma}</span>
              </div>
              <input
                type="range"
                min="0.6"
                max="1.5"
                step="0.05"
                value={prep.gamma}
                onChange={(e) => setPrep({ ...prep, gamma: Number(e.target.value) })}
                className="w-full accent-cyan-500"
              />
            </div>
          </div>
        </div>

        {/* Training Augmentation */}
        <div className="p-5 rounded-xl bg-slate-900/75 border border-slate-800 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <div className="flex items-center gap-2">
              <Layers className="w-4 h-4 text-emerald-400" />
              <h2 className="text-sm font-semibold text-white">
                Training Data Augmentation (Albumentations)
              </h2>
            </div>
            <span className="text-[10px] px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 uppercase">
              Training Split Only
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
            <label className="flex items-center justify-between p-3 rounded-lg bg-slate-950 border border-slate-800 cursor-pointer">
              <span className="text-slate-200 font-medium">Horizontal Flip</span>
              <input
                type="checkbox"
                checked={aug.horizontal_flip}
                onChange={(e) => setAug({ ...aug, horizontal_flip: e.target.checked })}
                className="accent-emerald-500 w-4 h-4"
              />
            </label>

            <label className="flex items-center justify-between p-3 rounded-lg bg-slate-950 border border-slate-800 cursor-pointer">
              <span className="text-slate-200 font-medium">Random Scaling</span>
              <input
                type="checkbox"
                checked={aug.scaling}
                onChange={(e) => setAug({ ...aug, scaling: e.target.checked })}
                className="accent-emerald-500 w-4 h-4"
              />
            </label>

            <div>
              <label className="block text-slate-300 font-medium mb-1">
                Brightness Variation
              </label>
              <select
                value={aug.brightness_variation}
                onChange={(e) => setAug({ ...aug, brightness_variation: e.target.value })}
                className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-800 text-white"
              >
                <option value="none">Disabled</option>
                <option value="low">Low Variation</option>
                <option value="medium">Medium Variation</option>
                <option value="high">High Variation</option>
              </select>
            </div>

            <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
              <div className="flex justify-between text-slate-300 mb-1">
                <span>Contrast Adjustable</span>
                <span className="font-mono text-emerald-300">{aug.contrast_adjustable}x</span>
              </div>
              <input
                type="range"
                min="0.8"
                max="1.6"
                step="0.05"
                value={aug.contrast_adjustable}
                onChange={(e) =>
                  setAug({ ...aug, contrast_adjustable: Number(e.target.value) })
                }
                className="w-full accent-emerald-500"
              />
            </div>

            <label className="sm:col-span-2 flex items-center justify-between p-3 rounded-lg bg-slate-950 border border-slate-800 cursor-pointer">
              <div>
                <div className="text-slate-200 font-medium">
                  Occlusion Simulation (CoarseDropout / Cutout)
                </div>
                <div className="text-[11px] text-slate-400">
                  Simulates partial pedestrian occlusion during training to reduce ID switches
                </div>
              </div>
              <input
                type="checkbox"
                checked={aug.occlusion_simulation}
                onChange={(e) => setAug({ ...aug, occlusion_simulation: e.target.checked })}
                className="accent-emerald-500 w-4 h-4"
              />
            </label>
          </div>
        </div>
      </div>

      {/* Live Visual Comparison Strip */}
      <div className="p-5 rounded-xl bg-slate-900/75 border border-slate-800 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-cyan-400" />
            <h2 className="text-sm font-semibold text-white">
              Visual Pipeline Inspection (Frame #{frameIndex})
            </h2>
          </div>

          <div className="flex items-center gap-3 text-xs">
            <select
              value={videoId}
              onChange={(e) => setVideoId(e.target.value)}
              className="px-2.5 py-1.5 rounded-lg bg-slate-950 border border-slate-800 text-white"
            >
              {videos.map((v) => (
                <option key={v.id} value={v.id}>
                  {v.name}
                </option>
              ))}
            </select>
            <input
              type="number"
              min={1}
              max={90}
              value={frameIndex}
              onChange={(e) => setFrameIndex(Number(e.target.value))}
              className="w-20 px-2.5 py-1.5 rounded-lg bg-slate-950 border border-slate-800 text-white font-mono"
            />
          </div>
        </div>

        {preview && (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="rounded-xl bg-slate-950 border border-slate-800 overflow-hidden">
              <div className="px-3 py-2 border-b border-slate-800 text-xs font-semibold text-slate-300">
                1. Original Frame + Ground Truth
              </div>
              <img src={preview.original_image} alt="Original" className="w-full h-auto" />
            </div>

            <div className="rounded-xl bg-slate-950 border border-cyan-500/30 overflow-hidden">
              <div className="px-3 py-2 border-b border-slate-800 text-xs font-semibold text-cyan-300">
                2. Inference Preprocessing Output
              </div>
              <img src={preview.preprocessed_image} alt="Preprocessed" className="w-full h-auto" />
            </div>

            <div className="rounded-xl bg-slate-950 border border-emerald-500/30 overflow-hidden">
              <div className="px-3 py-2 border-b border-slate-800 text-xs font-semibold text-emerald-300">
                3. Training Augmentation ({preview.augmentation_meta?.backend || 'albumentations'})
              </div>
              <img
                src={preview.augmented_training_image}
                alt="Augmented Training"
                className="w-full h-auto"
              />
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
