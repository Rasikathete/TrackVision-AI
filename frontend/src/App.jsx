import React, { useEffect, useState } from 'react';
import {
  BarChart3,
  Eye,
  FileBarChart,
  LayoutDashboard,
  LogOut,
  Sliders,
  UploadCloud,
  Video,
} from 'lucide-react';
import { clearAuthSession, getStoredUser, getToken } from './api';
import Dashboard from './pages/Dashboard';
import Experiments from './pages/Experiments';
import LiveTracking from './pages/LiveTracking';
import Login from './pages/Login';
import PreprocessingLab from './pages/PreprocessingLab';
import Reports from './pages/Reports';
import UploadVideo from './pages/UploadVideo';

const NAV_ITEMS = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'upload', label: 'Video Upload', icon: UploadCloud },
  { id: 'tracking', label: 'Live Tracking', icon: Video },
  { id: 'preprocessing', label: 'Prep & Augmentation', icon: Sliders },
  { id: 'experiments', label: 'Experiments (E1–E7)', icon: BarChart3 },
  { id: 'reports', label: 'Reports & Export', icon: FileBarChart },
];

export default function App() {
  const [user, setUser] = useState(() => (getToken() ? getStoredUser() : null));
  const [page, setPage] = useState('dashboard');
  const [selectedJobId, setSelectedJobId] = useState(null);
  const [preselectedConfig, setPreselectedConfig] = useState(null);

  useEffect(() => {
    const onUnauth = () => setUser(null);
    window.addEventListener('trackvision:unauthorized', onUnauth);
    return () => window.removeEventListener('trackvision:unauthorized', onUnauth);
  }, []);

  if (!user) {
    return <Login onLoginSuccess={(u) => setUser(u)} />;
  }

  const handleLogout = () => {
    clearAuthSession();
    setUser(null);
  };

  const openJobInLiveTracking = (jobId) => {
    setSelectedJobId(jobId);
    setPage('tracking');
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex">
      {/* Sidebar */}
      <aside className="w-64 shrink-0 bg-slate-900/90 border-r border-slate-800/90 flex flex-col justify-between sticky top-0 h-screen">
        <div>
          <div className="p-5 border-b border-slate-800/90 flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-cyan-500 to-emerald-500 flex items-center justify-center shadow-lg shadow-cyan-500/20">
              <Eye className="w-5 h-5 text-slate-950" />
            </div>
            <div>
              <div className="text-sm font-bold text-white tracking-tight">
                TrackVision <span className="text-cyan-400">AI</span>
              </div>
              <div className="text-[10px] text-slate-400 uppercase tracking-wider">
                MOT Surveillance Lab
              </div>
            </div>
          </div>

          <nav className="p-3 space-y-1">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const active = page === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setPage(item.id)}
                  className={`w-full px-3.5 py-2.5 rounded-xl text-xs font-medium flex items-center gap-2.5 transition ${
                    active
                      ? 'bg-cyan-500/15 text-cyan-300 border border-cyan-500/35 shadow-sm'
                      : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/50 border border-transparent'
                  }`}
                >
                  <Icon className={`w-4 h-4 ${active ? 'text-cyan-400' : 'text-slate-500'}`} />
                  {item.label}
                </button>
              );
            })}
          </nav>
        </div>

        <div className="p-4 border-t border-slate-800/90 space-y-3">
          <div className="p-3 rounded-xl bg-slate-950/70 border border-slate-800">
            <div className="text-xs font-semibold text-white truncate">{user.full_name}</div>
            <div className="text-[10px] text-cyan-400 uppercase font-mono mt-0.5">
              Role: {user.role}
            </div>
          </div>
          <button
            onClick={handleLogout}
            className="w-full py-2 px-3 rounded-lg bg-slate-800/70 hover:bg-rose-500/20 hover:text-rose-300 text-xs font-medium text-slate-300 flex items-center justify-center gap-1.5 transition"
          >
            <LogOut className="w-3.5 h-3.5" />
            Sign Out
          </button>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 min-w-0 p-6 lg:p-8 overflow-y-auto">
        <div className="max-w-7xl mx-auto">
          {page === 'dashboard' && (
            <Dashboard onNavigate={setPage} onOpenJob={openJobInLiveTracking} />
          )}
          {page === 'upload' && (
            <UploadVideo
              preselectedConfig={preselectedConfig}
              onJobCompleted={openJobInLiveTracking}
            />
          )}
          {page === 'tracking' && <LiveTracking selectedJobId={selectedJobId} />}
          {page === 'preprocessing' && (
            <PreprocessingLab
              onApplyToUpload={(cfg) => {
                setPreselectedConfig(cfg);
                setPage('upload');
              }}
            />
          )}
          {page === 'experiments' && <Experiments />}
          {page === 'reports' && <Reports />}
        </div>
      </main>
    </div>
  );
}
