# TrackVision AI

**An Intelligent Multi-Object Tracking and Video Analytics Platform Using Adaptive Data Preprocessing and Augmentation**

TrackVision AI is an end-to-end computer vision surveillance product and research experimentation platform built with **React + Tailwind CSS**, **FastAPI**, **OpenCV**, **PyTorch / YOLOv8**, **DeepSORT**, **Albumentations**, and **PostgreSQL / SQLAlchemy**.

---

## Architecture & Screens

1. **Login & Surveillance Command Dashboard (`Login.jsx`, `Dashboard.jsx`)**
   - JWT + Argon2 authentication (`admin / trackvision2026`, `researcher / research2026`)
   - Live KPIs: Total videos processed, Unique people tracked, Average MOTA & IDF1, Current FPS, Identity Switches, Peak detected people
   - Recent video processing activity table with environment tags and instant Live Tracking launch
2. **Video Ingestion & Intelligent Environment Detection (`UploadVideo.jsx`)**
   - Upload MP4/AVI footage or pick from 4 multi-site MOT17 benchmark scenes (Shopping Mall, Airport, University Campus, Manufacturing Facility)
   - Automatic extraction of duration, resolution, and frame rate
   - **Intelligent Environment Detection**: Classifies scene as `low_light`, `crowded`, `noisy`, or `normal` and recommends a preprocessing profile
3. **Live Tracking Interface (`LiveTracking.jsx`)**
   - Unique color-coded bounding boxes (`Person ID 01`, `02`, ..., `15+`), trajectory trails, and Kalman-predicted `Occluded` state badges
   - Play, Pause, Stop, timeline scrubber, speed selector, and MP4 export
4. **Preprocessing & Augmentation Lab (`PreprocessingLab.jsx`)**
   - Enforces the research boundary: deterministic preprocessing at inference time vs Albumentations geometric/photometric/occlusion augmentations on training images & bounding-box annotations only
   - Live 3-panel visual comparison (Original vs Inference Preprocessed vs Augmented Training)
5. **Performance Comparison & Decision Support (`Experiments.jsx`)**
   - Evaluates **E1–E7** (and **A–D** 4-way matrix) across multi-seed MOT17 sequences
   - Measures **MOTA, IDF1, Identity Switches (IDSW), Precision, Recall, and FPS**
   - Includes **Identity Consistency Analysis** and **Experiment Recommendation Engine**
6. **Reports & Analytics Export (`Reports.jsx`)**
   - Downloadable **PDF** (ReportLab + Matplotlib charts) and **CSV** performance reports

---

## Quick Start

### 1. Backend & AI Engine (Python 3.12)
```powershell
cd TrackVision-AI
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
*(Optional PostgreSQL via Docker)*:
```powershell
docker compose up -d
# Set DATABASE_URL=postgresql+psycopg2://trackvision:trackvision_secret@localhost:5432/trackvision_ai
```

### 2. Frontend (React + Vite + Tailwind CSS)
```powershell
cd frontend
npm.cmd run dev
```
Open http://localhost:5173

### 3. Run Research Experiments CLI & Tests
```powershell
.\.venv\Scripts\python.exe experiments\comparison.py
.\.venv\Scripts\python.exe -m pytest tests\ -v
```
