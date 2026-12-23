# BehaviourAttendence (ClassroomAI) — Classroom Monitoring & Attendance System

An integrated FastAPI, SQLAlchemy, React/Vite, and Computer Vision classroom attendance and behaviour observation system built for CPU execution on Windows.

---

## 1. Current System Architecture & Model Status

1. **Student & Object Detection (`src/tracking/student_tracker.py`):** Single-pass YOLO11n (`models/yolo/yolo11n.pt`) detecting `person` (0), `cell phone` (67), and `book` (73).
2. **Multi-Student Tracking (`src/tracking/student_tracker.py`):** ByteTrack (`bytetrack.yaml`) maintaining temporary `track_id`s across frames and pruning lost tracks after `max_occlusion_frames`.
3. **Face Recognition (`src/face_recognition/`):** Official InsightFace `buffalo_s` (`models/arcface/w600k_mbf.onnx`) via ONNX Runtime CPU with OpenCV Haar Cascade face detection, consent enforcement (`StudentFaceEmbedding` purged on revocation), and strict gating (`is_weights_verified=False` by default until labeled recognition is validated).
4. **Pose & Head-Pose (`src/pose/`):** MediaPipe Pose (`model_complexity=0`) upper-body landmarks and MediaPipe Face Mesh + `cv2.solvePnP` 3D Euler angles + `mouth_open_ratio` talking cue (`is_valid=False` when landmarks are unavailable).
5. **Behaviour Observation (`src/behaviour/`):** `XGBoostBehaviourClassifier` (`models/xgboost/xgboost_behaviour.json`, trained on synthetic 12-D vectors — **unvalidated**) with untrained `TSMBehaviourClassifier` disabled by default.
6. **Attendance Automation (75% Rule, `src/attendance/`):** `(Verified Presence Minutes / Total Lecture Minutes) * 100 >= 75.0% -> PRESENT`, strictly decoupled from behaviour observations, with teacher identity confirmation, manual override, and immutable `AuditLog`.
7. **Backend (`backend/`):** FastAPI + SQLAlchemy (SQLite `classroom_ai.db` or PostgreSQL via `DATABASE_URL`).
8. **Frontend (`frontend/`):** React 18 + TypeScript + Vite + Tailwind CSS + Recharts with Light/Dark theme toggle.

---

## 2. Windows Setup & Running the Application

### Prerequisites
- Python 3.11 (`ClassroomAI\.venv`)
- Node.js & npm (for `ClassroomAI\frontend`)

### 1. Start FastAPI Backend (Terminal 1)
```powershell
cd "d:\Behaviour Attendence\ClassroomAI"
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
- API Docs (Swagger UI): `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/health`

### 2. Start React/Vite Frontend (Terminal 2)
```powershell
cd "d:\Behaviour Attendence\ClassroomAI\frontend"
npm install
npm run dev
```
- Dashboard UI: `http://localhost:5173`

### 3. Run Backend & ML Test Suite
```powershell
cd "d:\Behaviour Attendence\ClassroomAI"
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

### 4. Production Frontend Build
```powershell
cd "d:\Behaviour Attendence\ClassroomAI\frontend"
npm run build
```
