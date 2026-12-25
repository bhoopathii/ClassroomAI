# ClassroomAI — AI-Powered Classroom Attendance & Behaviour Observation System

An integrated FastAPI, SQLAlchemy, React/TypeScript/Vite, and Computer Vision classroom attendance and behaviour observation system built for CPU execution on Windows.

---

## 1. Implemented Architecture & Actual Model Status

1. **Student & Classroom Object Detection (`src/tracking/student_tracker.py`):** Single-pass Ultralytics YOLO11n (`models/yolo/yolo11n.pt` — official COCO pretrained weights) detecting `person` (class `0`), `cell phone` (`67`), and `book` (`73`). Runs at `imgsz=960` for HD feeds (`>=1280px`) and `imgsz=640` for smaller webcam captures (`<=960x540`). No custom-trained classroom weights exist (`custom_classroom_yolo11` has not been trained locally).
2. **Multi-Student Tracking (`src/tracking/student_tracker.py`):** ByteTrack via `models/yolo/classroom_bytetrack.yaml` maintaining temporary `track_id`s across frames, handling temporary occlusion up to `45` frames (`max_occlusion_frames`), and pruning lost tracks cleanly.
3. **Face Detection & Alignment (`src/face_recognition/face_detector.py`):** InsightFace SCRFD (`models/arcface/det_500m.onnx` via ONNX Runtime CPU) locating faces and 5 landmarks across full frames + Umeyama 5-point similarity alignment to `112x112` RGB crops (with MediaPipe/Haar fallback only if ONNX is unavailable). Strict enrollment validation rejects missing faces, blurry/too-small faces, multi-face photos, bad yaw, and duplicate photos matching another enrolled student (`>= 0.72` cosine similarity).
4. **Face Recognition (`src/face_recognition/arcface.py`, `matcher.py`):** Official pretrained InsightFace `buffalo_s` MobileFaceNet (`models/arcface/w600k_mbf.onnx` via ONNX Runtime CPU) extracting 512-D L2-normalized embeddings, paired with consent-gated cosine similarity matching, margin separation, temporal consensus, periodic track re-verification against ByteTrack identity hijacking, and `UNKNOWN` fallback when confidence or image quality is insufficient. *(Note: `models/arcface/arcface.onnx` is an untuned exported fallback only used if `w600k_mbf.onnx` is missing, and never auto-verifies identities.)*
5. **Pose & Head Orientation (`src/pose/`):** MediaPipe Pose (`model_complexity=0`, budgeted per-frame refresh) for upper-body metrics (shoulder tilt, torso inclination, raised hand, hands near desk/face, head-down check) + MediaPipe Face Mesh (or 5-point `cv2.solvePnP` for small classroom faces) returning `UNKNOWN` (`is_valid=False`) when landmarks are unobservable. `6DRepNet` is not used.
6. **Behaviour Observation (`src/behaviour/behaviour_engine.py`):** Classifies 8 observable physical activity classes using verified MediaPipe Pose/HeadPose landmarks + YOLO object context, explicitly tagged as experimental heuristic/feature-derived estimates. `TSMBehaviourClassifier` (`models/tsm/tsm_classroom.pt` trained on random synthetic data) is **disabled by default (`tsm_weight=0.0`)**, and `XGBoostBehaviourClassifier` (`models/xgboost/xgboost_behaviour.json` trained on synthetic 12-D feature distributions) does not override verified landmark observations.
7. **Attendance Automation (Strict 75% Physical Presence Rule, `src/attendance/`):**
   - `Presence Percentage = (Verified Presence Minutes / Total Lecture Minutes) * 100` (>= `75.0%` -> `PRESENT`).
   - Physical attendance is strictly decoupled from behaviour observations, uses 1-second deduplicated bins (`StudentPresenceTracker`), excludes `UNKNOWN` identities, supports teacher manual track confirmation + manual override (`AuditLog`), and enforces biometric consent purge upon revocation.
8. **Backend (`backend/`):** FastAPI + SQLAlchemy (`classroom_ai.db` SQLite locally, optional PostgreSQL via `DATABASE_URL`) exposing `/api/auth`, `/api/students`, `/api/classrooms`, `/api/attendance`, `/api/analytics`, and `/health` (`/api/health`).
9. **Frontend (`frontend/`):** React 18 + TypeScript + Vite + Tailwind CSS + Recharts minimal monochrome UI with browser-native `getUserMedia()` webcam capture, local/uploaded video processing & frame replay, seating arrangement grid, attendance/audit tables, CSV/PDF export, and recorded session playback.

---

## 2. Database Schema Overview (`backend/database/models.py`)

13 SQLAlchemy tables created via `Base.metadata.create_all(bind=engine)`:
`users`, `students`, `classrooms`, `classroom_students`, `seating_assignments`, `consent_records`, `lecture_sessions`, `attendance_records`, `presence_observations`, `behaviour_observations`, `model_versions`, `audit_logs`, `student_face_embeddings`.

---

## 3. Windows Setup & Running Locally

### Prerequisites
- Python 3.11 virtual environment (`ClassroomAI\.venv`)
- Node.js & npm (for `ClassroomAI\frontend`)

### Step 1: Environment Check
```powershell
cd "<ACTUAL_CLASSROOMAI_PROJECT_PATH>"
.\.venv\Scripts\python.exe check_environment.py
.\.venv\Scripts\python.exe -m pip check
```

### Step 2: Start FastAPI Backend (Terminal 1)
Note: `frontend/vite.config.ts` and `frontend/.env.local` are configured for backend port **`8001`** locally:
```powershell
cd "<ACTUAL_CLASSROOMAI_PROJECT_PATH>"
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
```
- API Docs (Swagger UI): `http://127.0.0.1:8001/docs`
- Health Check: `http://127.0.0.1:8001/health`

### Step 3: Start React/Vite Frontend (Terminal 2)
```powershell
cd "<ACTUAL_CLASSROOMAI_PROJECT_PATH>\frontend"
npm install
npm run dev
```
- Dashboard UI: `http://localhost:5173`

### Step 4: Camera Setup (Built-in Laptop Webcam)
- Live camera capture runs inside your browser via `navigator.mediaDevices.getUserMedia()` (built-in laptop webcam only).
- Ensure access via `http://localhost:5173` (required secure origin for `getUserMedia()`), grant browser camera permission when prompted, and close other apps locking the webcam if busy.

---

## 4. Testing & Build Verification

### Backend & ML Unit / Integration Tests
```powershell
cd "<ACTUAL_CLASSROOMAI_PROJECT_PATH>"
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

### Production Frontend TypeScript & Build
```powershell
cd "<ACTUAL_CLASSROOMAI_PROJECT_PATH>\frontend"
npx tsc --noEmit
npm run build
```

---

## 5. Demonstration Workflow
1. Start backend (`:8001`) and frontend (`:5173`), then open `http://localhost:5173`.
2. In **Settings**, create a classroom (or select your classroom in the top selector).
3. In **Students**, register students with biometric consent and upload a clear front-facing photo for each consented student (`POST /api/students/{id}/face-enroll`).
4. In **Live Monitoring** (or **Overview**), click **Start Lecture**.
5. Click **Open Live Camera** to stream built-in laptop webcam frames, OR open **Video Source** to analyze a local `.mp4` path / upload a video file (`clips/clip1.mp4` for wide-angle tracking, or close-up clips).
6. Review any `Unknown` tracks under **Confirm Tracks**, adjust statuses if needed in **Attendance** (`Manual Override` -> creates immutable `AuditLog`), and inspect charts in **Observations** and **Analytics**.
7. Click **Stop Lecture** to finalize and persist `AttendanceRecord`s + annotated `.mp4` replay in **Reports** (and download CSV / Print PDF).

---

## 6. Known Limitations
1. Official COCO `yolo11n.pt` misses many tiny/partially occluded students in distant back-row 60–70 seat wide-angle CCTV footage compared to custom fine-tuned weights; CPU inference on 60–70 students runs at offline batch speed (~2–6 FPS), whereas close-up laptop webcam monitoring runs near ~4–7 FPS depending on lighting and active faces.
2. Small/distant classroom faces (<24px face height) lack discriminative facial resolution for reliable ArcFace recognition and intentionally remain `UNKNOWN`.
3. `XGBoostBehaviourClassifier` (`xgboost_behaviour.json`) and `TSMBehaviourClassifier` (`tsm_classroom.pt`) were trained on synthetic scripts (`training/`); runtime behaviour relies directly on MediaPipe Pose/HeadPose cues plus YOLO phone/book context (`TSM` disabled).
4. API endpoints support local reviewer workflows without mandatory JWT Bearer enforcement on all routes for usability; set `JWT_SECRET_KEY` and `ALLOWED_ORIGINS` before any shared network deployment.
