"""
ClassroomAI - Classrooms & Lecture Sessions Endpoints
"""

import os
import tempfile
import time
from typing import List, Optional
from datetime import datetime
import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from ..database.connection import SessionLocal, get_db
from ..database.models import Classroom, ClassroomStudent, LectureSession, Student, User
from ..schemas.schemas import (
    ClassroomCreate,
    ClassroomEnrollRequest,
    SessionResponse,
    SessionStart,
)
from ..services.auth_service import decode_access_token, hash_password
from ..services.session_manager import RECORDED_SESSIONS_DIR, session_manager

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
MAX_VIDEO_UPLOAD_BYTES = 300 * 1024 * 1024  # 300 MB

router = APIRouter(prefix="/classrooms", tags=["Classrooms"])


@router.get("", response_model=List[dict])
def list_classrooms(db: Session = Depends(get_db)):
    classrooms = db.query(Classroom).all()
    return [
        {
            "id": c.id,
            "name": c.name,
            "room_number": c.room_number,
            "camera_source": c.camera_source,
            "total_capacity": c.total_capacity
        }
        for c in classrooms
    ]


@router.post("", response_model=dict)
def create_classroom(c_in: ClassroomCreate, db: Session = Depends(get_db)):
    classroom = Classroom(
        name=c_in.name,
        room_number=c_in.room_number,
        camera_source=c_in.camera_source,
        total_capacity=c_in.total_capacity
    )
    db.add(classroom)
    db.commit()
    db.refresh(classroom)
    return {"id": classroom.id, "name": classroom.name, "room_number": classroom.room_number}


@router.post("/{classroom_id}/enroll")
def enroll_student_in_classroom(
    classroom_id: str,
    enroll_in: ClassroomEnrollRequest,
    db: Session = Depends(get_db),
):
    classroom = db.query(Classroom).filter(Classroom.id == classroom_id).first()
    if not classroom:
        raise HTTPException(status_code=404, detail="Classroom not found.")

    student = db.query(Student).filter(Student.id == enroll_in.student_id).first()
    if not student:
        raise HTTPException(status_code=404, detail="Student not found.")

    existing = (
        db.query(ClassroomStudent)
        .filter(
            ClassroomStudent.classroom_id == classroom_id,
            ClassroomStudent.student_id == enroll_in.student_id,
        )
        .first()
    )
    if existing:
        return {"message": "Student already enrolled in classroom.", "enrollment_id": existing.id}

    enrollment = ClassroomStudent(
        classroom_id=classroom_id,
        student_id=enroll_in.student_id,
    )
    db.add(enrollment)
    db.commit()
    db.refresh(enrollment)
    session_manager.register_student_in_active_classroom_sessions(classroom_id, student, db)
    return {"message": "Student enrolled in classroom.", "enrollment_id": enrollment.id}


@router.get("/{classroom_id}/students")
def list_classroom_students(classroom_id: str, db: Session = Depends(get_db)):
    classroom = db.query(Classroom).filter(Classroom.id == classroom_id).first()
    if not classroom:
        raise HTTPException(status_code=404, detail="Classroom not found.")

    enrollments = (
        db.query(ClassroomStudent)
        .filter(ClassroomStudent.classroom_id == classroom_id)
        .all()
    )
    students = []
    for e in enrollments:
        s = db.query(Student).filter(Student.id == e.student_id).first()
        if s:
            students.append({
                "id": s.id,
                "roll_number": s.roll_number,
                "full_name": s.full_name,
                "consent_given": bool(s.consent.consent_given) if s.consent else False,
            })
    return students


@router.get("/sessions", response_model=List[SessionResponse])
def list_sessions(classroom_id: Optional[str] = None, db: Session = Depends(get_db)):
    query = db.query(LectureSession)
    if classroom_id:
        query = query.filter(LectureSession.classroom_id == classroom_id)
    return query.order_by(LectureSession.start_time.desc()).all()


@router.post("/sessions/start", response_model=SessionResponse)
def start_session(
    s_in: SessionStart,
    request: Request,
    teacher_id: Optional[str] = None,
    db: Session = Depends(get_db),
):
    classroom = db.query(Classroom).filter(Classroom.id == s_in.classroom_id).first()
    if not classroom:
        raise HTTPException(status_code=404, detail="Classroom not found.")

    if s_in.duration_minutes <= 0:
        raise HTTPException(status_code=400, detail="duration_minutes must be greater than 0.")

    if not teacher_id:
        auth_header = request.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            payload = decode_access_token(auth_header[7:].strip())
            token_user_id = payload.get("sub") if payload else None
            if token_user_id:
                token_user = db.query(User).filter(User.id == token_user_id).first()
                if token_user:
                    teacher_id = token_user.id

    if not teacher_id:
        teacher = db.query(User).first()
        if teacher:
            teacher_id = teacher.id
        else:
            default_user = User(
                id="DEFAULT_TEACHER",
                email="default-teacher@classroomai.local",
                hashed_password=hash_password("default-system-account"),
                full_name="Default Teacher",
                role="teacher",
            )
            db.add(default_user)
            db.commit()
            teacher_id = default_user.id

    session = LectureSession(
        classroom_id=s_in.classroom_id,
        teacher_id=teacher_id,
        subject_title=s_in.subject_title,
        duration_minutes=s_in.duration_minutes,
        status="ACTIVE"
    )
    db.add(session)
    db.commit()
    db.refresh(session)

    try:
        session_manager.start_session(session=session, classroom=classroom, db=db)
    except Exception as exc:
        db.delete(session)
        db.commit()
        raise HTTPException(status_code=500, detail=str(exc))

    return session


@router.post("/sessions/{session_id}/process-frame")
async def process_session_frame(
    session_id: str,
    file: UploadFile = File(...),
    timestamp: Optional[float] = None,
    db: Session = Depends(get_db),
):
    session = db.query(LectureSession).filter(LectureSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    if session.status != "ACTIVE":
        raise HTTPException(status_code=409, detail=f"Session is already {session.status}.")

    raw_bytes = await file.read()
    np_arr = np.frombuffer(raw_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image frame.")

    ts = timestamp if timestamp is not None else time.time()

    def _run_frame():
        worker_db = SessionLocal()
        try:
            return session_manager.process_frame(session_id, frame, timestamp=ts, db=worker_db)
        finally:
            worker_db.close()

    try:
        return await run_in_threadpool(_run_frame)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.post("/sessions/{session_id}/process-video")
async def process_session_video(
    session_id: str,
    source: Optional[str] = None,
    max_frames: Optional[int] = None,
    db: Session = Depends(get_db),
):
    session = db.query(LectureSession).filter(LectureSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    if session.status != "ACTIVE":
        raise HTTPException(status_code=409, detail=f"Session is already {session.status}.")

    classroom = db.query(Classroom).filter(Classroom.id == session.classroom_id).first()
    video_source = source or (classroom.camera_source if classroom else "0")
    try:
        return await run_in_threadpool(
            session_manager.process_video_source,
            session_id=session_id,
            source=video_source,
            db_factory=SessionLocal,
            max_frames=max_frames,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/sessions/{session_id}/latest-frame")
def get_latest_session_frame(session_id: str, db: Session = Depends(get_db)):
    """Poll latest processed frame telemetry and video processing progress."""
    session = db.query(LectureSession).filter(LectureSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    return session_manager.get_latest_frame_state(session_id)


@router.get("/sessions/{session_id}/latest-frame.jpg")
def get_latest_session_frame_image(
    session_id: str,
    frame_idx: Optional[int] = None,
    db: Session = Depends(get_db),
):
    """Serve the latest or requested annotated JPEG frame for live monitoring preview."""
    session = db.query(LectureSession).filter(LectureSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    jpg_bytes = session_manager.get_annotated_frame_jpeg(session_id, frame_idx=frame_idx)
    if jpg_bytes is None:
        raise HTTPException(status_code=404, detail="No processed frame available yet.")
    cache_header = "private, max-age=60" if frame_idx is not None else "no-store"
    return Response(
        content=jpg_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": cache_header},
    )


@router.get("/sessions/{session_id}/video-frames")
def get_session_video_frames(session_id: str, db: Session = Depends(get_db)):
    """Return cached per-frame telemetry timeline for in-browser replay of analyzed clips."""
    session = db.query(LectureSession).filter(LectureSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    return session_manager.get_video_frames_timeline(session_id)


@router.post("/sessions/{session_id}/upload-video")
async def upload_and_process_video(
    session_id: str,
    file: UploadFile = File(...),
    max_frames: Optional[int] = 150,
    db: Session = Depends(get_db),
):
    session = db.query(LectureSession).filter(LectureSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    if session.status != "ACTIVE":
        raise HTTPException(status_code=409, detail=f"Session is already {session.status}.")

    safe_name = os.path.basename(file.filename or "upload.mp4")
    suffix = os.path.splitext(safe_name)[1].lower() or ".mp4"
    if suffix not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{suffix}'. Allowed: {sorted(ALLOWED_VIDEO_EXTENSIONS)}.",
        )
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")
    if len(content) > MAX_VIDEO_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded video exceeds 300 MB size limit.")

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp.write(content)
        tmp.close()
        return await run_in_threadpool(
            session_manager.process_video_source,
            session_id=session_id,
            source=tmp.name,
            db_factory=SessionLocal,
            max_frames=max_frames,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        if os.path.exists(tmp.name):
            os.remove(tmp.name)


@router.get("/recorded-videos")
def list_recorded_videos(db: Session = Depends(get_db)):
    """List all finalized annotated session videos on disk."""
    items = []
    if RECORDED_SESSIONS_DIR.exists():
        for video_file in sorted(RECORDED_SESSIONS_DIR.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True):
            if video_file.stat().st_size <= 1024:
                continue
            sess_id = video_file.stem
            session = db.query(LectureSession).filter(LectureSession.id == sess_id).first()
            if not session:
                continue
            classroom = db.query(Classroom).filter(Classroom.id == session.classroom_id).first()
            items.append({
                "session_id": sess_id,
                "classroom_id": session.classroom_id,
                "classroom_name": classroom.name if classroom else "Unknown",
                "subject_title": session.subject_title,
                "status": session.status,
                "start_time": session.start_time.isoformat() if session.start_time else None,
                "file_size_mb": round(video_file.stat().st_size / (1024 * 1024), 2),
                "video_url": f"/api/classrooms/sessions/{sess_id}/recorded-video",
            })
    return items


@router.get("/sessions/{session_id}/recorded-video")
def get_recorded_video(session_id: str, download: bool = False, db: Session = Depends(get_db)):
    """Stream or download the annotated recorded video for a completed lecture session."""
    ctx = session_manager.get_context(session_id)
    if ctx is not None:
        raise HTTPException(
            status_code=409,
            detail="Session is still ACTIVE. Stop the lecture first to finalize the recorded video.",
        )

    video_path = RECORDED_SESSIONS_DIR / f"{session_id}.mp4"
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="No recorded video found for this session.")

    headers = {}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="annotated_{session_id}.mp4"'

    return FileResponse(
        path=str(video_path),
        media_type="video/mp4",
        headers=headers,
    )


@router.post("/sessions/{session_id}/stop")
def stop_session(session_id: str, db: Session = Depends(get_db)):
    try:
        result = session_manager.stop_session(session_id=session_id, db=db)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {"message": "Session completed successfully", **result}
