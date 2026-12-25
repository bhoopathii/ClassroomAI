"""
ClassroomAI - Active Lecture Session & ML Pipeline Coordinator
Connects ClassroomAIPipeline (YOLO11, ByteTrack, ArcFace, AttendanceEngine)
with the FastAPI backend and SQLAlchemy database.
"""

from collections import deque
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from sqlalchemy.orm import Session

from ..database.models import (
    AttendanceRecord,
    BehaviourObservation,
    Classroom,
    ClassroomStudent,
    ConsentRecord,
    LectureSession,
    PresenceObservation,
    Student,
    StudentFaceEmbedding,
)
from src.classroom_pipeline import ClassroomAIPipeline

logger = logging.getLogger("ClassroomAI.SessionManager")

RECORDED_SESSIONS_DIR = Path(__file__).resolve().parent.parent.parent / "recorded_sessions"
RECORDED_SESSIONS_DIR.mkdir(parents=True, exist_ok=True)


_BEHAVIOUR_SHORT_LABELS = {
    "facing_teaching_area": "Facing Front",
    "writing": "Writing",
    "raising_hand": "Raising Hand",
    "using_mobile_phone": "Mobile Phone",
    "head_down_posture": "Head Down",
    "looking_away": "Looking Away",
    "head_resting_on_hand": "Hand on Face",
    "reading_or_notebook": "Notebook",
    "using_phone": "Mobile Phone",
    "sleeping_or_head_down": "Head Down",
    "turning_or_talking": "Looking Away",
    "other_or_unknown": "Unknown",
}


def _annotate_session_frame(frame: np.ndarray, result: Dict[str, Any]) -> np.ndarray:
    """Draw student bounding boxes, identity labels, behaviour tags, and session telemetry."""
    annotated = frame.copy()
    h, w = annotated.shape[:2]
    font_scale = 0.45 if w >= 1000 else 0.5
    for obs in result.get("observations", []):
        x1, y1, x2, y2 = obs["box"]
        is_verified = bool(obs.get("is_verified"))
        color = (22, 163, 74) if is_verified else (24, 24, 27)  # Green (#16A34A) or Charcoal (#18181B) in BGR
        box_border = (22, 163, 74) if is_verified else (255, 255, 255)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), box_border, 2, cv2.LINE_AA)

        tid = obs["track_id"]
        name = obs.get("student_name")
        if name == f"Unknown {tid}":
            ident_text = "Unknown"
        else:
            ident_text = name or ("VERIFIED" if is_verified else "Unknown")
        raw_beh = obs.get("behaviour", "other_or_unknown")
        beh = _BEHAVIOUR_SHORT_LABELS.get(raw_beh, raw_beh)
        conf = int(round(float(obs.get("confidence", 0.0)) * 100))
        label = f"#{tid} {ident_text} | {beh} ({conf}%)"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        banner_bottom = 34
        ly = max(banner_bottom + th + 8, y1)
        cv2.rectangle(annotated, (x1, ly - th - 8), (x1 + tw + 10, ly), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 5, ly - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    header = (
        f"Frame {result.get('frame_idx', 0)} | Active: {result.get('active_students', 0)} | "
        f"Latency: {result.get('latency_ms', 0.0):.1f}ms"
    )
    cv2.rectangle(annotated, (0, 0), (w, 34), (24, 24, 27), -1)
    cv2.putText(annotated, header, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return annotated


@dataclass
class ActiveSessionContext:
    """Runtime state for an active lecture session."""
    session_id: str
    classroom_id: str
    pipeline: ClassroomAIPipeline
    lock: threading.Lock = field(default_factory=threading.Lock)
    stop_event: threading.Event = field(default_factory=threading.Event)
    worker_thread: Optional[threading.Thread] = None
    frame_idx: int = 0
    video_error: Optional[str] = None
    is_processing_video: bool = False
    video_writer: Optional[cv2.VideoWriter] = None
    recorded_video_path: Optional[Path] = None
    recorded_frame_size: Optional[Tuple[int, int]] = None
    preview_lock: threading.Lock = field(default_factory=threading.Lock)
    latest_result: Optional[Dict[str, Any]] = None
    latest_annotated_jpeg: Optional[bytes] = None
    annotated_history: deque = field(default_factory=lambda: deque(maxlen=300))
    video_frames_processed: int = 0
    video_total_frames: Optional[int] = None
    video_fps: float = 5.0


class SessionManager:
    """Thread-safe registry managing active lecture sessions and ML pipelines."""

    def __init__(self):
        self._lock = threading.Lock()
        self._sessions: Dict[str, ActiveSessionContext] = {}

    def get_context(self, session_id: str) -> Optional[ActiveSessionContext]:
        with self._lock:
            return self._sessions.get(session_id)

    def ensure_active_context(self, session: LectureSession, db: Session) -> ActiveSessionContext:
        """Recover in-memory pipeline for an ACTIVE DB session after a server restart."""
        ctx = self.get_context(session.id)
        if ctx:
            return ctx
        classroom = db.query(Classroom).filter(Classroom.id == session.classroom_id).first()
        if not classroom:
            raise RuntimeError(f"Classroom {session.classroom_id} not found for session {session.id}.")
        logger.info("Recovering active pipeline context for session %s after restart.", session.id)
        self.start_session(session=session, classroom=classroom, db=db)
        ctx = self.get_context(session.id)
        if not ctx:
            raise RuntimeError(f"Pipeline is not active for session {session.id}.")
        return ctx

    def start_session(
        self,
        session: LectureSession,
        classroom: Classroom,
        db: Session,
    ) -> Dict[str, Any]:
        """Initialize ML pipeline and register enrolled classroom students."""
        with self._lock:
            if session.id in self._sessions:
                return {
                    "session_id": session.id,
                    "registered_students": len(self._sessions[session.id].pipeline.attendance_engine.trackers),
                    "already_active": True,
                }

        try:
            pipeline = ClassroomAIPipeline(
                session_id=session.id,
                lecture_duration_minutes=session.duration_minutes,
            )
        except Exception as exc:
            logger.exception("Failed to initialize ClassroomAIPipeline for session %s", session.id)
            raise RuntimeError(f"Model initialization failed: {exc}") from exc

        # Load enrolled students for this classroom
        enrollments = (
            db.query(ClassroomStudent)
            .filter(ClassroomStudent.classroom_id == classroom.id)
            .all()
        )

        registered_count = 0
        consented_count = 0
        for enrollment in enrollments:
            student = db.query(Student).filter(Student.id == enrollment.student_id).first()
            if not student:
                continue
            consent_given = self._register_student_in_pipeline(pipeline, student, db)
            registered_count += 1
            if consent_given:
                consented_count += 1

        ctx = ActiveSessionContext(
            session_id=session.id,
            classroom_id=classroom.id,
            pipeline=pipeline,
        )
        with self._lock:
            self._sessions[session.id] = ctx

        logger.info(
            "Session %s initialized: %d enrolled students (%d consented).",
            session.id,
            registered_count,
            consented_count,
        )
        # Rehydrate prior persisted observations if recovering an ACTIVE session after server restart
        prior_presence = (
            db.query(PresenceObservation)
            .filter(PresenceObservation.session_id == session.id)
            .all()
        )
        for p_obs in prior_presence:
            if p_obs.student_id not in pipeline.attendance_engine.trackers:
                stu = db.query(Student).filter(Student.id == p_obs.student_id).first()
                pipeline.attendance_engine.register_student(
                    p_obs.student_id,
                    stu.roll_number if stu else "N/A",
                    stu.full_name if stu else "Unknown",
                )
            pipeline.attendance_engine.record_presence(
                p_obs.student_id,
                p_obs.timestamp,
                bool(p_obs.is_verified),
                float(p_obs.confidence or 0.0),
            )
        prior_overrides = (
            db.query(AttendanceRecord)
            .filter(
                AttendanceRecord.session_id == session.id,
                AttendanceRecord.manual_override == True,
            )
            .all()
        )
        for ov in prior_overrides:
            if ov.student_id in pipeline.attendance_engine.trackers:
                from src.attendance.attendance_engine import AttendanceStatus
                try:
                    pipeline.attendance_engine.apply_manual_override(
                        student_id=ov.student_id,
                        new_status=AttendanceStatus(ov.status),
                        teacher_id="RecoveredSession",
                        reason=ov.audit_notes or "Manual override preserved",
                    )
                except ValueError:
                    pass
        return {
            "session_id": session.id,
            "registered_students": registered_count,
            "consented_students": consented_count,
            "face_model_verified": pipeline.embedder.is_weights_verified,
        }

    def _register_student_in_pipeline(
        self,
        pipeline: ClassroomAIPipeline,
        student: Student,
        db: Session,
    ) -> bool:
        """Enroll a DB student and any stored consented embeddings into an active pipeline."""
        consent = db.query(ConsentRecord).filter(ConsentRecord.student_id == student.id).first()
        consent_given = bool(consent.consent_given) if consent else False
        alt_mode = consent.alternative_attendance_mode if consent else "MANUAL_REVIEW"

        pipeline.enroll_consented_student(
            student_id=student.id,
            roll_number=student.roll_number,
            name=student.full_name,
            reference_face_rgb=None,
            consent_given=consent_given,
            alternative_mode=alt_mode,
        )
        if consent_given:
            stored_embs = (
                db.query(StudentFaceEmbedding)
                .filter(StudentFaceEmbedding.student_id == student.id)
                .all()
            )
            profile = pipeline.face_matcher.registry.get(student.id)
            if profile:
                for emb_row in stored_embs:
                    try:
                        vec = np.array(json.loads(emb_row.embedding_json), dtype=np.float32)
                        profile.add_reference_embedding(vec)
                    except (ValueError, TypeError) as exc:
                        logger.warning("Skipping corrupt embedding %s: %s", emb_row.id, exc)
        return consent_given

    def register_student_in_active_classroom_sessions(
        self,
        classroom_id: str,
        student: Student,
        db: Session,
    ) -> None:
        """Register a newly enrolled student into any active sessions for that classroom."""
        with self._lock:
            contexts = [ctx for ctx in self._sessions.values() if ctx.classroom_id == classroom_id]
        for ctx in contexts:
            with ctx.lock:
                self._register_student_in_pipeline(ctx.pipeline, student, db)

    def sync_student_biometrics(self, student_id: str, db: Session) -> None:
        """Refresh stored embeddings & consent state across any active sessions when updated."""
        student = db.query(Student).filter(Student.id == student_id).first()
        if not student:
            return
        enrolled_classrooms = {
            row.classroom_id
            for row in db.query(ClassroomStudent).filter(ClassroomStudent.student_id == student_id).all()
        }
        with self._lock:
            contexts = [
                ctx for ctx in self._sessions.values()
                if ctx.classroom_id in enrolled_classrooms or student_id in ctx.pipeline.face_matcher.registry
            ]
        for ctx in contexts:
            with ctx.lock:
                pipe = ctx.pipeline
                # Purge cached track associations for this student so new reference takes effect cleanly
                for tid, sid in list(pipe.track_to_student.items()):
                    if sid == student_id:
                        pipe.track_to_student.pop(tid, None)
                        pipe.track_identity_confidence.pop(tid, None)
                        pipe._track_face_ema.pop(tid, None)
                pipe._recently_lost_verified = [
                    item for item in pipe._recently_lost_verified if item.get("student_id") != student_id
                ]
                self._register_student_in_pipeline(pipe, student, db)

    def process_frame(
        self,
        session_id: str,
        frame: np.ndarray,
        timestamp: float,
        db: Session,
    ) -> Dict[str, Any]:
        """Process one frame for an active session and persist verified observations."""
        session = db.query(LectureSession).filter(LectureSession.id == session_id).first()
        if not session:
            raise ValueError(f"Session not found: {session_id}")
        if session.status != "ACTIVE":
            raise RuntimeError(f"Cannot record observations: session {session_id} is {session.status}.")

        ctx = self.get_context(session_id)
        if not ctx:
            ctx = self.ensure_active_context(session, db)

        with ctx.lock:
            if ctx.stop_event.is_set():
                raise RuntimeError(f"Session {session_id} is stopping or completed.")
            ctx.frame_idx += 1
            result = ctx.pipeline.process_frame(frame, timestamp=timestamp, frame_idx=ctx.frame_idx)

            # Record annotated frame to session video (.mp4)
            annotated = _annotate_session_frame(frame, result)
            h, w = annotated.shape[:2]
            if ctx.video_writer is None and w > 0 and h > 0:
                out_path = RECORDED_SESSIONS_DIR / f"{session_id}.mp4"
                writer = cv2.VideoWriter(
                    str(out_path),
                    cv2.VideoWriter_fourcc(*"avc1"),
                    5.0,
                    (w, h),
                )
                if not writer.isOpened():
                    writer.release()
                    writer = cv2.VideoWriter(
                        str(out_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        5.0,
                        (w, h),
                    )
                if writer.isOpened():
                    ctx.video_writer = writer
                    ctx.recorded_video_path = out_path
                    ctx.recorded_frame_size = (w, h)
                else:
                    writer.release()

            if ctx.video_writer is not None and ctx.recorded_frame_size is not None:
                if (w, h) != ctx.recorded_frame_size:
                    annotated = cv2.resize(annotated, ctx.recorded_frame_size)
                ctx.video_writer.write(annotated)

            ok_jpg, encoded_jpg = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            jpg_bytes = encoded_jpg.tobytes() if ok_jpg else None
            with ctx.preview_lock:
                ctx.latest_result = result
                if jpg_bytes is not None:
                    ctx.latest_annotated_jpeg = jpg_bytes
                    ctx.annotated_history.append((int(result["frame_idx"]), jpg_bytes, result))

        sec_bin = int(timestamp)
        verified_obs = [
            obs for obs in result["observations"]
            if obs.get("student_id") and obs.get("is_verified")
        ]
        existing_presence_ids = set()
        if verified_obs:
            verified_ids = list({obs["student_id"] for obs in verified_obs})
            existing_rows = (
                db.query(PresenceObservation.student_id)
                .filter(
                    PresenceObservation.session_id == session_id,
                    PresenceObservation.time_bin_second == sec_bin,
                    PresenceObservation.student_id.in_(verified_ids),
                )
                .all()
            )
            existing_presence_ids = {row[0] for row in existing_rows}

        for obs in verified_obs:
            student_id = obs["student_id"]
            if student_id not in existing_presence_ids:
                existing_presence_ids.add(student_id)
                db.add(
                    PresenceObservation(
                        session_id=session_id,
                        student_id=student_id,
                        timestamp=timestamp,
                        time_bin_second=sec_bin,
                        is_verified=True,
                        confidence=float(obs.get("identity_confidence", 0.0)),
                    )
                )

            is_obs = bool(obs.get("is_observable", False))
            db.add(
                BehaviourObservation(
                    session_id=session_id,
                    student_id=student_id,
                    timestamp=timestamp,
                    primary_behaviour=obs.get("behaviour", "other_or_unknown") if is_obs else "other_or_unknown",
                    confidence=float(obs.get("confidence", 0.0)) if is_obs else 0.0,
                    tsm_prediction=obs.get("tsm_prediction"),
                    xgboost_prediction=obs.get("xgboost_prediction"),
                    is_observable=is_obs,
                )
            )

        db.commit()
        return result

    def process_video_source(
        self,
        session_id: str,
        source: str,
        db_factory,
        max_frames: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Process frames synchronously from a camera index, RTSP URL, or video file."""
        ctx = self.get_context(session_id)
        if not ctx:
            db = db_factory()
            try:
                session = db.query(LectureSession).filter(LectureSession.id == session_id).first()
                if not session or session.status != "ACTIVE":
                    raise RuntimeError(f"Pipeline is not active for session {session_id}.")
                ctx = self.ensure_active_context(session, db)
            finally:
                db.close()

        source_clean = str(source).strip()
        is_digit_source = source_clean.isdigit()
        if not is_digit_source and Path(source_clean).is_dir():
            ctx.video_error = (
                f"Unable to open video source: '{source_clean}' is a directory. "
                "Provide a full video file path (e.g. ...\\clips\\clip1.mp4) or camera index '0'."
            )
            raise RuntimeError(ctx.video_error)
        cap_source: Any = int(source_clean) if is_digit_source else source_clean
        cap = cv2.VideoCapture(cap_source)
        if not cap.isOpened():
            ctx.video_error = f"Unable to open video source: {source}"
            raise RuntimeError(ctx.video_error)

        is_file_source = (not source_clean.isdigit()) and (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) > 0
        src_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if is_file_source else 0
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if fps <= 0:
            fps = 25.0

        if max_frames is not None and src_total_frames > 0:
            target_total: Optional[int] = min(int(max_frames), src_total_frames)
        elif max_frames is not None:
            target_total = int(max_frames)
        elif src_total_frames > 0:
            target_total = src_total_frames
        else:
            target_total = None

        with ctx.preview_lock:
            ctx.video_error = None
            ctx.is_processing_video = True
            ctx.video_frames_processed = 0
            ctx.video_total_frames = target_total
            ctx.video_fps = float(fps)
            ctx.annotated_history.clear()

        frames_processed = 0
        start_wall = time.time()
        last_ts: Optional[float] = None

        try:
            while not ctx.stop_event.is_set():
                if max_frames is not None and frames_processed >= max_frames:
                    break
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                if is_file_source:
                    pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                    if pos_msec is not None and pos_msec >= 0:
                        timestamp = start_wall + (pos_msec / 1000.0)
                    else:
                        timestamp = start_wall + (frames_processed / fps)
                    if last_ts is not None and timestamp <= last_ts:
                        timestamp = start_wall + (frames_processed / fps)
                        if timestamp <= last_ts:
                            timestamp = last_ts + (1.0 / fps)
                else:
                    timestamp = time.time()
                    if last_ts is not None and timestamp < last_ts:
                        timestamp = last_ts

                last_ts = timestamp

                db = db_factory()
                try:
                    self.process_frame(session_id, frame, timestamp=timestamp, db=db)
                finally:
                    db.close()

                frames_processed += 1
                with ctx.preview_lock:
                    ctx.video_frames_processed = frames_processed
        finally:
            cap.release()
            with ctx.preview_lock:
                ctx.is_processing_video = False

        with ctx.preview_lock:
            latest = ctx.latest_result

        return {
            "session_id": session_id,
            "frames_processed": frames_processed,
            "latest_frame": latest,
        }

    def get_latest_frame_state(self, session_id: str) -> Dict[str, Any]:
        """Return non-blocking snapshot of latest processed frame and video progress."""
        ctx = self.get_context(session_id)
        if not ctx:
            return {
                "session_id": session_id,
                "is_processing_video": False,
                "frames_processed": 0,
                "total_frames": None,
                "video_fps": 5.0,
                "has_image": False,
                "available_frames": [],
                "latest_frame": None,
                "video_error": None,
            }
        with ctx.preview_lock:
            return {
                "session_id": session_id,
                "is_processing_video": ctx.is_processing_video,
                "frames_processed": ctx.video_frames_processed,
                "total_frames": ctx.video_total_frames,
                "video_fps": ctx.video_fps,
                "has_image": ctx.latest_annotated_jpeg is not None,
                "available_frames": [item[0] for item in ctx.annotated_history],
                "latest_frame": ctx.latest_result,
                "video_error": ctx.video_error,
            }

    def get_annotated_frame_jpeg(self, session_id: str, frame_idx: Optional[int] = None) -> Optional[bytes]:
        """Fetch latest or specific annotated JPEG bytes without blocking frame inference."""
        ctx = self.get_context(session_id)
        if not ctx:
            return None
        with ctx.preview_lock:
            if frame_idx is None:
                return ctx.latest_annotated_jpeg
            for f_idx, jpg_bytes, _ in reversed(ctx.annotated_history):
                if f_idx == frame_idx:
                    return jpg_bytes
            return None

    def get_video_frames_timeline(self, session_id: str) -> Dict[str, Any]:
        """Return cached frame telemetry timeline for in-browser annotated clip replay."""
        ctx = self.get_context(session_id)
        if not ctx:
            return {"session_id": session_id, "video_fps": 5.0, "frames": []}
        with ctx.preview_lock:
            return {
                "session_id": session_id,
                "video_fps": ctx.video_fps,
                "frames": [item[2] for item in ctx.annotated_history],
            }

    def _persist_attendance_records(
        self,
        session_id: str,
        engine,
        db: Session,
    ) -> int:
        """Persist finalized attendance records from an AttendanceEngine while preserving manual overrides."""
        persisted_count = 0
        for student_id, rec in engine.finalized_records.items():
            existing = (
                db.query(AttendanceRecord)
                .filter(
                    AttendanceRecord.session_id == session_id,
                    AttendanceRecord.student_id == student_id,
                )
                .first()
            )
            if existing:
                existing.total_lecture_minutes = rec.total_lecture_minutes
                existing.verified_presence_minutes = rec.verified_presence_minutes
                existing.uncertain_minutes = rec.uncertain_minutes
                existing.presence_percentage = rec.presence_percentage
                existing.arrival_time = rec.arrival_time
                existing.departure_time = rec.departure_time
                # Preserve any teacher manual override made during the session
                if not existing.manual_override:
                    existing.status = rec.status.value
                    existing.manual_review_required = rec.manual_review_required
                    existing.audit_notes = rec.audit_notes
            else:
                db.add(
                    AttendanceRecord(
                        session_id=session_id,
                        student_id=student_id,
                        total_lecture_minutes=rec.total_lecture_minutes,
                        verified_presence_minutes=rec.verified_presence_minutes,
                        uncertain_minutes=rec.uncertain_minutes,
                        presence_percentage=rec.presence_percentage,
                        status=rec.status.value,
                        arrival_time=rec.arrival_time,
                        departure_time=rec.departure_time,
                        manual_override=rec.manual_override,
                        manual_review_required=rec.manual_review_required,
                        audit_notes=rec.audit_notes,
                    )
                )
            persisted_count += 1
        return persisted_count

    def stop_session(self, session_id: str, db: Session) -> Dict[str, Any]:
        """Stop video processing, finalize attendance, persist records, and release resources."""
        session = db.query(LectureSession).filter(LectureSession.id == session_id).first()
        if not session:
            raise ValueError(f"Session not found: {session_id}")

        if session.status == "COMPLETED":
            return {"session_id": session_id, "status": "COMPLETED", "already_completed": True, "persisted_records": 0}

        ctx = self.get_context(session_id)
        persisted_count = 0

        if ctx:
            ctx.stop_event.set()
            if ctx.worker_thread and ctx.worker_thread.is_alive():
                ctx.worker_thread.join(timeout=5.0)

            with ctx.lock:
                engine = ctx.pipeline.attendance_engine
                summary = engine.generate_session_summary()
                persisted_count = self._persist_attendance_records(session_id, engine, db)

                if ctx.video_writer is not None:
                    ctx.video_writer.release()
                    ctx.video_writer = None

                with ctx.preview_lock:
                    ctx.annotated_history.clear()
                    ctx.latest_annotated_jpeg = None
                    ctx.latest_result = None

                ctx.pipeline.close()

            with self._lock:
                self._sessions.pop(session_id, None)
        else:
            # Reconstruct attendance from persisted observations if server restarted mid-session
            from src.attendance.attendance_engine import AttendanceEngine
            recovery_engine = AttendanceEngine(session_id, session.duration_minutes)
            enrollments = (
                db.query(ClassroomStudent)
                .filter(ClassroomStudent.classroom_id == session.classroom_id)
                .all()
            )
            for enr in enrollments:
                stu = db.query(Student).filter(Student.id == enr.student_id).first()
                if stu:
                    recovery_engine.register_student(stu.id, stu.roll_number, stu.full_name)
            for p_obs in db.query(PresenceObservation).filter(PresenceObservation.session_id == session_id).all():
                if p_obs.student_id not in recovery_engine.trackers:
                    stu = db.query(Student).filter(Student.id == p_obs.student_id).first()
                    recovery_engine.register_student(
                        p_obs.student_id,
                        stu.roll_number if stu else "N/A",
                        stu.full_name if stu else "Unknown",
                    )
                recovery_engine.record_presence(
                    p_obs.student_id,
                    p_obs.timestamp,
                    bool(p_obs.is_verified),
                    float(p_obs.confidence or 0.0),
                )
            for b_obs in db.query(BehaviourObservation).filter(BehaviourObservation.session_id == session_id).all():
                recovery_engine.record_behaviour_observation(
                    b_obs.student_id,
                    b_obs.primary_behaviour,
                    bool(b_obs.is_observable),
                )
            summary = recovery_engine.generate_session_summary()
            persisted_count = self._persist_attendance_records(session_id, recovery_engine, db)

        session.status = "COMPLETED"
        session.end_time = datetime.utcnow()
        db.commit()

        return {
            "session_id": session_id,
            "status": "COMPLETED",
            "persisted_records": persisted_count,
            "summary": summary,
        }

    def release_all_writers(self) -> None:
        """Finalize any open video writers and release ML pipelines on server shutdown."""
        with self._lock:
            contexts = list(self._sessions.values())
        for ctx in contexts:
            with ctx.lock:
                if ctx.video_writer is not None:
                    ctx.video_writer.release()
                    ctx.video_writer = None
                with ctx.preview_lock:
                    ctx.annotated_history.clear()
                    ctx.latest_annotated_jpeg = None
                    ctx.latest_result = None
                ctx.pipeline.close()


# Shared singleton instance used by FastAPI routers
session_manager = SessionManager()
