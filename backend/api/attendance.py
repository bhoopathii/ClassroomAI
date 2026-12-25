"""
ClassroomAI - Attendance & Manual Review Endpoints
"""

import io
import csv
from typing import List
from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy.orm import Session

from ..database.connection import get_db
from ..database.models import AttendanceRecord, LectureSession, AuditLog, Student
from ..schemas.schemas import AttendanceResponse, AuditLogResponse, ManualAttendanceOverride
from ..services.session_manager import session_manager
from src.attendance.attendance_engine import AttendanceStatus

router = APIRouter(prefix="/attendance", tags=["Attendance"])

VALID_OVERRIDE_STATUSES = {"PRESENT", "BELOW_REQUIRED_ATTENDANCE"}


def _safe_csv_cell(val: object) -> object:
    if isinstance(val, str) and val and val[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{val}"
    return val


@router.get("/session/{session_id}", response_model=List[AttendanceResponse])
def get_session_attendance(session_id: str, db: Session = Depends(get_db)):
    session = db.query(LectureSession).filter(LectureSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    records = db.query(AttendanceRecord).filter(AttendanceRecord.session_id == session_id).all()
    ctx = session_manager.get_context(session_id) if session.status == "ACTIVE" else None
    live_by_student = {}
    if ctx:
        with ctx.lock:
            engine = ctx.pipeline.attendance_engine
            for s_id in list(engine.trackers.keys()):
                live_by_student[s_id] = engine.calculate_attendance(s_id, finalize=False)

    results = []
    seen_students = set()
    for r in records:
        seen_students.add(r.student_id)
        student = db.query(Student).filter(Student.id == r.student_id).first()
        live_rec = live_by_student.get(r.student_id)
        verified_min = (
            max(float(r.verified_presence_minutes or 0.0), float(live_rec.verified_presence_minutes))
            if live_rec is not None
            else r.verified_presence_minutes
        )
        uncertain_min = (
            max(float(r.uncertain_minutes or 0.0), float(live_rec.uncertain_minutes))
            if live_rec is not None
            else (r.uncertain_minutes or 0.0)
        )
        presence_pct = (
            max(float(r.presence_percentage or 0.0), float(live_rec.presence_percentage))
            if live_rec is not None
            else r.presence_percentage
        )
        results.append(
            AttendanceResponse(
                id=r.id,
                session_id=r.session_id,
                student_id=r.student_id,
                roll_number=student.roll_number if student else "N/A",
                student_name=student.full_name if student else "Unknown",
                total_lecture_minutes=r.total_lecture_minutes,
                verified_presence_minutes=verified_min,
                uncertain_minutes=uncertain_min,
                presence_percentage=presence_pct,
                status=r.status,
                arrival_time=(live_rec.arrival_time if live_rec and live_rec.arrival_time else r.arrival_time),
                departure_time=(live_rec.departure_time if live_rec and live_rec.departure_time else r.departure_time),
                manual_review_required=r.manual_review_required,
                manual_override=r.manual_override,
                audit_notes=r.audit_notes
            )
        )

    # While session is ACTIVE, include remaining live in-memory attendance calculations
    if session.status == "ACTIVE" and live_by_student:
        for s_id, live_rec in live_by_student.items():
            if s_id in seen_students:
                continue
            results.append(
                AttendanceResponse(
                    id=f"live-{s_id}",
                    session_id=session_id,
                    student_id=s_id,
                    roll_number=live_rec.roll_number,
                    student_name=live_rec.student_name,
                    total_lecture_minutes=live_rec.total_lecture_minutes,
                    verified_presence_minutes=live_rec.verified_presence_minutes,
                    uncertain_minutes=live_rec.uncertain_minutes,
                    presence_percentage=live_rec.presence_percentage,
                    status=live_rec.status.value,
                    arrival_time=live_rec.arrival_time,
                    departure_time=live_rec.departure_time,
                    manual_review_required=live_rec.manual_review_required,
                    manual_override=live_rec.manual_override,
                    audit_notes=live_rec.audit_notes,
                )
            )
    return results


@router.get("/session/{session_id}/review")
def get_manual_review_queue(session_id: str, db: Session = Depends(get_db)):
    session = db.query(LectureSession).filter(LectureSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    review_records = (
        db.query(AttendanceRecord)
        .filter(
            AttendanceRecord.session_id == session_id,
            (AttendanceRecord.manual_review_required == True)
            | (AttendanceRecord.status == "NEEDS_MANUAL_REVIEW"),
        )
        .all()
    )
    items = []
    for r in review_records:
        student = db.query(Student).filter(Student.id == r.student_id).first()
        items.append({
            "id": r.id,
            "student_id": r.student_id,
            "roll_number": student.roll_number if student else "N/A",
            "student_name": student.full_name if student else "Unknown",
            "verified_presence_minutes": r.verified_presence_minutes,
            "uncertain_minutes": r.uncertain_minutes or 0.0,
            "presence_percentage": r.presence_percentage,
            "status": r.status,
            "audit_notes": r.audit_notes,
        })

    ctx = session_manager.get_context(session_id)
    if ctx:
        with ctx.lock:
            uncertain_tracks = [dict(t) for t in ctx.pipeline.uncertain_tracks.values()]
    else:
        uncertain_tracks = []
    return {
        "session_id": session_id,
        "manual_review_records": items,
        "uncertain_tracks": uncertain_tracks,
    }


@router.post("/session/{session_id}/confirm-track")
def confirm_track_identity(
    session_id: str,
    track_id: int,
    student_id: str,
    db: Session = Depends(get_db),
):
    session = db.query(LectureSession).filter(LectureSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    if session.status != "ACTIVE":
        raise HTTPException(status_code=409, detail=f"Session is already {session.status}.")

    student = db.query(Student).filter(Student.id == student_id).first()
    if not student:
        raise HTTPException(status_code=404, detail="Student not found.")

    ctx = session_manager.get_context(session_id)
    if not ctx:
        raise HTTPException(status_code=409, detail="Pipeline is not active for this session.")

    with ctx.lock:
        confirmed = ctx.pipeline.confirm_track_identity(track_id, student_id)
    if not confirmed:
        raise HTTPException(status_code=400, detail="Student is not registered in this session's attendance engine.")

    return {"message": "Track identity confirmed", "track_id": track_id, "student_id": student_id}


@router.post("/override")
def override_attendance(
    override_in: ManualAttendanceOverride,
    session_id: str,
    teacher_name: str = "Teacher",
    db: Session = Depends(get_db)
):
    session = db.query(LectureSession).filter(LectureSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    student = db.query(Student).filter(Student.id == override_in.student_id).first()
    if not student:
        raise HTTPException(status_code=404, detail="Student not found.")

    if override_in.new_status not in VALID_OVERRIDE_STATUSES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid status '{override_in.new_status}'. Must be one of {sorted(VALID_OVERRIDE_STATUSES)}."
        )

    reason = (override_in.reason or "").strip()
    if not reason:
        raise HTTPException(status_code=400, detail="Manual override reason is required.")

    record = db.query(AttendanceRecord).filter(
        AttendanceRecord.session_id == session_id,
        AttendanceRecord.student_id == override_in.student_id
    ).first()

    if not record:
        old_status = "NONE"
        record = AttendanceRecord(
            session_id=session_id,
            student_id=override_in.student_id,
            total_lecture_minutes=session.duration_minutes,
            verified_presence_minutes=0.0,
            uncertain_minutes=0.0,
            presence_percentage=0.0,
            status=override_in.new_status,
            manual_override=True,
            manual_review_required=False,
            audit_notes=f"Manually marked by {teacher_name}: {reason}",
        )
        db.add(record)
    else:
        old_status = record.status
        record.status = override_in.new_status
        record.manual_override = True
        record.manual_review_required = False
        record.audit_notes = f"Overridden by {teacher_name}: {reason}"

    # Sync with in-memory pipeline if session is still active
    ctx = session_manager.get_context(session_id)
    if ctx:
        with ctx.lock:
            if override_in.student_id in ctx.pipeline.attendance_engine.trackers:
                ctx.pipeline.attendance_engine.apply_manual_override(
                    student_id=override_in.student_id,
                    new_status=AttendanceStatus(override_in.new_status),
                    teacher_id=teacher_name,
                    reason=reason,
                )

    # Log to audit trail
    audit_entry = AuditLog(
        session_id=session_id,
        student_id=override_in.student_id,
        previous_status=old_status,
        new_status=override_in.new_status,
        modified_by=teacher_name,
        reason=reason
    )
    db.add(audit_entry)
    db.commit()

    return {
        "message": "Attendance successfully overridden",
        "previous_status": old_status,
        "new_status": override_in.new_status,
        "audit_logged": True,
    }


@router.get("/session/{session_id}/audit", response_model=List[AuditLogResponse])
def get_session_audit_log(session_id: str, db: Session = Depends(get_db)):
    session = db.query(LectureSession).filter(LectureSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    return (
        db.query(AuditLog)
        .filter(AuditLog.session_id == session_id)
        .order_by(AuditLog.created_at.desc())
        .all()
    )


@router.get("/export/csv/{session_id}")
def export_csv(session_id: str, db: Session = Depends(get_db)):
    session = db.query(LectureSession).filter(LectureSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    records = db.query(AttendanceRecord).filter(AttendanceRecord.session_id == session_id).all()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Roll Number", "Student Name", "Total Minutes", "Verified Minutes",
        "Presence %", "Status", "Arrival", "Departure", "Manual Override", "Audit Notes"
    ])

    seen_students = set()
    for r in records:
        seen_students.add(r.student_id)
        student = db.query(Student).filter(Student.id == r.student_id).first()
        writer.writerow([
            _safe_csv_cell(student.roll_number if student else "N/A"),
            _safe_csv_cell(student.full_name if student else "Unknown"),
            r.total_lecture_minutes,
            r.verified_presence_minutes,
            r.presence_percentage,
            r.status,
            r.arrival_time or "N/A",
            r.departure_time or "N/A",
            "YES" if r.manual_override else "NO",
            _safe_csv_cell(r.audit_notes or "")
        ])

    if session.status == "ACTIVE":
        ctx = session_manager.get_context(session_id)
        if ctx:
            with ctx.lock:
                engine = ctx.pipeline.attendance_engine
                for s_id in list(engine.trackers.keys()):
                    if s_id in seen_students:
                        continue
                    live_rec = engine.calculate_attendance(s_id, finalize=False)
                    writer.writerow([
                        _safe_csv_cell(live_rec.roll_number),
                        _safe_csv_cell(live_rec.student_name),
                        live_rec.total_lecture_minutes,
                        live_rec.verified_presence_minutes,
                        live_rec.presence_percentage,
                        live_rec.status.value,
                        live_rec.arrival_time or "N/A",
                        live_rec.departure_time or "N/A",
                        "YES" if live_rec.manual_override else "NO",
                        _safe_csv_cell(live_rec.audit_notes or "")
                    ])

    csv_data = output.getvalue()
    return Response(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=attendance_{session_id}.csv"}
    )
