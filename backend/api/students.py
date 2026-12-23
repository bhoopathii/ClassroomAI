"""
ClassroomAI - Student Management & Consent Endpoints
"""

import json
import threading
from typing import List, Optional
import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from ..database.connection import get_db
from ..database.models import (
    Classroom,
    ClassroomStudent,
    ConsentRecord,
    SeatingAssignment,
    Student,
    StudentFaceEmbedding,
)
from ..schemas.schemas import StudentCreate, StudentResponse, ConsentUpdate, SeatingAssignmentCreate
from src.face_recognition.face_detector import FaceDetector
from src.face_recognition.arcface import ArcFaceEmbedder

router = APIRouter(prefix="/students", tags=["Students"])

_face_detector = None
_arcface_embedder = None
_face_tools_lock = threading.Lock()


def _get_face_tools():
    global _face_detector, _arcface_embedder
    if _face_detector is None:
        _face_detector = FaceDetector()
    if _arcface_embedder is None:
        _arcface_embedder = ArcFaceEmbedder()
    return _face_detector, _arcface_embedder


def _detect_and_embed_face(image: np.ndarray):
    """Run MediaPipe face detection and ArcFace embedding under a lock."""
    with _face_tools_lock:
        detector, embedder = _get_face_tools()
        if not embedder.is_pretrained_loaded:
            return None, embedder, "UNVERIFIED_WEIGHTS"
        face_res = detector.detect_face_in_crop(image)
        if face_res is None or face_res.get("is_fallback", False):
            return None, embedder, "NO_FACE"
        embedding = embedder.extract_embedding(face_res["face_crop"])
        return embedding, embedder, "OK"


@router.get("", response_model=List[StudentResponse])
def list_students(db: Session = Depends(get_db)):
    students = db.query(Student).all()
    results = []
    for s in students:
        consent = s.consent
        has_emb = db.query(StudentFaceEmbedding).filter(StudentFaceEmbedding.student_id == s.id).first() is not None
        results.append(
            StudentResponse(
                id=s.id,
                roll_number=s.roll_number,
                full_name=s.full_name,
                email=s.email,
                consent_given=consent.consent_given if consent else False,
                alternative_attendance_mode=consent.alternative_attendance_mode if consent else "MANUAL_REVIEW",
                face_enrolled=has_emb,
                created_at=s.created_at
            )
        )
    return results


@router.post("", response_model=StudentResponse)
def create_student(s_in: StudentCreate, db: Session = Depends(get_db)):
    existing = db.query(Student).filter(Student.roll_number == s_in.roll_number).first()
    if existing:
        raise HTTPException(status_code=400, detail="Student with this roll number already exists.")

    student = Student(
        roll_number=s_in.roll_number,
        full_name=s_in.full_name,
        email=s_in.email
    )
    db.add(student)
    db.flush()

    consent = ConsentRecord(
        student_id=student.id,
        consent_given=s_in.consent_given,
        alternative_attendance_mode=s_in.alternative_attendance_mode
    )
    db.add(consent)
    db.commit()
    db.refresh(student)

    return StudentResponse(
        id=student.id,
        roll_number=student.roll_number,
        full_name=student.full_name,
        email=student.email,
        consent_given=s_in.consent_given,
        alternative_attendance_mode=s_in.alternative_attendance_mode,
        created_at=student.created_at
    )


@router.put("/{student_id}/consent")
def update_consent(student_id: str, consent_in: ConsentUpdate, db: Session = Depends(get_db)):
    consent = db.query(ConsentRecord).filter(ConsentRecord.student_id == student_id).first()
    if not consent:
        raise HTTPException(status_code=404, detail="Student consent record not found.")

    consent.consent_given = consent_in.consent_given
    if consent_in.alternative_mode:
        consent.alternative_attendance_mode = consent_in.alternative_mode

    purged = 0
    if not consent_in.consent_given:
        purged = (
            db.query(StudentFaceEmbedding)
            .filter(StudentFaceEmbedding.student_id == student_id)
            .delete()
        )

    db.commit()
    return {
        "message": "Consent updated successfully",
        "consent_given": consent.consent_given,
        "purged_embeddings": purged,
    }


@router.post("/{student_id}/face-enroll")
async def enroll_student_face(
    student_id: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    student = db.query(Student).filter(Student.id == student_id).first()
    if not student:
        raise HTTPException(status_code=404, detail="Student not found.")

    consent = db.query(ConsentRecord).filter(ConsentRecord.student_id == student_id).first()
    if not consent or not consent.consent_given:
        raise HTTPException(
            status_code=403,
            detail="Biometric face enrollment rejected: informed consent has not been granted.",
        )

    raw_bytes = await file.read()
    np_arr = np.frombuffer(raw_bytes, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    embedding, embedder, status_code = await run_in_threadpool(_detect_and_embed_face, image)
    if status_code == "UNVERIFIED_WEIGHTS":
        raise HTTPException(
            status_code=503,
            detail="Pretrained ArcFace weights are not loaded; cannot enroll face embeddings.",
        )
    if status_code == "NO_FACE" or embedding is None:
        raise HTTPException(
            status_code=400,
            detail="No genuine face detected in reference photograph. Please upload a clear frontal face photo.",
        )
    # Replace previous embeddings so averaged centroid stays aligned with current detector
    db.query(StudentFaceEmbedding).filter(StudentFaceEmbedding.student_id == student_id).delete()
    emb_record = StudentFaceEmbedding(
        student_id=student_id,
        embedding_json=json.dumps([round(float(x), 6) for x in embedding]),
        model_name=embedder.onnx_path.name,
    )
    db.add(emb_record)
    db.commit()

    total = db.query(StudentFaceEmbedding).filter(StudentFaceEmbedding.student_id == student_id).count()
    return {
        "message": "Reference face enrolled successfully",
        "student_id": student_id,
        "embedding_dim": len(embedding),
        "model_name": embedder.onnx_path.name,
        "total_embeddings": total,
    }


@router.get("/seating")
def list_seating(classroom_id: Optional[str] = None, db: Session = Depends(get_db)):
    query = db.query(SeatingAssignment)
    if classroom_id:
        query = query.filter(SeatingAssignment.classroom_id == classroom_id)
    assignments = query.all()
    return [
        {
            "id": a.id,
            "classroom_id": a.classroom_id,
            "student_id": a.student_id,
            "row_number": a.row_number,
            "bench_number": a.bench_number,
            "position": a.position,
        }
        for a in assignments
    ]


@router.post("/seating")
def assign_seating(seat_in: SeatingAssignmentCreate, db: Session = Depends(get_db)):
    student = db.query(Student).filter(Student.id == seat_in.student_id).first()
    if not student:
        raise HTTPException(status_code=404, detail="Student not found.")

    classroom_id = seat_in.classroom_id
    if not classroom_id:
        enrollment = (
            db.query(ClassroomStudent)
            .filter(ClassroomStudent.student_id == seat_in.student_id)
            .first()
        )
        if enrollment:
            classroom_id = enrollment.classroom_id
        else:
            first_cls = db.query(Classroom).first()
            classroom_id = first_cls.id if first_cls else None

    if not classroom_id:
        raise HTTPException(status_code=400, detail="classroom_id is required to assign seating.")

    classroom = db.query(Classroom).filter(Classroom.id == classroom_id).first()
    if not classroom:
        raise HTTPException(status_code=404, detail="Classroom not found.")

    if seat_in.row_number < 1 or seat_in.bench_number < 1:
        raise HTTPException(status_code=400, detail="row_number and bench_number must be >= 1.")

    pos = (seat_in.position or "left").strip().lower()
    if pos not in {"left", "center", "right"}:
        raise HTTPException(status_code=400, detail="position must be 'left', 'center', or 'right'.")

    # Replace previous assignment for either this student or this seat slot in the classroom
    db.query(SeatingAssignment).filter(
        SeatingAssignment.classroom_id == classroom_id,
        SeatingAssignment.student_id == seat_in.student_id,
    ).delete()
    db.query(SeatingAssignment).filter(
        SeatingAssignment.classroom_id == classroom_id,
        SeatingAssignment.row_number == seat_in.row_number,
        SeatingAssignment.bench_number == seat_in.bench_number,
        SeatingAssignment.position == pos,
    ).delete()

    seat = SeatingAssignment(
        classroom_id=classroom_id,
        student_id=seat_in.student_id,
        row_number=seat_in.row_number,
        bench_number=seat_in.bench_number,
        position=pos,
    )
    db.add(seat)
    db.commit()
    return {"message": "Seating assigned successfully", "classroom_id": classroom_id}
