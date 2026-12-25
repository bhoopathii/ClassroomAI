"""
ClassroomAI - Student Management & Consent Endpoints
"""

from datetime import datetime
import io
import json
import logging
import threading
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
from PIL import Image, ImageOps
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
from ..services.session_manager import session_manager
from src.face_recognition.face_detector import FaceDetector
from src.face_recognition.arcface import ArcFaceEmbedder

logger = logging.getLogger("ClassroomAI.StudentsAPI")

DUPLICATE_ENROLLMENT_SIMILARITY_THRESHOLD = 0.72
MAX_FACE_IMAGE_BYTES = 15 * 1024 * 1024  # 15 MB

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


def _decode_uploaded_image(raw_bytes: bytes) -> Optional[np.ndarray]:
    """Decode uploaded image bytes cleanly while honoring EXIF orientation tags."""
    if not raw_bytes:
        return None
    try:
        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            oriented = ImageOps.exif_transpose(pil_img)
            rgb = np.asarray(oriented.convert("RGB"), dtype=np.uint8)
            if rgb.size > 0:
                return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        pass
    np_arr = np.frombuffer(raw_bytes, np.uint8)
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)


def _detect_and_embed_face(image: np.ndarray):
    """Run strict enrollment face detection, 5-pt alignment, quality check, and ArcFace embedding."""
    with _face_tools_lock:
        detector, embedder = _get_face_tools()
        if not embedder.is_pretrained_loaded:
            return None, embedder, "UNVERIFIED_WEIGHTS", {"message": "Pretrained ArcFace weights unavailable."}

        ext = detector.extract_enrollment_face(image)
        if not ext.get("ok"):
            return None, embedder, ext.get("status", "NO_FACE"), ext

        embedding = embedder.extract_embedding(ext["face_crop"])
        norm = float(np.linalg.norm(embedding))
        if not np.all(np.isfinite(embedding)) or norm <= 1e-6:
            return None, embedder, "INVALID_EMBEDDING", {
                "message": "Generated face embedding is invalid; please retry with another photo."
            }
        embedding = (embedding / norm).astype(np.float32)
        return embedding, embedder, "OK", ext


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
        consent_timestamp=datetime.utcnow() if s_in.consent_given else None,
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
    consent.consent_timestamp = datetime.utcnow() if consent_in.consent_given else None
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
    session_manager.sync_student_biometrics(student_id, db)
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
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(raw_bytes) > MAX_FACE_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded image exceeds 15 MB size limit.")
    image = await run_in_threadpool(_decode_uploaded_image, raw_bytes)
    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    embedding, embedder, status_code, details = await run_in_threadpool(_detect_and_embed_face, image)
    if status_code == "UNVERIFIED_WEIGHTS":
        raise HTTPException(
            status_code=503,
            detail="Pretrained ArcFace weights are not loaded; cannot enroll face embeddings.",
        )
    if status_code != "OK" or embedding is None:
        detail_msg = (details or {}).get(
            "message",
            "No genuine face detected in reference photograph. Please upload a clear frontal face photo.",
        )
        logger.warning(
            "[FaceEnroll] Rejected photo for student=%s (%s): status=%s face_count=%s quality=%s",
            student.roll_number,
            student.full_name,
            status_code,
            (details or {}).get("face_count"),
            (details or {}).get("quality"),
        )
        raise HTTPException(status_code=400, detail=detail_msg)

    # Guard against accidentally enrolling another student's photograph under a wrong student ID
    other_rows = (
        db.query(StudentFaceEmbedding, Student)
        .join(Student, Student.id == StudentFaceEmbedding.student_id)
        .filter(StudentFaceEmbedding.student_id != student_id)
        .all()
    )
    for other_emb, other_stu in other_rows:
        try:
            other_vec = np.array(json.loads(other_emb.embedding_json), dtype=np.float32)
            other_norm = float(np.linalg.norm(other_vec))
            if other_norm <= 1e-6:
                continue
            other_vec = other_vec / other_norm
            sim = float(np.dot(embedding, other_vec))
            if sim >= DUPLICATE_ENROLLMENT_SIMILARITY_THRESHOLD:
                logger.warning(
                    "[FaceEnroll] Duplicate photo rejected for %s (%s): matches %s (%s) sim=%.3f",
                    student.roll_number,
                    student.full_name,
                    other_stu.roll_number,
                    other_stu.full_name,
                    sim,
                )
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"Reference photo closely matches already enrolled student "
                        f"'{other_stu.full_name}' ({other_stu.roll_number}). "
                        "Verify you selected the right student."
                    ),
                )
        except HTTPException:
            raise
        except Exception:
            continue

    # Replace previous embeddings cleanly so re-enrollment updates to latest high-quality vector
    db.query(StudentFaceEmbedding).filter(StudentFaceEmbedding.student_id == student_id).delete()
    emb_record = StudentFaceEmbedding(
        student_id=student_id,
        embedding_json=json.dumps([round(float(x), 6) for x in embedding]),
        model_name=embedder.onnx_path.name,
    )
    db.add(emb_record)
    db.commit()

    # Sync newly enrolled / re-enrolled biometric reference into any active sessions
    session_manager.sync_student_biometrics(student_id, db)

    quality = (details or {}).get("quality", {})
    logger.info(
        "[FaceEnroll] Enrolled student=%s (%s) roll=%s model=%s det=%.3f blur=%.1f yaw=%.3f dim=%s norm=%.4f",
        student.id,
        student.full_name,
        student.roll_number,
        embedder.onnx_path.name,
        float((details or {}).get("score", 0.0)),
        float(quality.get("blur_score", 0.0)),
        float(quality.get("yaw_proxy", 0.0)),
        quality.get("min_dim"),
        float(np.linalg.norm(embedding)),
    )

    total = db.query(StudentFaceEmbedding).filter(StudentFaceEmbedding.student_id == student_id).count()
    return {
        "message": "Reference face enrolled successfully",
        "student_id": student_id,
        "embedding_dim": len(embedding),
        "model_name": embedder.onnx_path.name,
        "total_embeddings": total,
        "face_count": int((details or {}).get("face_count", 1)),
        "quality": quality,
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
