"""
ClassroomAI - Behaviour Analytics & Timeline Endpoints
"""

from typing import List, Dict, Any
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..database.connection import get_db
from ..database.models import Student, BehaviourObservation, LectureSession
from ..schemas.schemas import BehaviourTimelineResponse
from src.behaviour.timeline_analytics import StudentObservationTimeline, ETHICAL_DISCLAIMER

router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.get("/student/{student_id}/timeline", response_model=BehaviourTimelineResponse)
def get_student_timeline(student_id: str, session_id: str, db: Session = Depends(get_db)):
    student = db.query(Student).filter(Student.id == student_id).first()
    if not student:
        raise HTTPException(status_code=404, detail="Student not found.")

    observations = db.query(BehaviourObservation).filter(
        BehaviourObservation.session_id == session_id,
        BehaviourObservation.student_id == student_id
    ).order_by(BehaviourObservation.timestamp.asc()).all()

    timeline = StudentObservationTimeline(student_id, student.roll_number, session_id)

    for obs in observations:
        timeline.record_activity_sample(
            timestamp=obs.timestamp,
            activity=obs.primary_behaviour,
            confidence=obs.confidence,
            is_observable=obs.is_observable
        )

    breakdown = timeline.get_activity_breakdown()
    buckets = timeline.generate_timeline_buckets(bucket_minutes=5.0)

    observable_count = sum(1 for o in observations if o.is_observable)
    unobservable_count = len(observations) - observable_count
    valid_total_min = sum(v for k, v in breakdown.items() if k != "unobservable")
    breakdown_percentages = {
        k: round((v / valid_total_min) * 100.0, 1) if valid_total_min > 0 and k != "unobservable" else 0.0
        for k, v in breakdown.items()
    }

    return BehaviourTimelineResponse(
        student_id=student.id,
        roll_number=student.roll_number,
        student_name=student.full_name,
        breakdown_minutes=breakdown,
        breakdown_percentages=breakdown_percentages,
        timeline_buckets=buckets,
        total_observations=len(observations),
        observable_observations=observable_count,
        unobservable_observations=unobservable_count,
        model_validation_status="UNVALIDATED_SYNTHETIC_XGBOOST",
        disclaimer=ETHICAL_DISCLAIMER
    )


@router.get("/session/{session_id}/behaviour")
def get_session_behaviour_summary(session_id: str, db: Session = Depends(get_db)):
    """Aggregated real behaviour observations for a lecture session."""
    session = db.query(LectureSession).filter(LectureSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    observations = (
        db.query(BehaviourObservation)
        .filter(BehaviourObservation.session_id == session_id)
        .order_by(BehaviourObservation.timestamp.asc())
        .all()
    )

    from src.behaviour.tsm_model import BEHAVIOUR_CLASSES
    counts: Dict[str, int] = {cls_name: 0 for cls_name in BEHAVIOUR_CLASSES}
    durations_min: Dict[str, float] = {cls_name: 0.0 for cls_name in BEHAVIOUR_CLASSES}
    observable_count = 0
    unobservable_count = 0

    # Group by student to compute recorded durations from consecutive timestamps
    by_student: Dict[str, List[BehaviourObservation]] = {}
    for obs in observations:
        if obs.is_observable:
            observable_count += 1
            key = obs.primary_behaviour if obs.primary_behaviour in counts else "other_or_unknown"
            counts[key] += 1
        else:
            unobservable_count += 1
        by_student.setdefault(obs.student_id, []).append(obs)

    for stu_obs in by_student.values():
        tl = StudentObservationTimeline(stu_obs[0].student_id, "", session_id)
        for o in stu_obs:
            tl.record_activity_sample(o.timestamp, o.primary_behaviour, o.confidence, o.is_observable)
        bd = tl.get_activity_breakdown()
        for cls_name in BEHAVIOUR_CLASSES:
            durations_min[cls_name] += bd.get(cls_name, 0.0)

    distribution = [
        {
            "behaviour": cls_name,
            "count": counts[cls_name],
            "duration_minutes": round(durations_min[cls_name], 2),
            "percentage": round((counts[cls_name] / observable_count) * 100.0, 1) if observable_count > 0 else 0.0,
        }
        for cls_name in BEHAVIOUR_CLASSES
    ]

    return {
        "session_id": session_id,
        "total_observations": len(observations),
        "observable_observations": observable_count,
        "unobservable_observations": unobservable_count,
        "model_validation_status": "UNVALIDATED_SYNTHETIC_XGBOOST",
        "distribution": distribution,
        "disclaimer": ETHICAL_DISCLAIMER,
    }


@router.get("/dashboard/summary")
def get_dashboard_summary(db: Session = Depends(get_db)):
    """Teacher Dashboard Overview Metrics."""
    total_students = db.query(Student).count()
    active_sessions = db.query(LectureSession).filter(LectureSession.status == "ACTIVE").count()

    return {
        "total_students": total_students,
        "active_sessions": active_sessions,
        "system_status": "ONLINE",
        "attendance_rule": "75% Verified Physical Presence",
        "ethical_framework": "Physical presence decoupled from behavioural attentiveness",
        "supported_behaviour_classes": 8
    }
