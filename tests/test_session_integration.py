"""
End-to-end integration tests for ClassroomAI backend, database, and ML pipeline.
Covers all 15 workflow scenarios without modifying existing unit tests.
"""

import sys
import unittest
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.database.connection import SessionLocal
from backend.database.models import (
    AttendanceRecord,
    AuditLog,
    BehaviourObservation,
    Classroom,
    ClassroomStudent,
    ConsentRecord,
    LectureSession,
    PresenceObservation,
    Student,
)
from backend.main import app
from backend.services.session_manager import RECORDED_SESSIONS_DIR, session_manager


class TestSessionIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_end_to_end_lecture_workflow(self):
        uid = uuid.uuid4().hex[:8]
        classroom_id = None
        session_id = None
        students = []

        try:
            # 1. Create a classroom
            res_cls = self.client.post(
                "/api/classrooms",
                json={
                    "name": f"CS101-{uid}",
                    "room_number": "A-204",
                    "camera_source": "0",
                    "total_capacity": 65,
                },
            )
            self.assertEqual(res_cls.status_code, 200)
            classroom_id = res_cls.json()["id"]

            # 2. Create & enroll students (one consented, one opted-out, one unrecorded)
            for idx, consent in enumerate([True, False, True], start=1):
                res_s = self.client.post(
                    "/api/students",
                    json={
                        "roll_number": f"INT-{uid}-{idx}",
                        "full_name": f"Integration Student {idx}",
                        "consent_given": consent,
                        "alternative_attendance_mode": "MANUAL_REVIEW",
                    },
                )
                self.assertEqual(res_s.status_code, 200)
                s_id = res_s.json()["id"]
                students.append(s_id)

                res_enr = self.client.post(
                    f"/api/classrooms/{classroom_id}/enroll",
                    json={"student_id": s_id},
                )
                self.assertEqual(res_enr.status_code, 200)

            # 3 & 4 & 5. Start lecture -> initializes pipeline & registers enrolled students
            res_start = self.client.post(
                "/api/classrooms/sessions/start",
                json={
                    "classroom_id": classroom_id,
                    "subject_title": "Computer Vision",
                    "duration_minutes": 1.0,
                },
            )
            self.assertEqual(res_start.status_code, 200)
            session_id = res_start.json()["id"]

            ctx = session_manager.get_context(session_id)
            self.assertIsNotNone(ctx)
            for s_id in students:
                self.assertIn(s_id, ctx.pipeline.attendance_engine.trackers)

            # 6. Process a video frame through API
            frame = np.full((480, 640, 3), 180, dtype=np.uint8)
            cv2.rectangle(frame, (150, 100), (260, 400), (60, 60, 60), -1)
            ok, img_bytes = cv2.imencode(".jpg", frame)
            self.assertTrue(ok)

            res_frame = self.client.post(
                f"/api/classrooms/sessions/{session_id}/process-frame?timestamp=1000.0",
                files={"file": ("frame.jpg", img_bytes.tobytes(), "image/jpeg")},
            )
            self.assertEqual(res_frame.status_code, 200)
            frame_data = res_frame.json()
            self.assertIn("observations", frame_data)

            # 8. Verify unverified/absent faces do NOT auto-assign identity
            for obs in frame_data["observations"]:
                self.assertFalse(obs["is_verified"])
                self.assertIsNone(obs["student_id"])

            # Simulate live polling BEFORE presence reaches 75% to ensure polling does not freeze final records
            res_live_poll = self.client.get(f"/api/attendance/session/{session_id}")
            self.assertEqual(res_live_poll.status_code, 200)

            # 7 & 9. Record verified presence (>= 75% for student 0, < 75% for student 1)
            # Lecture duration is 1.0 min (60s): 45s = 75% -> PRESENT; 20s = 33.3% -> BELOW_REQUIRED
            for sec in range(45):
                ctx.pipeline.attendance_engine.record_presence(
                    student_id=students[0],
                    timestamp=2000.0 + sec,
                    is_verified_identity=True,
                    confidence=0.92,
                )
            for sec in range(20):
                ctx.pipeline.attendance_engine.record_presence(
                    student_id=students[1],
                    timestamp=2000.0 + sec,
                    is_verified_identity=True,
                    confidence=0.88,
                )

            # Verify live CSV export works while session is ACTIVE
            res_csv_live = self.client.get(f"/api/attendance/export/csv/{session_id}")
            self.assertEqual(res_csv_live.status_code, 200)
            self.assertIn(f"INT-{uid}-1", res_csv_live.text)

            # 11. Manually mark student 2 PRESENT BEFORE any automatic AttendanceRecord exists
            res_manual_new = self.client.post(
                f"/api/attendance/override?session_id={session_id}&teacher_name=Prof.Smith",
                json={
                    "student_id": students[2],
                    "new_status": "PRESENT",
                    "reason": "Verified physically in front row",
                },
            )
            self.assertEqual(res_manual_new.status_code, 200)
            self.assertEqual(res_manual_new.json()["previous_status"], "NONE")

            # 14. Stop lecture -> finalizes attendance, persists to DB, marks COMPLETED, releases resources
            res_stop = self.client.post(f"/api/classrooms/sessions/{session_id}/stop")
            self.assertEqual(res_stop.status_code, 200)
            self.assertEqual(res_stop.json()["status"], "COMPLETED")
            self.assertIsNone(session_manager.get_context(session_id))

            # Verify further frame processing is blocked after COMPLETED
            res_after = self.client.post(
                f"/api/classrooms/sessions/{session_id}/process-frame?timestamp=3000.0",
                files={"file": ("frame.jpg", img_bytes.tobytes(), "image/jpeg")},
            )
            self.assertEqual(res_after.status_code, 409)

            # 10 & 15. Verify DB persistence, 75% rule, and no duplicate AttendanceRecords
            res_att = self.client.get(f"/api/attendance/session/{session_id}")
            self.assertEqual(res_att.status_code, 200)
            records = {r["student_id"]: r for r in res_att.json()}
            self.assertEqual(len(records), 3)
            self.assertEqual(records[students[0]]["status"], "PRESENT")
            self.assertEqual(records[students[0]]["presence_percentage"], 75.0)
            self.assertEqual(records[students[1]]["status"], "BELOW_REQUIRED_ATTENDANCE")
            self.assertEqual(records[students[2]]["status"], "PRESENT")
            self.assertTrue(records[students[2]]["manual_override"])

            db = SessionLocal()
            try:
                count_stu0 = (
                    db.query(AttendanceRecord)
                    .filter(
                        AttendanceRecord.session_id == session_id,
                        AttendanceRecord.student_id == students[0],
                    )
                    .count()
                )
                self.assertEqual(count_stu0, 1)
            finally:
                db.close()

            # 12 & 13. Manually change student 1 status & verify audit log
            res_override = self.client.post(
                f"/api/attendance/override?session_id={session_id}&teacher_name=Prof.Smith",
                json={
                    "student_id": students[1],
                    "new_status": "PRESENT",
                    "reason": "Opted out of biometrics; verified by roll call",
                },
            )
            self.assertEqual(res_override.status_code, 200)
            self.assertEqual(res_override.json()["previous_status"], "BELOW_REQUIRED_ATTENDANCE")

            res_audit = self.client.get(f"/api/attendance/session/{session_id}/audit")
            self.assertEqual(res_audit.status_code, 200)
            audit_entries = res_audit.json()
            self.assertEqual(len(audit_entries), 2)
            self.assertEqual(audit_entries[0]["modified_by"], "Prof.Smith")

            # Validation checks: empty reason, invalid status, invalid session
            res_bad_reason = self.client.post(
                f"/api/attendance/override?session_id={session_id}",
                json={"student_id": students[0], "new_status": "PRESENT", "reason": "   "},
            )
            self.assertEqual(res_bad_reason.status_code, 400)

            res_bad_status = self.client.post(
                f"/api/attendance/override?session_id={session_id}",
                json={"student_id": students[0], "new_status": "INVALID", "reason": "Test"},
            )
            self.assertEqual(res_bad_status.status_code, 400)
        finally:
            if session_id and session_manager.get_context(session_id):
                db_stop = SessionLocal()
                try:
                    session_manager.stop_session(session_id, db_stop)
                finally:
                    db_stop.close()
            if session_id:
                vid_path = RECORDED_SESSIONS_DIR / f"{session_id}.mp4"
                if vid_path.exists():
                    vid_path.unlink()
            db_clean = SessionLocal()
            try:
                if session_id:
                    db_clean.query(AuditLog).filter(AuditLog.session_id == session_id).delete()
                    db_clean.query(AttendanceRecord).filter(AttendanceRecord.session_id == session_id).delete()
                    db_clean.query(PresenceObservation).filter(PresenceObservation.session_id == session_id).delete()
                    db_clean.query(BehaviourObservation).filter(BehaviourObservation.session_id == session_id).delete()
                    db_clean.query(LectureSession).filter(LectureSession.id == session_id).delete()
                if classroom_id:
                    db_clean.query(ClassroomStudent).filter(ClassroomStudent.classroom_id == classroom_id).delete()
                    db_clean.query(Classroom).filter(Classroom.id == classroom_id).delete()
                for s_id in students:
                    db_clean.query(ConsentRecord).filter(ConsentRecord.student_id == s_id).delete()
                    db_clean.query(Student).filter(Student.id == s_id).delete()
                db_clean.commit()
            finally:
                db_clean.close()


if __name__ == "__main__":
    unittest.main()
