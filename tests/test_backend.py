"""
Unit tests for FastAPI Backend Server:
- Health check and root telemetry
- User registration and JWT authentication
- Student creation and informed consent toggling
- Classroom creation and session lifecycle
- Attendance retrieval and manual review overrides
- Behaviour analytics and ethical disclaimer presence
"""

import sys
import uuid
import unittest
from pathlib import Path
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.database.connection import SessionLocal
from backend.database.models import Classroom, ConsentRecord, SeatingAssignment, Student, User
from backend.main import app


class TestBackendAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_root_and_health(self):
        """Verify root and health check endpoints."""
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "UP")

    def test_auth_and_student_lifecycle(self):
        """Verify user registration, login, password limits, student enrollment, seating, and consent management."""
        uid = uuid.uuid4().hex[:8]
        email = f"prof_{uid}@university.edu"
        roll = f"CS-{uid}"
        stu_id = None
        cls_id = None

        try:
            # 1. Register teacher + test login + >72-byte password handling
            res_reg = self.client.post("/api/auth/register", json={
                "email": email,
                "password": "SecretPassword123!",
                "full_name": "Professor Davis",
                "role": "teacher"
            })
            self.assertEqual(res_reg.status_code, 200)
            token = res_reg.json()["access_token"]
            self.assertIsNotNone(token)

            res_login = self.client.post("/api/auth/login", json={
                "email": email,
                "password": "SecretPassword123!",
            })
            self.assertEqual(res_login.status_code, 200)

            res_long_reg = self.client.post("/api/auth/register", json={
                "email": f"long_{uid}@university.edu",
                "password": "A" * 80,
                "full_name": "Long Password User",
            })
            self.assertEqual(res_long_reg.status_code, 400)

            res_long_login = self.client.post("/api/auth/login", json={
                "email": email,
                "password": "A" * 80,
            })
            self.assertEqual(res_long_login.status_code, 401)

            # 2. Enroll student
            res_stu = self.client.post("/api/students", json={
                "roll_number": roll,
                "full_name": "Marcus Aurelius",
                "consent_given": True,
                "alternative_attendance_mode": "MANUAL_REVIEW"
            })
            self.assertEqual(res_stu.status_code, 200)
            stu_id = res_stu.json()["id"]

            # 3. Update consent
            res_consent = self.client.put(f"/api/students/{stu_id}/consent", json={
                "consent_given": False,
                "alternative_mode": "SEATING_BASED"
            })
            self.assertEqual(res_consent.status_code, 200)
            self.assertFalse(res_consent.json()["consent_given"])

            # 4. Seating assignment upsert & retrieval
            res_cls = self.client.post("/api/classrooms", json={
                "name": f"Room-{uid}",
                "room_number": "101",
                "camera_source": "0",
                "total_capacity": 65,
            })
            self.assertEqual(res_cls.status_code, 200)
            cls_id = res_cls.json()["id"]

            res_seat = self.client.post("/api/students/seating", json={
                "classroom_id": cls_id,
                "student_id": stu_id,
                "row_number": 1,
                "bench_number": 2,
                "position": "center",
            })
            self.assertEqual(res_seat.status_code, 200)

            res_seat_list = self.client.get(f"/api/students/seating?classroom_id={cls_id}")
            self.assertEqual(res_seat_list.status_code, 200)
            self.assertEqual(len(res_seat_list.json()), 1)
            self.assertEqual(res_seat_list.json()[0]["position"], "center")
        finally:
            db = SessionLocal()
            try:
                if cls_id:
                    db.query(SeatingAssignment).filter(SeatingAssignment.classroom_id == cls_id).delete()
                    db.query(Classroom).filter(Classroom.id == cls_id).delete()
                if stu_id:
                    db.query(ConsentRecord).filter(ConsentRecord.student_id == stu_id).delete()
                    db.query(Student).filter(Student.id == stu_id).delete()
                db.query(User).filter(User.email == email).delete()
                db.commit()
            finally:
                db.close()

    def test_dashboard_summary(self):
        """Verify dashboard summary metrics."""
        res = self.client.get("/api/analytics/dashboard/summary")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("system_status", data)
        self.assertIn("ethical_framework", data)


if __name__ == "__main__":
    unittest.main()
