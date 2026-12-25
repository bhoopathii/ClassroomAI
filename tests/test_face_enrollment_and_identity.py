"""
End-to-end validation suite for ClassroomAI face enrollment validation,
ArcFace recognition, anti-hijacking track re-verification, multi-student tracking,
UNKNOWN rejection, and recognition diagnostics logging.
"""

import io
import json
import sys
import unittest
import uuid
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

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
    StudentFaceEmbedding,
)
from backend.main import app
from backend.services.session_manager import RECORDED_SESSIONS_DIR, session_manager
from src.classroom_pipeline import ClassroomAIPipeline
from src.face_recognition.face_detector import FaceDetector


def _extract_distinct_real_portraits(count: int = 5) -> List[np.ndarray]:
    """
    Extract distinct real person portrait crops (person torso + head) from repository
    classroom clips / assets so YOLO + SCRFD + ArcFace execute cleanly without mocks.
    """
    detector = FaceDetector()
    portraits: List[np.ndarray] = []

    clip_path = PROJECT_ROOT / "clips" / "clip1.mp4"
    if clip_path.exists():
        cap = cv2.VideoCapture(str(clip_path))
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None:
            fh, fw = frame.shape[:2]
            faces = detector.detect_faces_in_frame(frame)
            for fdet in faces:
                fx, fy, bw, bh = fdet["box"]
                if min(bw, bh) < 22 or fdet["score"] < 0.55:
                    continue
                # Extract upper-body + face region and upscale cleanly to portrait size
                x1 = max(0, fx - int(bw * 1.4))
                y1 = max(0, fy - int(bh * 1.0))
                x2 = min(fw, fx + bw + int(bw * 1.4))
                y2 = min(fh, fy + bh + int(bh * 3.2))
                raw_crop = frame[y1:y2, x1:x2]
                if raw_crop.size == 0:
                    continue
                up = cv2.resize(raw_crop, (0, 0), fx=2.6, fy=2.6, interpolation=cv2.INTER_CUBIC)
                ext = detector.extract_enrollment_face(up)
                if ext.get("ok"):
                    portraits.append(up)
                if len(portraits) >= count:
                    break
    return portraits


def _encode_jpeg(bgr: np.ndarray, exif_orientation: int = 1) -> bytes:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    buf = io.BytesIO()
    if exif_orientation != 1:
        exif = img.getexif()
        exif[274] = exif_orientation  # 0x0112 Orientation tag
        img.save(buf, format="JPEG", quality=95, exif=exif.tobytes())
    else:
        img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _compose_scene(panels: List[np.ndarray], width: int = 1280, height: int = 720) -> np.ndarray:
    """Place 1..4 real student portraits cleanly spaced on a bright classroom canvas."""
    canvas = np.full((height, width, 3), 235, dtype=np.uint8)
    n = len(panels)
    if n == 0:
        return canvas
    slot_w = width // max(1, n)
    for idx, panel in enumerate(panels):
        ph, pw = panel.shape[:2]
        scale = min((slot_w * 0.80) / max(1, pw), (height * 0.82) / max(1, ph))
        nw = max(40, int(pw * scale))
        nh = max(40, int(ph * scale))
        resized = cv2.resize(panel, (nw, nh), interpolation=cv2.INTER_LINEAR)
        cx = idx * slot_w + slot_w // 2
        x1 = max(0, cx - nw // 2)
        y1 = max(0, height - nh - 20)
        canvas[y1:y1 + nh, x1:x1 + nw] = resized
    return canvas


class TestFaceEnrollmentAndIdentity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.portraits = _extract_distinct_real_portraits(count=5)
        if len(cls.portraits) < 5:
            raise RuntimeError(f"Expected >=5 real face portraits from clip1.mp4, found {len(cls.portraits)}")

    def test_enrollment_validation_and_live_session_sync(self):
        """
        Verify enrollment photo checks:
        - Rejects no-face blank image
        - Rejects blurry image
        - Rejects ambiguous multi-face image
        - Honors EXIF rotated photo
        - Rejects duplicate photo matching another student
        - Allows re-enrollment & syncs active session pipelines
        """
        uid = uuid.uuid4().hex[:8]
        created_students: List[str] = []
        classroom_id = None
        session_id = None

        try:
            res_cls = self.client.post(
                "/api/classrooms",
                json={"name": f"FaceVal-{uid}", "room_number": "Lab-1", "camera_source": "0", "total_capacity": 20},
            )
            self.assertEqual(res_cls.status_code, 200)
            classroom_id = res_cls.json()["id"]

            for i in range(1, 3):
                rs = self.client.post(
                    "/api/students",
                    json={
                        "roll_number": f"FV-{uid}-{i}",
                        "full_name": f"FaceVal Student {i}",
                        "consent_given": True,
                        "alternative_attendance_mode": "MANUAL_REVIEW",
                    },
                )
                self.assertEqual(rs.status_code, 200)
                sid = rs.json()["id"]
                created_students.append(sid)
                self.client.post(f"/api/classrooms/{classroom_id}/enroll", json={"student_id": sid})

            s1, s2 = created_students

            # 1. Blank image rejected cleanly
            blank = np.full((320, 320, 3), 180, dtype=np.uint8)
            r_blank = self.client.post(
                f"/api/students/{s1}/face-enroll",
                files={"file": ("blank.jpg", _encode_jpeg(blank), "image/jpeg")},
            )
            self.assertEqual(r_blank.status_code, 400)

            # 2. Blurry image rejected cleanly
            blurred = cv2.GaussianBlur(self.portraits[0], (41, 41), 15.0)
            r_blur = self.client.post(
                f"/api/students/{s1}/face-enroll",
                files={"file": ("blur.jpg", _encode_jpeg(blurred), "image/jpeg")},
            )
            self.assertEqual(r_blur.status_code, 400)

            # 3. Ambiguous multi-face photo rejected cleanly
            two_face_img = _compose_scene([self.portraits[0], self.portraits[1]], width=800, height=500)
            r_multi = self.client.post(
                f"/api/students/{s1}/face-enroll",
                files={"file": ("group.jpg", _encode_jpeg(two_face_img), "image/jpeg")},
            )
            self.assertEqual(r_multi.status_code, 400)
            self.assertIn("faces detected", r_multi.json()["detail"].lower())

            # 4. EXIF Orientation=6 rotated portrait accepted upright
            rotated_cw = cv2.rotate(self.portraits[0], cv2.ROTATE_90_COUNTERCLOCKWISE)
            r_exif = self.client.post(
                f"/api/students/{s1}/face-enroll",
                files={"file": ("exif_portrait.jpg", _encode_jpeg(rotated_cw, exif_orientation=6), "image/jpeg")},
            )
            self.assertEqual(r_exif.status_code, 200, r_exif.text)
            self.assertEqual(r_exif.json()["embedding_dim"], 512)
            self.assertEqual(r_exif.json()["total_embeddings"], 1)

            # 5. Enrolling the exact same person's photo for s2 is blocked as duplicate
            r_dup = self.client.post(
                f"/api/students/{s2}/face-enroll",
                files={"file": ("dup.jpg", _encode_jpeg(self.portraits[0]), "image/jpeg")},
            )
            self.assertEqual(r_dup.status_code, 409)

            # 6. Start active session, then re-enroll s2 cleanly -> live session syncs immediately
            r_start = self.client.post(
                "/api/classrooms/sessions/start",
                json={"classroom_id": classroom_id, "subject_title": "Biometric Sync Check", "duration_minutes": 10.0},
            )
            self.assertEqual(r_start.status_code, 200)
            session_id = r_start.json()["id"]

            ctx = session_manager.get_context(session_id)
            self.assertIsNotNone(ctx)
            self.assertIsNone(ctx.pipeline.face_matcher.registry[s2].average_embedding)

            r_s2 = self.client.post(
                f"/api/students/{s2}/face-enroll",
                files={"file": ("s2.jpg", _encode_jpeg(self.portraits[1]), "image/jpeg")},
            )
            self.assertEqual(r_s2.status_code, 200, r_s2.text)
            self.assertIsNotNone(ctx.pipeline.face_matcher.registry[s2].average_embedding)

            # Re-enroll s1 with same student's clean upright portrait -> updates embedding, total stays 1
            r_re = self.client.post(
                f"/api/students/{s1}/face-enroll",
                files={"file": ("s1_clean.jpg", _encode_jpeg(self.portraits[0]), "image/jpeg")},
            )
            self.assertEqual(r_re.status_code, 200)
            self.assertEqual(r_re.json()["total_embeddings"], 1)

            self.client.post(f"/api/classrooms/sessions/{session_id}/stop")
        finally:
            if session_id and session_manager.get_context(session_id):
                try:
                    db_stop = SessionLocal()
                    session_manager.stop_session(session_id, db_stop)
                    db_stop.close()
                except Exception:
                    pass
            db = SessionLocal()
            try:
                if session_id:
                    db.query(AuditLog).filter(AuditLog.session_id == session_id).delete()
                    db.query(AttendanceRecord).filter(AttendanceRecord.session_id == session_id).delete()
                    db.query(PresenceObservation).filter(PresenceObservation.session_id == session_id).delete()
                    db.query(BehaviourObservation).filter(BehaviourObservation.session_id == session_id).delete()
                    db.query(LectureSession).filter(LectureSession.id == session_id).delete()
                    vid = RECORDED_SESSIONS_DIR / f"{session_id}.mp4"
                    if vid.exists():
                        vid.unlink()
                if classroom_id:
                    db.query(ClassroomStudent).filter(ClassroomStudent.classroom_id == classroom_id).delete()
                    db.query(Classroom).filter(Classroom.id == classroom_id).delete()
                for sid in created_students:
                    db.query(StudentFaceEmbedding).filter(StudentFaceEmbedding.student_id == sid).delete()
                    db.query(ConsentRecord).filter(ConsentRecord.student_id == sid).delete()
                    db.query(Student).filter(Student.id == sid).delete()
                db.commit()
            finally:
                db.close()

    def test_four_students_scenarios_and_anti_hijack(self):
        """
        Validate all 6 live scenarios using 4 enrolled students + 1 unknown person:
        1) Individual recognition for all 4 students
        2) Entering frame separately / ByteTrack ID reuse handoff without wrong-name transfer
        3) Two students simultaneously
        4) All four students simultaneously
        5) Head turning / partial frame after verification stays stable
        6) Unknown unregistered person stays UNKNOWN + [FaceDiag] logs emitted
        """
        detector = FaceDetector()
        pipe = ClassroomAIPipeline(session_id="FOUR_STUDENT_VAL", lecture_duration_minutes=60.0)
        try:
            student_specs: List[Tuple[str, str, str]] = [
                ("STU_1", "R-01", "Student One"),
                ("STU_2", "R-02", "Student Two"),
                ("STU_3", "R-03", "Student Three"),
                ("STU_4", "R-04", "Student Four"),
            ]
            for idx, (sid, roll, name) in enumerate(student_specs):
                ext = detector.extract_enrollment_face(self.portraits[idx])
                self.assertTrue(ext["ok"], f"Enrollment failed for {name}: {ext}")
                pipe.enroll_consented_student(sid, roll, name, reference_face_rgb=ext["face_crop"], consent_given=True)

            # 1 & 2. Each of the 4 students verified individually in a fresh tracker state + diagnostic logs
            for idx, (sid, _roll, name) in enumerate(student_specs):
                pipe.tracker.reset()
                pipe.track_to_student.clear()
                pipe.track_identity_confidence.clear()
                pipe._track_face_ema.clear()
                pipe._track_candidate_streak.clear()
                pipe._track_last_recog_step.clear()
                pipe._track_last_recheck_step.clear()
                pipe._track_mismatch_streak.clear()
                pipe._recently_lost_verified.clear()

                scene = _compose_scene([self.portraits[idx]], width=640, height=480)
                with self.assertLogs("ClassroomAI.Pipeline", level="INFO") as cm:
                    res = None
                    for step_i in range(3):
                        res = pipe.process_frame(scene, timestamp=100.0 + step_i * 0.2, frame_idx=step_i + 1)
                self.assertTrue(any("[FaceDiag]" in m for m in cm.output))
                verified_names = [o["student_name"] for o in res["observations"] if o["is_verified"]]
                self.assertEqual(verified_names, [name], f"Expected {[name]} individually, got {res['observations']}")

            # 3. Track ID reuse / swap protection: Student One verified in center box, then Student Two
            # steps into the exact same center coordinates (retaining Track ID). System must NOT stick to Student One.
            pipe.tracker.reset()
            pipe.track_to_student.clear()
            pipe.track_identity_confidence.clear()
            pipe._track_face_ema.clear()
            pipe._track_candidate_streak.clear()
            pipe._track_last_recog_step.clear()
            pipe._track_last_recheck_step.clear()
            pipe._track_mismatch_streak.clear()
            pipe._recently_lost_verified.clear()

            s1_center = _compose_scene([self.portraits[0]], width=640, height=480)
            s2_center = _compose_scene([self.portraits[1]], width=640, height=480)
            for i in range(2):
                r1 = pipe.process_frame(s1_center, timestamp=200.0 + i * 0.2, frame_idx=i + 1)
            self.assertEqual([o["student_name"] for o in r1["observations"] if o["is_verified"]], ["Student One"])

            s2_seen = False
            s1_stuck_after_clear = False
            for j in range(6):
                r2 = pipe.process_frame(s2_center, timestamp=201.0 + j * 0.2, frame_idx=10 + j)
                ver = [o["student_name"] for o in r2["observations"] if o["is_verified"]]
                if "Student Two" in ver:
                    s2_seen = True
                    break
                # After >=4 frames of Student Two centered, Student One must definitely have been revoked
                if j >= 4 and "Student One" in ver:
                    s1_stuck_after_clear = True
            self.assertFalse(s1_stuck_after_clear, "Track identity remained hijacked on Student One")
            self.assertTrue(s2_seen, "Track re-verification did not transition cleanly to Student Two")

            # 4. Two students simultaneously visible
            pipe.tracker.reset()
            pipe.track_to_student.clear()
            pipe._track_face_ema.clear()
            pipe._track_candidate_streak.clear()
            pipe._track_last_recheck_step.clear()
            pipe._track_mismatch_streak.clear()
            two_scene = _compose_scene([self.portraits[0], self.portraits[2]], width=1280, height=720)
            for i in range(3):
                r_two = pipe.process_frame(two_scene, timestamp=300.0 + i * 0.2, frame_idx=20 + i)
            names_two = {o["student_name"] for o in r_two["observations"] if o["is_verified"]}
            self.assertEqual(names_two, {"Student One", "Student Three"})

            # 5. All four students visible simultaneously
            pipe.tracker.reset()
            pipe.track_to_student.clear()
            pipe._track_face_ema.clear()
            pipe._track_candidate_streak.clear()
            pipe._track_last_recheck_step.clear()
            pipe._track_mismatch_streak.clear()
            four_scene = _compose_scene(self.portraits[:4], width=1440, height=540)
            for i in range(3):
                r_four = pipe.process_frame(four_scene, timestamp=400.0 + i * 0.2, frame_idx=30 + i)
            names_four = [o["student_name"] for o in r_four["observations"] if o["is_verified"]]
            self.assertEqual(
                set(names_four),
                {"Student One", "Student Two", "Student Three", "Student Four"},
                f"Expected all 4 students verified simultaneously, got {r_four['observations']}",
            )
            self.assertEqual(len(names_four), 4)

            # 6. Head turned / obscured frame after verification preserves track stability (still verified)
            blurred_low = cv2.GaussianBlur(four_scene, (25, 25), 9.0)
            r_turn = pipe.process_frame(blurred_low, timestamp=401.0, frame_idx=34)
            names_turn = {o["student_name"] for o in r_turn["observations"] if o["is_verified"]}
            self.assertGreaterEqual(len(names_turn), 1, "Verified track stability dropped unexpectedly on soft/turned frame")

            # 7. Unregistered 5th student stays UNKNOWN across frames (never forced to closest match)
            pipe.tracker.reset()
            pipe.track_to_student.clear()
            pipe._track_face_ema.clear()
            pipe._track_candidate_streak.clear()
            pipe._track_last_recheck_step.clear()
            pipe._track_mismatch_streak.clear()
            stranger_scene = _compose_scene([self.portraits[4]], width=640, height=480)
            for i in range(3):
                r_str = pipe.process_frame(stranger_scene, timestamp=500.0 + i * 0.2, frame_idx=40 + i)
                for obs in r_str["observations"]:
                    self.assertFalse(obs["is_verified"], f"Unregistered person misidentified: {obs}")

            # 8. Unregistered 5th student stepping into an already-verified track revokes old identity back to UNKNOWN
            pipe.tracker.reset()
            pipe.track_to_student.clear()
            pipe._track_face_ema.clear()
            pipe._track_candidate_streak.clear()
            pipe._track_last_recheck_step.clear()
            pipe._track_mismatch_streak.clear()
            for i in range(2):
                r_enr = pipe.process_frame(s1_center, timestamp=600.0 + i * 0.2, frame_idx=50 + i)
            self.assertEqual([o["student_name"] for o in r_enr["observations"] if o["is_verified"]], ["Student One"])
            revoked_to_unknown = False
            for j in range(10):
                r_rev = pipe.process_frame(stranger_scene, timestamp=601.0 + j * 0.2, frame_idx=60 + j)
                ver_names = [o["student_name"] for o in r_rev["observations"] if o["is_verified"]]
                if not ver_names:
                    revoked_to_unknown = True
            self.assertTrue(revoked_to_unknown, "Verified track occupied by unknown person was not revoked to UNKNOWN")
        finally:
            detector.close()
            pipe.close()


if __name__ == "__main__":
    unittest.main()
