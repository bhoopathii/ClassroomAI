"""
Regression & verification tests for ClassroomAI camera restoration and
face detection, alignment, recognition, and ByteTrack tracking optimizations.
"""

import sys
import unittest
from pathlib import Path
import cv2
import numpy as np
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import app
from src.classroom_pipeline import ClassroomAIPipeline
from src.face_recognition.face_detector import align_face_from_keypoints, assess_face_quality
from src.face_recognition.matcher import FaceMatcher


class TestCameraRestoreAndTrackingOptimizations(unittest.TestCase):

    def test_external_camera_routes_removed(self):
        """Verify all external-camera endpoints were removed when restoring built-in webcam workflow."""
        client = TestClient(app)
        for path in ("/api/cameras/devices", "/api/cameras/preview/status"):
            res = client.get(path)
            self.assertEqual(res.status_code, 404, f"Unexpected external camera route active: {path}")

    def test_batched_arcface_matches_single_embeddings(self):
        """Verify batched ONNX ArcFace embeddings match single-crop extraction."""
        pipe = ClassroomAIPipeline(session_id="BATCH_TEST", lecture_duration_minutes=10.0)
        try:
            clip_path = PROJECT_ROOT / "clips" / "clip1.mp4"
            if not clip_path.exists():
                self.skipTest("clip1.mp4 not present")
            cap = cv2.VideoCapture(str(clip_path))
            ok, frame = cap.read()
            cap.release()
            self.assertTrue(ok and frame is not None)

            faces = pipe.face_detector.detect_faces_in_frame(frame)
            self.assertGreaterEqual(len(faces), 2, "SCRFD should detect multiple faces in classroom clip")

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            crops = []
            for fd in faces[:4]:
                aligned = align_face_from_keypoints(rgb, fd["kps"], is_rgb=True)
                if aligned is not None:
                    crops.append(aligned)
            self.assertGreaterEqual(len(crops), 2)

            batch_embs = pipe.embedder.extract_embeddings_batch(crops)
            self.assertEqual(batch_embs.shape, (len(crops), 512))
            for i, crop in enumerate(crops):
                single_emb = pipe.embedder.extract_embedding(crop)
                cos = float(np.dot(batch_embs[i], single_emb))
                self.assertGreater(cos, 0.999)
        finally:
            pipe.close()

    def test_face_quality_and_ambiguity_margin_reject_weak_or_ambiguous_matches(self):
        """Verify blurry/turned faces fail quality gate and ambiguous candidates stay UNKNOWN."""
        tiny_blur = np.full((112, 112, 3), 120, dtype=np.uint8)
        q_bad = assess_face_quality(tiny_blur, det_score=0.80, box=(0, 0, 14, 14), kps5=None)
        self.assertFalse(q_bad["is_recognizable"])

        # Severe yaw (>42% nose displacement) or inverted eye order must fail geometry check
        turned_kps = np.array([
            [30.0, 40.0],  # left eye
            [60.0, 40.0],  # right eye (eye dist = 30, mid = 45)
            [62.0, 55.0],  # nose shifted past right eye -> yaw_proxy = 17/30 = 0.57
            [36.0, 75.0],
            [56.0, 75.0],
        ], dtype=np.float32)
        sharp_tex = np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8)
        q_turned = assess_face_quality(sharp_tex, det_score=0.90, box=(0, 0, 60, 60), kps5=turned_kps)
        self.assertFalse(q_turned["is_recognizable"])

        # Ambiguity margin test: two nearly identical enrolled vectors must yield UNKNOWN when margin=0.06
        matcher = FaceMatcher(similarity_threshold=0.45)
        base = np.random.RandomState(42).randn(512).astype(np.float32)
        base /= np.linalg.norm(base)
        near = base.copy()
        near[0] += 0.02
        near /= np.linalg.norm(near)

        s1 = matcher.enroll_student("S1", "01", "Student A", consent_given=True)
        s1.add_reference_embedding(base)
        s2 = matcher.enroll_student("S2", "02", "Student B", consent_given=True)
        s2.add_reference_embedding(near)

        res_ambig = matcher.match(base, min_margin=0.06)
        self.assertFalse(res_ambig.matched)
        self.assertEqual(res_ambig.status, "UNKNOWN")

    def test_classroom_clip_tracking_stability_and_unknown_preservation(self):
        """Verify multi-student classroom tracking stability & non-matching people stay UNKNOWN."""
        clip_path = PROJECT_ROOT / "clips" / "clip1.mp4"
        if not clip_path.exists():
            self.skipTest("clip1.mp4 not present")

        pipe = ClassroomAIPipeline(session_id="CLIP_STAB_TEST", lecture_duration_minutes=60.0)
        try:
            # Enroll an unrelated synthetic reference photo so unmatched real classroom students stay UNKNOWN
            synth = np.zeros((112, 112, 3), dtype=np.uint8)
            synth[20:90, 30:80] = 200
            pipe.enroll_consented_student("STRANGER_1", "99", "Unrelated Person", reference_face_rgb=synth, consent_given=True)

            cap = cv2.VideoCapture(str(clip_path))
            tracks_per_frame = []
            seen_ids = set()
            prev_ids = set()
            churn = 0
            for idx in range(8):
                ok, frame = cap.read()
                if not ok:
                    break
                res = pipe.process_frame(frame, timestamp=idx * 0.2, frame_idx=idx + 1)
                tracks_per_frame.append(res["active_students"])
                cur_ids = {o["track_id"] for o in res["observations"]}
                seen_ids |= cur_ids
                if idx > 0:
                    churn += len(cur_ids - prev_ids)
                prev_ids = cur_ids
                for obs in res["observations"]:
                    self.assertFalse(obs["is_verified"], "Classroom strangers must not false-match synthetic reference")
            cap.release()

            self.assertGreater(max(tracks_per_frame), 10)
            self.assertLessEqual(churn, 4, "ByteTrack ID churn should stay minimal across consecutive frames")
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main()
