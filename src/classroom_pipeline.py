"""
ClassroomAI - Complete End-to-End Classroom Observation & Attendance Pipeline
Synchronizes:
1. YOLO11 Student & Object Detection
2. ByteTrack Temporal Tracking
3. ArcFace 512-D Biometric Verification (with Informed Consent enforcement)
4. 6DRepNet & MediaPipe Posture & Head Orientation Analysis
5. TSM & XGBoost Multi-Modal Behaviour Classification (8 Classes)
6. 75% Rule Verified Physical Attendance Engine
7. Continuous Observation Timeline Generation
"""

import os
import sys
import time
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.detection.student_detection import StudentDetector
from src.tracking.student_tracker import StudentTracker
from src.face_recognition.face_detector import FaceDetector
from src.face_recognition.arcface import ArcFaceEmbedder
from src.face_recognition.matcher import FaceMatcher
from src.pose.head_pose import HeadPoseEstimator
from src.pose.mediapipe_analyzer import PostureAnalyzer
from src.behaviour.behaviour_engine import BehaviourEngine
from src.attendance.attendance_engine import AttendanceEngine, AttendanceStatus
from src.behaviour.timeline_analytics import StudentObservationTimeline

logger = logging.getLogger("ClassroomAI.Pipeline")


class ClassroomAIPipeline:
    """
    Central orchestration engine for live or offline classroom video observation.
    Designed to process 60-70 students from a rear-mounted classroom camera.
    """

    def __init__(
        self,
        session_id: str = "SESSION_001",
        lecture_duration_minutes: float = 60.0,
        yolo_model_path: Optional[str] = None,
        conf_threshold: float = 0.25,
        device: str = "cpu"
    ):
        self.session_id = session_id
        self.lecture_duration_minutes = lecture_duration_minutes

        logger.info("Initializing ClassroomAI Core ML Modules...")
        self.tracker = StudentTracker(
            model_path=yolo_model_path,
            conf_threshold=conf_threshold,
            device=device,
            track_classroom_objects=True,
        )
        self.detector = self.tracker  # Single shared YOLO model instance
        self.face_detector = FaceDetector()
        self.embedder = ArcFaceEmbedder()
        self.face_matcher = FaceMatcher(similarity_threshold=0.35)
        self.behaviour_engine = BehaviourEngine()
        self.attendance_engine = AttendanceEngine(session_id, lecture_duration_minutes)

        # Track ID to Student ID cautious association mapping (temporary, pruned on track loss)
        self.track_to_student: Dict[int, str] = {}
        self.track_identity_confidence: Dict[int, float] = {}
        # Sequential labels for undetected students: track_id -> "Unknown 1", "Unknown 2", ...
        self.track_to_unknown_label: Dict[int, str] = {}
        self._next_unknown_idx: int = 1
        # Physical presence of unrecognized/uncertain tracks
        self.uncertain_tracks: Dict[int, Dict[str, Any]] = {}
        # Timelines per verified student
        self.timelines: Dict[str, StudentObservationTimeline] = {}
        self._last_timestamp: Optional[float] = None
        self._closed: bool = False

        logger.info("ClassroomAI Pipeline fully initialized and ready.")

    def enroll_consented_student(
        self,
        student_id: str,
        roll_number: str,
        name: str,
        reference_face_rgb: Optional[np.ndarray] = None,
        consent_given: bool = True,
        alternative_mode: str = "MANUAL_REVIEW"
    ):
        """Enrolls a student in the attendance engine and (if consented) biometric registry."""
        profile = self.face_matcher.enroll_student(
            student_id=student_id,
            roll_number=roll_number,
            full_name=name,
            consent_given=consent_given,
            alternative_mode=alternative_mode
        )
        if consent_given and reference_face_rgb is not None:
            emb = self.embedder.extract_embedding(reference_face_rgb)
            profile.add_reference_embedding(emb)

        self.attendance_engine.register_student(student_id, roll_number, name)
        self.timelines[student_id] = StudentObservationTimeline(student_id, roll_number, self.session_id)

    def confirm_track_identity(self, track_id: int, student_id: str) -> bool:
        """Allows a teacher to manually confirm the identity of an uncertain track."""
        if student_id not in self.attendance_engine.trackers:
            return False
        self.track_to_student[track_id] = student_id
        self.track_identity_confidence[track_id] = 1.0
        self.uncertain_tracks.pop(track_id, None)
        return True

    def close(self):
        """Release tracking buffers, close MediaPipe resources, and mark pipeline closed."""
        self._closed = True
        self.tracker.reset()
        self.track_to_student.clear()
        self.track_identity_confidence.clear()
        self.track_to_unknown_label.clear()
        if hasattr(self.face_detector, "close"):
            self.face_detector.close()
        if hasattr(self.behaviour_engine, "close"):
            self.behaviour_engine.close()

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp: float,
        frame_idx: int
    ) -> Dict[str, Any]:
        """
        Processes a single frame through the complete ML pipeline.

        Returns:
            Structured telemetry and active observations.
        """
        if self._closed:
            raise RuntimeError("Cannot process frame: pipeline session is already closed.")

        start_time = time.perf_counter()

        # Compute actual elapsed time since previous frame (0.0 on first frame)
        if self._last_timestamp is not None and timestamp >= self._last_timestamp:
            frame_delta_sec = float(timestamp - self._last_timestamp)
        else:
            frame_delta_sec = 0.0
        self._last_timestamp = timestamp

        # 1. Single-pass YOLO11 + ByteTrack Student Tracking & Contextual Objects
        tracking_result = self.tracker.update(frame)
        active_tracks = tracking_result["active_tracks"]

        # Expire stale track -> student associations when ByteTrack prunes lost tracks
        for pruned_id in tracking_result.get("pruned_tracks", []):
            self.track_to_student.pop(pruned_id, None)
            self.track_identity_confidence.pop(pruned_id, None)
            self.track_to_unknown_label.pop(pruned_id, None)

        # 2. Contextual Object Detections (Phones, Books) from the same YOLO pass
        phone_boxes = [
            obj["box"]
            for obj in tracking_result.get("objects", [])
            if obj.get("class_name") == "cell phone" and obj.get("confidence", 0.0) >= 0.45
        ]
        book_boxes = [
            obj["box"]
            for obj in tracking_result.get("objects", [])
            if obj.get("class_name") == "book" and obj.get("confidence", 0.0) >= 0.35
        ]

        frame_observations = []

        # 3. Process each tracked student
        for student in active_tracks:
            x1, y1, x2, y2 = student.box
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            # Check if phone or book overlaps this student's bounding box
            phone_nearby = any(
                x1 <= ((px1 + px2) // 2) <= x2 and y1 <= ((py1 + py2) // 2) <= y2
                for px1, py1, px2, py2 in phone_boxes
            )
            book_nearby = any(
                x1 <= ((bx1 + bx2) // 2) <= x2 and y1 <= ((by1 + by2) // 2) <= y2
                for bx1, by1, bx2, by2 in book_boxes
            )

            # 4. Face Recognition (ArcFace) - strictly gated
            matched_student_id = self.track_to_student.get(student.track_id)
            match_status = "UNKNOWN"
            is_verified = False
            identity_confidence = 0.0
            uncertainty_reason = None

            if not matched_student_id:
                if not self.embedder.is_weights_verified:
                    uncertainty_reason = "UNVERIFIED_FACE_MODEL"
                else:
                    face_res = self.face_detector.detect_face_in_crop(crop)
                    # Never treat a fallback body crop as a genuine detected face
                    if face_res is None or face_res.get("is_fallback", False):
                        uncertainty_reason = "NO_GENUINE_FACE_DETECTED"
                    else:
                        emb = self.embedder.extract_embedding(face_res["face_crop"])
                        match = self.face_matcher.match(emb)
                        if match.matched and match.student_id:
                            matched_student_id = match.student_id
                            self.track_to_student[student.track_id] = matched_student_id
                            self.track_identity_confidence[student.track_id] = match.similarity
                            match_status = "VERIFIED"
                            is_verified = True
                            identity_confidence = match.similarity
                        else:
                            uncertainty_reason = "NO_IDENTITY_MATCH"
                            logger.info(
                                "Track %d face match below threshold (sim=%.3f < %.2f)",
                                student.track_id,
                                match.similarity,
                                self.face_matcher.similarity_threshold,
                            )
            else:
                is_verified = True
                match_status = "VERIFIED"
                identity_confidence = self.track_identity_confidence.get(student.track_id, 0.0)

            # 5. Behaviour Observation (MediaPipe Pose/FaceMesh + XGBoost; TSM disabled) - decoupled from attendance
            obs = self.behaviour_engine.update_student(
                track_id=student.track_id,
                student_crop=crop,
                phone_nearby=phone_nearby,
                book_nearby=book_nearby,
                delta_time_sec=frame_delta_sec
            )

            # 6. Physical Attendance Logging (Strict 75% Rule)
            unknown_label: Optional[str] = None
            if matched_student_id and is_verified:
                self.track_to_unknown_label.pop(student.track_id, None)
                self.attendance_engine.record_presence(
                    student_id=matched_student_id,
                    timestamp=timestamp,
                    is_verified_identity=True,
                    confidence=identity_confidence
                )
                self.attendance_engine.record_behaviour_observation(
                    student_id=matched_student_id,
                    behaviour=obs.primary_behaviour,
                    is_observable=obs.is_observable,
                )
                if matched_student_id in self.timelines:
                    self.timelines[matched_student_id].record_activity_sample(
                        timestamp=timestamp,
                        activity=obs.primary_behaviour,
                        confidence=obs.confidence,
                        is_observable=obs.is_observable
                    )
            else:
                if student.track_id not in self.track_to_unknown_label:
                    self.track_to_unknown_label[student.track_id] = f"Unknown {self._next_unknown_idx}"
                    self._next_unknown_idx += 1
                unknown_label = self.track_to_unknown_label[student.track_id]

                # Track physical presence without assigning an unverified identity
                track_info = self.uncertain_tracks.setdefault(
                    student.track_id,
                    {
                        "track_id": student.track_id,
                        "unknown_label": unknown_label,
                        "first_seen": timestamp,
                        "last_seen": timestamp,
                        "observations": 0,
                        "reason": uncertainty_reason or "UNKNOWN",
                    }
                )
                track_info["unknown_label"] = unknown_label
                track_info["last_seen"] = timestamp
                track_info["observations"] += 1
                if uncertainty_reason:
                    track_info["reason"] = uncertainty_reason

            profile = self.face_matcher.registry.get(matched_student_id) if matched_student_id else None
            frame_observations.append({
                "track_id": student.track_id,
                "student_id": matched_student_id,
                "student_name": profile.full_name if (profile and is_verified) else unknown_label,
                "box": student.box,
                "behaviour": obs.primary_behaviour,
                "confidence": obs.confidence,
                "tsm_prediction": obs.tsm_prediction,
                "xgboost_prediction": obs.xgboost_prediction,
                "is_observable": obs.is_observable,
                "delta_time_sec": round(frame_delta_sec, 4),
                "landmark_details": obs.details,
                "is_verified": is_verified,
                "identity_confidence": identity_confidence,
                "match_status": match_status
            })

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        return {
            "frame_idx": frame_idx,
            "timestamp": timestamp,
            "latency_ms": round(latency_ms, 2),
            "active_students": len(active_tracks),
            "observations": frame_observations
        }

    def benchmark_scaling(
        self,
        student_counts: List[int] = [5, 15, 30, 65],
        frames_per_benchmark: int = 5
    ) -> Dict[str, Any]:
        """
        Benchmarks inference latency across 5, 15, 30, and 60-70 students.
        """
        logger.info("Executing ClassroomAI Scaling Benchmark...")
        benchmark_results = {}

        # 720p base frame
        base_frame = np.full((720, 1280, 3), 200, dtype=np.uint8)

        for count in student_counts:
            # Synthesize grid of student bodies
            test_frame = base_frame.copy()
            cols = 10
            rows = int(np.ceil(count / cols))
            box_w, box_h = 70, 110

            for i in range(count):
                r = i // cols
                c = i % cols
                bx1 = 50 + c * 115
                by1 = 80 + r * 140
                bx2 = min(1270, bx1 + box_w)
                by2 = min(710, by1 + box_h)
                cv2.rectangle(test_frame, (bx1, by1), (bx2, by2), (120, 100, 80), -1)
                cv2.circle(test_frame, ((bx1 + bx2) // 2, by1 + 25), 18, (180, 150, 130), -1)

            latencies = []
            for f in range(frames_per_benchmark):
                res = self.process_frame(test_frame, timestamp=float(f), frame_idx=f)
                latencies.append(res["latency_ms"])

            avg_latency = float(np.mean(latencies))
            fps = round(1000.0 / avg_latency, 1) if avg_latency > 0 else 0.0

            benchmark_results[f"{count}_students"] = {
                "student_count": count,
                "avg_latency_ms": round(avg_latency, 2),
                "estimated_cpu_fps": fps,
                "cpu_feasibility": "REAL_TIME" if fps >= 15 else "OFFLINE_BATCH"
            }
            logger.info(f"Benchmark [{count} students]: {avg_latency:.2f} ms ({fps} FPS on CPU)")

        return benchmark_results
