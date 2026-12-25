"""
ClassroomAI - Complete End-to-End Classroom Observation & Attendance Pipeline
Synchronizes:
1. YOLO11 Student & Object Detection (single-pass inference)
2. ByteTrack Temporal Tracking (classroom-tuned two-stage association)
3. SCRFD Full-Frame Face Detection + Umeyama 5-Point Alignment
4. ArcFace 512-D Batched Biometric Verification (with Informed Consent + Temporal Consensus)
5. MediaPipe & SolvePnP Head Pose / Upper-Body Posture Analysis (budgeted scheduler)
6. 75% Rule Verified Physical Attendance Engine
7. Continuous Observation Timeline Generation
"""

import math
import sys
import time
import logging
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.detection.student_detection import StudentDetector
from src.tracking.student_tracker import StudentTracker
from src.face_recognition.face_detector import (
    FaceDetector,
    align_face_from_keypoints,
    assess_face_quality,
)
from src.face_recognition.arcface import ArcFaceEmbedder
from src.face_recognition.matcher import FaceMatcher
from src.pose.head_pose import HeadPoseEstimator
from src.pose.mediapipe_analyzer import PostureAnalyzer
from src.behaviour.behaviour_engine import BehaviourEngine
from src.attendance.attendance_engine import AttendanceEngine, AttendanceStatus
from src.behaviour.timeline_analytics import StudentObservationTimeline

logger = logging.getLogger("ClassroomAI.Pipeline")


def _box_iou(a: List[int], b: List[int]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter) / float(area_a + area_b - inter)


class ClassroomAIPipeline:
    """
    Central orchestration engine for live or offline classroom video observation.
    Designed to process 60-70 students smoothly on a Windows laptop (16 GB RAM).
    """

    def __init__(
        self,
        session_id: str = "SESSION_001",
        lecture_duration_minutes: float = 60.0,
        yolo_model_path: Optional[str] = None,
        conf_threshold: float = 0.25,
        device: str = "cpu",
    ):
        self.session_id = session_id
        self.lecture_duration_minutes = lecture_duration_minutes

        logger.info("Initializing ClassroomAI Core ML Modules...")
        self.tracker = StudentTracker(
            model_path=yolo_model_path,
            conf_threshold=conf_threshold,
            max_occlusion_frames=45,
            device=device,
            track_classroom_objects=True,
        )
        self.detector = self.tracker  # Single shared YOLO model instance
        self.face_detector = FaceDetector()
        self.embedder = ArcFaceEmbedder()
        # Classroom-calibrated thresholds (strict margin + consensus voting prevent false matches)
        self.face_matcher = FaceMatcher(similarity_threshold=0.45)
        self.immediate_verify_threshold = 0.56
        self.consensus_verify_threshold = 0.45
        self.consensus_required_frames = 2
        self.match_margin_threshold = 0.08
        self.recog_cooldown_frames = 3
        self.verified_recheck_interval = 3
        self.max_pose_updates_per_frame = 4
        self.pose_refresh_interval = 4

        self.behaviour_engine = BehaviourEngine()
        self.attendance_engine = AttendanceEngine(session_id, lecture_duration_minutes)

        # Track ID -> Student ID verified association (pruned cleanly on track loss)
        self.track_to_student: Dict[int, str] = {}
        self.track_identity_confidence: Dict[int, float] = {}
        # Sequential labels for unverified tracks: track_id -> "Unknown 1", "Unknown 2", ...
        self.track_to_unknown_label: Dict[int, str] = {}
        self._next_unknown_idx: int = 1
        # Physical presence of unrecognized/uncertain tracks
        self.uncertain_tracks: Dict[int, Dict[str, Any]] = {}

        # Per-track temporal face recognition & pose scheduler caches
        self._track_face_ema: Dict[int, np.ndarray] = {}
        self._track_best_quality: Dict[int, float] = {}
        self._track_candidate_streak: Dict[int, Tuple[str, int]] = {}
        self._track_last_recog_step: Dict[int, int] = {}
        self._track_last_recheck_step: Dict[int, int] = {}
        self._track_recheck_box: Dict[int, List[int]] = {}
        self._track_mismatch_streak: Dict[int, int] = {}
        self._track_last_pose_step: Dict[int, int] = {}
        self._track_last_pose_box: Dict[int, List[int]] = {}
        self._recently_lost_verified: List[Dict[str, Any]] = []
        self._step_counter: int = 0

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
        alternative_mode: str = "MANUAL_REVIEW",
    ):
        """Enrolls a student in the attendance engine and (if consented) biometric registry."""
        profile = self.face_matcher.enroll_student(
            student_id=student_id,
            roll_number=roll_number,
            full_name=name,
            consent_given=consent_given,
            alternative_mode=alternative_mode,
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
        self.track_to_unknown_label.pop(track_id, None)
        self.uncertain_tracks.pop(track_id, None)
        return True

    def close(self):
        """Release tracking buffers, close MediaPipe resources, and mark pipeline closed."""
        self._closed = True
        self.tracker.reset()
        self.track_to_student.clear()
        self.track_identity_confidence.clear()
        self.track_to_unknown_label.clear()
        self._track_face_ema.clear()
        self._track_best_quality.clear()
        self._track_candidate_streak.clear()
        self._track_last_recog_step.clear()
        self._track_last_recheck_step.clear()
        self._track_recheck_box.clear()
        self._track_mismatch_streak.clear()
        self._track_last_pose_step.clear()
        self._track_last_pose_box.clear()
        self._recently_lost_verified.clear()
        if hasattr(self.face_detector, "close"):
            self.face_detector.close()
        if hasattr(self.behaviour_engine, "close"):
            self.behaviour_engine.close()

    def _assign_faces_to_tracks(
        self,
        active_tracks: List[Any],
        frame_faces: List[Dict[str, Any]],
    ) -> Dict[int, Dict[str, Any]]:
        """
        Strict one-to-one spatial assignment mapping full-frame detected faces
        into each tracked student's upper head region. Prevents neighbor face stealing
        on crowded classroom benches or close-up side-by-side webcams.
        """
        if not active_tracks or not frame_faces:
            return {}

        candidate_pairs: List[Tuple[float, int, int]] = []
        for s_idx, student in enumerate(active_tracks):
            x1, y1, x2, y2 = student.box
            bw = max(1, x2 - x1)
            bh = max(1, y2 - y1)
            # Keep face horizontal center strictly inside the tracked student's box
            head_x1 = x1
            head_x2 = x2
            head_y1 = y1 - max(6, int(bh * 0.08))
            head_y2 = y1 + int(bh * 0.68)
            track_cx = (x1 + x2) * 0.5

            for f_idx, fdet in enumerate(frame_faces):
                fx1, fy1, fx2, fy2 = fdet["xyxy"]
                fcx = (fx1 + fx2) * 0.5
                fcy = (fy1 + fy2) * 0.5
                if not (head_x1 <= fcx <= head_x2 and head_y1 <= fcy <= head_y2):
                    continue
                # Score favors horizontally centered faces near the upper torso/head height
                horiz_penalty = abs(fcx - track_cx) / bw
                vert_frac = max(0.0, (fcy - y1) / bh)
                face_area_ratio = float((fx2 - fx1) * (fy2 - fy1)) / float(bw * bh)
                if face_area_ratio > 0.85:
                    continue
                score = fdet["score"] * 2.0 - horiz_penalty * 0.8 - vert_frac * 0.5
                candidate_pairs.append((score, s_idx, f_idx))

        candidate_pairs.sort(key=lambda item: item[0], reverse=True)
        used_tracks: Set[int] = set()
        used_faces: Set[int] = set()
        assigned: Dict[int, Dict[str, Any]] = {}

        for _score, s_idx, f_idx in candidate_pairs:
            tid = active_tracks[s_idx].track_id
            if tid in used_tracks or f_idx in used_faces:
                continue
            used_tracks.add(tid)
            used_faces.add(f_idx)
            assigned[tid] = frame_faces[f_idx]
        return assigned

    def _select_pose_update_tracks(self, active_tracks: List[Any], step: int) -> Set[int]:
        """
        Schedule heavy MediaPipe Pose updates cleanly under a per-frame CPU budget
        while prioritizing newly observed tracks and moving students.
        """
        if not active_tracks:
            return set()
        due_tracks: List[Tuple[int, int]] = []
        n_tracks = len(active_tracks)
        eff_interval = max(self.pose_refresh_interval, int(math.ceil(n_tracks / max(1, self.max_pose_updates_per_frame))))

        for student in active_tracks:
            tid = student.track_id
            if tid not in self._track_last_pose_step:
                # Never analyzed before -> highest priority immediate update
                due_tracks.append((10_000, tid))
                continue

            age = step - self._track_last_pose_step[tid]
            prev_box = self._track_last_pose_box.get(tid)
            moved = False
            if prev_box is not None:
                prev_cx = (prev_box[0] + prev_box[2]) * 0.5
                prev_cy = (prev_box[1] + prev_box[3]) * 0.5
                cur_cx = student.center[0]
                cur_cy = student.center[1]
                bw = max(12, student.box[2] - student.box[0])
                if abs(cur_cx - prev_cx) > bw * 0.18 or abs(cur_cy - prev_cy) > bw * 0.22:
                    moved = True

            if moved:
                due_tracks.append((5_000 + age, tid))
            elif age >= eff_interval:
                due_tracks.append((age, tid))

        due_tracks.sort(key=lambda item: item[0], reverse=True)
        # Keep per-frame heavy MediaPipe Pose strictly bounded under CPU budget even on first frame
        budget = n_tracks if n_tracks <= 4 else max(1, self.max_pose_updates_per_frame)
        return {tid for _, tid in due_tracks[:budget]}

    def _has_consented_embeddings(self) -> bool:
        return any(p.consent_given and p.average_embedding is not None for p in self.face_matcher.registry.values())

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp: float,
        frame_idx: int,
    ) -> Dict[str, Any]:
        """
        Processes a single frame through the complete ML pipeline.

        Returns:
            Structured telemetry and active observations.
        """
        if self._closed:
            raise RuntimeError("Cannot process frame: pipeline session is already closed.")

        start_time = time.perf_counter()
        self._step_counter += 1
        step = self._step_counter
        fh_frame, fw_frame = frame.shape[:2]

        # Compute actual elapsed time since previous frame (0.0 on first frame)
        if self._last_timestamp is not None and timestamp >= self._last_timestamp:
            frame_delta_sec = float(timestamp - self._last_timestamp)
        else:
            frame_delta_sec = 0.0
        self._last_timestamp = timestamp

        # 1. Single-pass YOLO11 + ByteTrack Student Tracking & Contextual Objects
        tracking_result = self.tracker.update(frame)
        active_tracks = tracking_result["active_tracks"]

        # Expire stale track associations when ByteTrack prunes lost tracks (cache verified brief re-ID briefly)
        for pruned_id in tracking_result.get("pruned_tracks", []):
            pruned_sid = self.track_to_student.pop(pruned_id, None)
            pruned_emb = self._track_face_ema.pop(pruned_id, None)
            last_box = self._track_last_pose_box.pop(pruned_id, None)
            if pruned_sid and pruned_emb is not None and last_box is not None:
                self._recently_lost_verified.append({
                    "student_id": pruned_sid,
                    "emb": pruned_emb,
                    "box": last_box,
                    "expires_at": timestamp + 6.0,
                })
            self.track_identity_confidence.pop(pruned_id, None)
            self.track_to_unknown_label.pop(pruned_id, None)
            self._track_best_quality.pop(pruned_id, None)
            self._track_candidate_streak.pop(pruned_id, None)
            self._track_last_recog_step.pop(pruned_id, None)
            self._track_last_recheck_step.pop(pruned_id, None)
            self._track_recheck_box.pop(pruned_id, None)
            self._track_mismatch_streak.pop(pruned_id, None)
            self._track_last_pose_step.pop(pruned_id, None)
            self.behaviour_engine.prune_track(pruned_id)

        self._recently_lost_verified = [
            item for item in self._recently_lost_verified if item["expires_at"] > timestamp
        ]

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

        # 3. Single-pass SCRFD full-frame face detection (replaces N per-crop detectors)
        frame_faces = self.face_detector.detect_faces_in_frame(frame) if active_tracks else []
        track_face_map = self._assign_faces_to_tracks(active_tracks, frame_faces)
        scrfd_active = getattr(self.face_detector, "_scrfd_sess", None) is not None
        detected_face_count = len(frame_faces)

        # 4. Prepare batched ArcFace recognition (unverified tracks + periodic re-checks on verified tracks)
        has_consented_refs = self._has_consented_embeddings()
        weights_verified = self.embedder.is_weights_verified
        # tuple: (tid, aligned_face, quality, det_score, is_recheck)
        recog_candidates: List[Tuple[int, np.ndarray, Dict[str, Any], float, bool]] = []
        track_uncertainty_reason: Dict[int, str] = {}

        # Prevent assigning the same student_id twice concurrently in the same frame
        already_verified_students: Set[str] = {
            sid
            for s in active_tracks
            if (sid := self.track_to_student.get(s.track_id)) is not None
        }

        frame_rgb_cache: Optional[np.ndarray] = None
        if active_tracks and weights_verified and has_consented_refs:
            frame_rgb_cache = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        for student in active_tracks:
            tid = student.track_id
            cur_verified_sid = self.track_to_student.get(tid)
            is_verified_track = cur_verified_sid is not None

            if not weights_verified:
                if not is_verified_track:
                    track_uncertainty_reason[tid] = "UNVERIFIED_FACE_MODEL"
                continue
            if not has_consented_refs:
                if not is_verified_track:
                    track_uncertainty_reason[tid] = "NO_CONSENTED_ENROLLED_FACES"
                continue

            if is_verified_track:
                last_recheck = self._track_last_recheck_step.get(tid, -999)
                prev_rbox = self._track_recheck_box.get(tid)
                box_shifted = prev_rbox is not None and _box_iou(student.box, prev_rbox) < 0.65
                if not box_shifted and (step - last_recheck) < self.verified_recheck_interval:
                    continue

            x1, y1, x2, y2 = student.box
            fdet = track_face_map.get(tid)
            aligned_face: Optional[np.ndarray] = None
            quality: Optional[Dict[str, Any]] = None
            det_score = 0.0

            if fdet is not None and frame_rgb_cache is not None:
                aligned_face = align_face_from_keypoints(frame_rgb_cache, fdet["kps"], is_rgb=True)
                if aligned_face is not None:
                    det_score = float(fdet["score"])
                    quality = assess_face_quality(aligned_face, det_score, fdet["box"], fdet["kps"])
            elif fdet is None and max(x2 - x1, y2 - y1) >= 240 and (step % 3 == 0):
                # Close-up webcam fallback when face occupies nearly entire box (throttled every 3 steps)
                crop = frame[y1:y2, x1:x2]
                crop_res = self.face_detector.detect_face_in_crop(crop)
                if crop_res is not None and not crop_res.get("is_fallback", False):
                    aligned_face = crop_res["face_crop"]
                    det_score = float(crop_res.get("score", 0.6))
                    quality = crop_res.get("quality") or assess_face_quality(
                        aligned_face, det_score, crop_res["box"], crop_res.get("kps")
                    )

            if is_verified_track:
                # Keep stable identity during turns/occlusions; only re-verify when clear recognizable face appears
                if (
                    aligned_face is not None
                    and quality is not None
                    and quality["is_recognizable"]
                    and det_score >= 0.52
                    and abs(quality["yaw_proxy"]) <= 0.32
                ):
                    self._track_last_recheck_step[tid] = step
                    self._track_recheck_box[tid] = list(student.box)
                    recog_candidates.append((tid, aligned_face, quality, det_score, True))
                continue

            if aligned_face is None or quality is None:
                track_uncertainty_reason[tid] = "NO_GENUINE_FACE_DETECTED"
                logger.info(
                    "[FaceDiag] f=%d faces=%d tid=%d decision=UNKNOWN reason=NO_GENUINE_FACE_DETECTED",
                    frame_idx,
                    detected_face_count,
                    tid,
                )
                continue

            if not quality["is_recognizable"]:
                track_uncertainty_reason[tid] = "LOW_FACE_QUALITY"
                logger.info(
                    "[FaceDiag] f=%d faces=%d tid=%d decision=UNKNOWN reason=LOW_FACE_QUALITY det=%.2f blur=%.1f yaw=%.3f dim=%s geom=%s",
                    frame_idx,
                    detected_face_count,
                    tid,
                    det_score,
                    quality["blur_score"],
                    quality["yaw_proxy"],
                    quality["min_dim"],
                    quality["geom_ok"],
                )
                continue

            prev_step = self._track_last_recog_step.get(tid, -999)
            prev_q = self._track_best_quality.get(tid, 0.0)
            in_cooldown = (step - prev_step) < self.recog_cooldown_frames
            quality_improved = quality["quality_score"] > (prev_q * 1.25)
            has_pending_streak = tid in self._track_candidate_streak

            if in_cooldown and not quality_improved and not has_pending_streak:
                track_uncertainty_reason[tid] = "NO_IDENTITY_MATCH"
                continue

            self._track_last_recog_step[tid] = step
            self._track_best_quality[tid] = max(prev_q, quality["quality_score"])
            recog_candidates.append((tid, aligned_face, quality, det_score, False))

        # Run ONE batched ArcFace forward pass for all eligible faces in this frame
        batch_matches: Dict[int, Tuple[Optional[str], float, str]] = {}
        if recog_candidates:
            batch_crops = [item[1] for item in recog_candidates]
            embs = self.embedder.extract_embeddings_batch(batch_crops)

            # Stage A: Evaluate re-checks on verified tracks FIRST to detect ByteTrack person swaps immediately
            for idx, (tid, _face, quality, det_score, is_recheck) in enumerate(recog_candidates):
                if not is_recheck:
                    continue
                cur_sid = self.track_to_student.get(tid)
                if cur_sid is None:
                    continue

                raw_emb = embs[idx]
                scored_all = self.face_matcher.score_candidates(raw_emb, exclude_student_ids=None)
                if not scored_all:
                    continue

                cur_sim = next((s for p, s in scored_all if p.student_id == cur_sid), -1.0)
                cur_prof = self.face_matcher.registry.get(cur_sid)
                cur_name = cur_prof.full_name if cur_prof else cur_sid
                best_prof, best_sim = scored_all[0]
                sec_prof = scored_all[1][0] if len(scored_all) >= 2 else None
                sec_sim = scored_all[1][1] if len(scored_all) >= 2 else -1.0
                margin = best_sim - sec_sim if sec_prof is not None else best_sim

                strong_other_person = (
                    best_prof.student_id != cur_sid
                    and best_sim >= 0.38
                    and (best_sim - cur_sim) >= 0.15
                )
                strong_unknown_person = (
                    cur_sim < 0.24
                    and best_sim < 0.38
                    and det_score >= 0.55
                    and abs(quality["yaw_proxy"]) <= 0.28
                    and quality["min_dim"] >= 36
                    and quality["blur_score"] >= 16.0
                )

                # If current identity no longer wins clearly, do not sleep 3 frames before re-checking
                if best_prof.student_id != cur_sid or cur_sim < 0.35:
                    self._track_last_recheck_step.pop(tid, None)

                if strong_other_person:
                    streak = self._track_mismatch_streak.get(tid, 0) + 1
                    self._track_mismatch_streak[tid] = streak
                    gap = best_sim - cur_sim
                    sharp_override = gap >= 0.25 and det_score >= 0.60 and abs(quality["yaw_proxy"]) <= 0.28
                    if sharp_override or streak >= 2:
                        self.track_to_student.pop(tid, None)
                        self.track_identity_confidence.pop(tid, None)
                        self._track_mismatch_streak.pop(tid, None)
                        self._track_face_ema[tid] = raw_emb
                        self._track_best_quality[tid] = quality["quality_score"]
                        self._recently_lost_verified = [
                            item for item in self._recently_lost_verified if item.get("student_id") != cur_sid
                        ]
                        if not any(
                            self.track_to_student.get(s.track_id) == cur_sid
                            for s in active_tracks
                            if s.track_id != tid
                        ):
                            already_verified_students.discard(cur_sid)
                        if best_prof.student_id not in already_verified_students:
                            self._track_candidate_streak[tid] = (best_prof.student_id, 1)
                        batch_matches[tid] = (None, 0.0, "IDENTITY_REVOKED_CONFLICT")
                        logger.info(
                            "[FaceDiag] f=%d faces=%d tid=%d decision=IDENTITY_REVOKED_CONFLICT prev=%s(%s):%.3f best=%s(%s):%.3f second=%s:%.3f margin=%.3f det=%.2f blur=%.1f yaw=%.3f reason=TRACK_SWITCH_TO_OTHER_STUDENT",
                            frame_idx,
                            detected_face_count,
                            tid,
                            cur_sid,
                            cur_name,
                            cur_sim,
                            best_prof.student_id,
                            best_prof.full_name,
                            best_sim,
                            sec_prof.full_name if sec_prof else "None",
                            sec_sim,
                            margin,
                            det_score,
                            quality["blur_score"],
                            quality["yaw_proxy"],
                        )
                    else:
                        logger.info(
                            "[FaceDiag] f=%d faces=%d tid=%d decision=RECHECK_PENDING_CONFLICT prev=%s:%.3f best=%s:%.3f gap=%.3f streak=%d",
                            frame_idx,
                            detected_face_count,
                            tid,
                            cur_name,
                            cur_sim,
                            best_prof.full_name,
                            best_sim,
                            gap,
                            streak,
                        )
                elif strong_unknown_person:
                    streak = self._track_mismatch_streak.get(tid, 0) + 1
                    self._track_mismatch_streak[tid] = streak
                    if streak >= 2:
                        self.track_to_student.pop(tid, None)
                        self.track_identity_confidence.pop(tid, None)
                        self._track_mismatch_streak.pop(tid, None)
                        self._track_candidate_streak.pop(tid, None)
                        self._track_face_ema[tid] = raw_emb
                        if not any(
                            self.track_to_student.get(s.track_id) == cur_sid
                            for s in active_tracks
                            if s.track_id != tid
                        ):
                            already_verified_students.discard(cur_sid)
                        batch_matches[tid] = (None, 0.0, "IDENTITY_REVOKED_UNKNOWN")
                        logger.info(
                            "[FaceDiag] f=%d faces=%d tid=%d decision=IDENTITY_REVOKED_UNKNOWN prev=%s(%s):%.3f best=%s:%.3f det=%.2f blur=%.1f yaw=%.3f reason=TRACK_OCCUPIED_BY_UNKNOWN_PERSON",
                            frame_idx,
                            detected_face_count,
                            tid,
                            cur_sid,
                            cur_name,
                            cur_sim,
                            best_prof.full_name,
                            best_sim,
                            det_score,
                            quality["blur_score"],
                            quality["yaw_proxy"],
                        )
                else:
                    # Same verified student remains consistent
                    self._track_mismatch_streak[tid] = 0
                    prev_ema = self._track_face_ema.get(tid)
                    if cur_sim >= 0.40 and prev_ema is not None and float(np.dot(prev_ema, raw_emb)) >= 0.45:
                        blended = 0.70 * prev_ema + 0.30 * raw_emb
                        bnorm = np.linalg.norm(blended)
                        self._track_face_ema[tid] = (
                            (blended / bnorm).astype(np.float32) if bnorm > 1e-6 else raw_emb
                        )
                    if cur_sim > self.track_identity_confidence.get(tid, 0.0):
                        self.track_identity_confidence[tid] = round(cur_sim, 3)
                    logger.info(
                        "[FaceDiag] f=%d faces=%d tid=%d decision=RECHECK_CONFIRMED student=%s(%s):%.3f best=%s:%.3f second=%s:%.3f margin=%.3f",
                        frame_idx,
                        detected_face_count,
                        tid,
                        cur_name,
                        cur_sid,
                        cur_sim,
                        best_prof.full_name,
                        best_sim,
                        sec_prof.full_name if sec_prof else "None",
                        sec_sim,
                        margin,
                    )

            # Stage B: Score unverified candidates cleanly
            scored_proposals: List[Tuple[float, int, str, float, Dict[str, Any], Dict[str, Any]]] = []
            for idx, (tid, face_rgb_112, quality, det_score, is_recheck) in enumerate(recog_candidates):
                if is_recheck:
                    continue

                raw_emb = embs[idx]
                prev_ema = self._track_face_ema.get(tid)
                prev_q_track = self._track_best_quality.get(tid, 0.0)
                cur_q_track = max(0.05, float(quality["quality_score"]))
                # Reset EMA immediately if a different face appears in this track; weight sharp frames strongly
                if prev_ema is not None and float(np.dot(prev_ema, raw_emb)) >= 0.40:
                    w_raw = float(np.clip(cur_q_track / max(1e-4, cur_q_track + prev_q_track * 0.65), 0.35, 0.85))
                    blended = (1.0 - w_raw) * prev_ema + w_raw * raw_emb
                    bnorm = np.linalg.norm(blended)
                    ema_emb = (blended / bnorm).astype(np.float32) if bnorm > 1e-6 else raw_emb
                else:
                    ema_emb = raw_emb

                # Compare against BOTH track EMA and sharp current raw/flipped embedding so early blurry frames
                # cannot drag down a clear frame, and symmetric flip TTA helps backlit/glasses faces safely.
                scored_all = self.face_matcher.score_candidates(ema_emb, exclude_student_ids=None)
                if not scored_all:
                    self._track_face_ema[tid] = ema_emb
                    batch_matches[tid] = (None, 0.0, "NO_IDENTITY_MATCH")
                    logger.info(
                        "[FaceDiag] f=%d faces=%d tid=%d decision=UNKNOWN reason=NO_CONSENTED_CANDIDATES",
                        frame_idx,
                        detected_face_count,
                        tid,
                    )
                    continue

                raw_scored = self.face_matcher.score_candidates(raw_emb, exclude_student_ids=None)
                if raw_scored and raw_scored[0][1] > scored_all[0][1]:
                    scored_all = raw_scored

                if 0.35 <= scored_all[0][1] < self.consensus_verify_threshold and quality["blur_score"] >= 15.0:
                    flip_emb = self.embedder.extract_embedding(cv2.flip(face_rgb_112, 1))
                    tta_vec = raw_emb + flip_emb
                    tta_norm = float(np.linalg.norm(tta_vec))
                    if tta_norm > 1e-6:
                        tta_vec = (tta_vec / tta_norm).astype(np.float32)
                        tta_scored = self.face_matcher.score_candidates(tta_vec, exclude_student_ids=None)
                        if tta_scored and tta_scored[0][1] > scored_all[0][1]:
                            scored_all = tta_scored
                            ema_emb = tta_vec

                self._track_face_ema[tid] = ema_emb

                best_profile, best_sim = scored_all[0]
                sec_profile = scored_all[1][0] if len(scored_all) >= 2 else None
                second_sim = scored_all[1][1] if len(scored_all) >= 2 else -1.0
                margin = best_sim - second_sim if sec_profile is not None else best_sim
                margin_ok = len(scored_all) < 2 or margin >= self.match_margin_threshold

                diag_ctx = {
                    "best_id": best_profile.student_id,
                    "best_name": best_profile.full_name,
                    "best_sim": best_sim,
                    "sec_name": sec_profile.full_name if sec_profile else "None",
                    "sec_sim": second_sim,
                    "margin": margin,
                    "det": det_score,
                    "blur": quality["blur_score"],
                    "yaw": quality["yaw_proxy"],
                }

                # Check if best matching student is already assigned to another active track
                if best_profile.student_id in already_verified_students:
                    self._track_candidate_streak.pop(tid, None)
                    batch_matches[tid] = (None, round(max(0.0, best_sim), 3), "DUPLICATE_STUDENT_GUARD")
                    logger.info(
                        "[FaceDiag] f=%d faces=%d tid=%d decision=UNKNOWN best=%s(%s):%.3f second=%s:%.3f margin=%.3f det=%.2f blur=%.1f yaw=%.3f reason=DUPLICATE_STUDENT_GUARD",
                        frame_idx,
                        detected_face_count,
                        tid,
                        best_profile.full_name,
                        best_profile.student_id,
                        best_sim,
                        diag_ctx["sec_name"],
                        second_sim,
                        margin,
                        det_score,
                        quality["blur_score"],
                        quality["yaw_proxy"],
                    )
                    continue

                # If FaceMatcher doesn't match cleanly, optionally check recent spatially lost verified track
                student_track_obj = next((s for s in active_tracks if s.track_id == tid), None)
                if best_sim < self.consensus_verify_threshold and student_track_obj is not None and self._recently_lost_verified:
                    matched_lost = False
                    for lost in list(self._recently_lost_verified):
                        lsid = lost["student_id"]
                        if lsid in already_verified_students:
                            continue
                        if _box_iou(student_track_obj.box, lost["box"]) >= 0.35:
                            reid_sim = float(np.dot(ema_emb, lost["emb"]))
                            direct_sim = next((s for p, s in scored_all if p.student_id == lsid), -1.0)
                            if reid_sim >= 0.62 and direct_sim >= 0.38 and best_profile.student_id == lsid:
                                diag_ctx["mode"] = "LOST_TRACK_REID"
                                scored_proposals.append((reid_sim, tid, lsid, round(reid_sim, 3), quality, diag_ctx))
                                self._recently_lost_verified.remove(lost)
                                matched_lost = True
                                break
                    if matched_lost:
                        continue

                if not margin_ok:
                    self._track_candidate_streak.pop(tid, None)
                    batch_matches[tid] = (None, round(max(0.0, best_sim), 3), "AMBIGUOUS_IDENTITY")
                    logger.info(
                        "[FaceDiag] f=%d faces=%d tid=%d decision=UNKNOWN best=%s(%s):%.3f second=%s:%.3f margin=%.3f det=%.2f blur=%.1f yaw=%.3f reason=AMBIGUOUS_MARGIN",
                        frame_idx,
                        detected_face_count,
                        tid,
                        best_profile.full_name,
                        best_profile.student_id,
                        best_sim,
                        diag_ctx["sec_name"],
                        second_sim,
                        margin,
                        det_score,
                        quality["blur_score"],
                        quality["yaw_proxy"],
                    )
                    continue

                # High-confidence sharp frontal match verifies immediately; moderate confidence or clear multi-student
                # backlit separation requires multi-frame temporal consensus (never forces weak ambiguous matches).
                clear_margin_multi_frame = (
                    len(scored_all) >= 2
                    and best_sim >= 0.41
                    and margin >= 0.22
                    and det_score >= 0.58
                    and quality["blur_score"] >= 18.0
                    and abs(quality["yaw_proxy"]) <= 0.22
                )
                if best_sim >= self.immediate_verify_threshold:
                    diag_ctx["mode"] = "VERIFIED_IMMEDIATE"
                    scored_proposals.append((best_sim, tid, best_profile.student_id, round(best_sim, 3), quality, diag_ctx))
                elif best_sim >= self.consensus_verify_threshold or clear_margin_multi_frame:
                    req_frames = self.consensus_required_frames if best_sim >= self.consensus_verify_threshold else 3
                    prev_cand, prev_streak = self._track_candidate_streak.get(tid, ("", 0))
                    new_streak = (prev_streak + 1) if prev_cand == best_profile.student_id else 1
                    self._track_candidate_streak[tid] = (best_profile.student_id, new_streak)
                    if new_streak >= req_frames:
                        diag_ctx["mode"] = "VERIFIED_CONSENSUS"
                        scored_proposals.append((best_sim, tid, best_profile.student_id, round(best_sim, 3), quality, diag_ctx))
                    else:
                        batch_matches[tid] = (None, round(best_sim, 3), "PENDING_TEMPORAL_CONSENSUS")
                        logger.info(
                            "[FaceDiag] f=%d faces=%d tid=%d decision=UNKNOWN best=%s(%s):%.3f second=%s:%.3f margin=%.3f det=%.2f blur=%.1f yaw=%.3f reason=PENDING_TEMPORAL_CONSENSUS(%d/%d)",
                            frame_idx,
                            detected_face_count,
                            tid,
                            best_profile.full_name,
                            best_profile.student_id,
                            best_sim,
                            diag_ctx["sec_name"],
                            second_sim,
                            margin,
                            det_score,
                            quality["blur_score"],
                            quality["yaw_proxy"],
                            new_streak,
                            req_frames,
                        )
                else:
                    self._track_candidate_streak.pop(tid, None)
                    batch_matches[tid] = (None, round(max(0.0, best_sim), 3), "NO_IDENTITY_MATCH")
                    logger.info(
                        "[FaceDiag] f=%d faces=%d tid=%d decision=UNKNOWN best=%s(%s):%.3f second=%s:%.3f margin=%.3f det=%.2f blur=%.1f yaw=%.3f reason=SIMILARITY_BELOW_THRESHOLD(%.3f<%.2f)",
                        frame_idx,
                        detected_face_count,
                        tid,
                        best_profile.full_name,
                        best_profile.student_id,
                        best_sim,
                        diag_ctx["sec_name"],
                        second_sim,
                        margin,
                        det_score,
                        quality["blur_score"],
                        quality["yaw_proxy"],
                        best_sim,
                        self.consensus_verify_threshold,
                    )

            # Enforce strict 1-to-1 identity assignment per frame sorted by highest similarity
            scored_proposals.sort(key=lambda item: item[0], reverse=True)
            for _prio, tid, sid, sim_val, _q, diag_ctx in scored_proposals:
                if sid in already_verified_students:
                    batch_matches[tid] = (None, sim_val, "DUPLICATE_STUDENT_GUARD")
                    logger.info(
                        "[FaceDiag] f=%d faces=%d tid=%d decision=UNKNOWN best=%s(%s):%.3f second=%s:%.3f margin=%.3f reason=DUPLICATE_STUDENT_GUARD",
                        frame_idx,
                        detected_face_count,
                        tid,
                        diag_ctx["best_name"],
                        sid,
                        diag_ctx["best_sim"],
                        diag_ctx["sec_name"],
                        diag_ctx["sec_sim"],
                        diag_ctx["margin"],
                    )
                    continue
                already_verified_students.add(sid)
                self._track_last_recheck_step[tid] = step
                student_track_obj = next((s for s in active_tracks if s.track_id == tid), None)
                if student_track_obj is not None:
                    self._track_recheck_box[tid] = list(student_track_obj.box)
                self._track_mismatch_streak[tid] = 0
                batch_matches[tid] = (sid, sim_val, "VERIFIED")
                logger.info(
                    "[FaceDiag] f=%d faces=%d tid=%d decision=%s best=%s(%s):%.3f second=%s:%.3f margin=%.3f det=%.2f blur=%.1f yaw=%.3f reason=OK",
                    frame_idx,
                    detected_face_count,
                    tid,
                    diag_ctx.get("mode", "VERIFIED"),
                    diag_ctx["best_name"],
                    sid,
                    diag_ctx["best_sim"],
                    diag_ctx["sec_name"],
                    diag_ctx["sec_sim"],
                    diag_ctx["margin"],
                    diag_ctx["det"],
                    diag_ctx["blur"],
                    diag_ctx["yaw"],
                )

        # 5. Select tracks due for heavy MediaPipe Pose refresh this frame
        pose_due_ids = self._select_pose_update_tracks(active_tracks, step)

        frame_observations = []

        # 6. Build observations, run budgeted BehaviourEngine, record attendance & timelines
        for student in active_tracks:
            tid = student.track_id
            x1, y1, x2, y2 = student.box
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            phone_nearby = any(
                x1 <= ((px1 + px2) // 2) <= x2 and y1 <= ((py1 + py2) // 2) <= y2
                for px1, py1, px2, py2 in phone_boxes
            )
            book_nearby = any(
                x1 <= ((bx1 + bx2) // 2) <= x2 and y1 <= ((by1 + by2) // 2) <= y2
                for bx1, by1, bx2, by2 in book_boxes
            )

            matched_student_id = self.track_to_student.get(tid)
            match_status = "UNKNOWN"
            is_verified = False
            identity_confidence = 0.0
            uncertainty_reason = track_uncertainty_reason.get(tid)

            if not matched_student_id:
                if tid in batch_matches:
                    cand_sid, sim_val, reason_or_ok = batch_matches[tid]
                    if cand_sid is not None and reason_or_ok == "VERIFIED":
                        matched_student_id = cand_sid
                        self.track_to_student[tid] = matched_student_id
                        self.track_identity_confidence[tid] = sim_val
                        self.track_to_unknown_label.pop(tid, None)
                        self.uncertain_tracks.pop(tid, None)
                        self._track_candidate_streak.pop(tid, None)
                        match_status = "VERIFIED"
                        is_verified = True
                        identity_confidence = sim_val
                    else:
                        uncertainty_reason = reason_or_ok
            else:
                is_verified = True
                match_status = "VERIFIED"
                identity_confidence = self.track_identity_confidence.get(tid, 0.0)

            # Prepare crop-relative SCRFD face hints to eliminate redundant MediaPipe face scans
            fdet = track_face_map.get(tid)
            face_box_in_crop: Optional[Tuple[int, int, int, int]] = None
            face_kps_crop: Optional[np.ndarray] = None
            face_absent_hint = False
            if fdet is not None:
                fx, fy, fw_f, fh_f = fdet["box"]
                cw, ch = max(1, x2 - x1), max(1, y2 - y1)
                rfx = max(0, fx - x1)
                rfy = max(0, fy - y1)
                rfw = min(cw - rfx, fw_f)
                rfh = min(ch - rfy, fh_f)
                if rfw >= 8 and rfh >= 8:
                    face_box_in_crop = (rfx, rfy, rfw, rfh)
                    face_kps_crop = fdet["kps"] - np.array([x1, y1], dtype=np.float32)
            elif scrfd_active:
                face_absent_hint = True

            run_heavy_pose = tid in pose_due_ids
            if run_heavy_pose:
                self._track_last_pose_step[tid] = step
                self._track_last_pose_box[tid] = list(student.box)

            obs = self.behaviour_engine.update_student(
                track_id=tid,
                student_crop=crop,
                phone_nearby=phone_nearby,
                book_nearby=book_nearby,
                delta_time_sec=frame_delta_sec,
                face_box_in_crop=face_box_in_crop,
                face_kps_5pt=face_kps_crop,
                face_absent_hint=face_absent_hint,
                run_heavy_pose=run_heavy_pose,
            )

            # Physical Attendance Logging (Strict 75% Rule)
            unknown_label: Optional[str] = None
            if matched_student_id and is_verified:
                self.track_to_unknown_label.pop(tid, None)
                self.attendance_engine.record_presence(
                    student_id=matched_student_id,
                    timestamp=timestamp,
                    is_verified_identity=True,
                    confidence=identity_confidence,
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
                        is_observable=obs.is_observable,
                    )
            else:
                if tid not in self.track_to_unknown_label:
                    self.track_to_unknown_label[tid] = f"Unknown {self._next_unknown_idx}"
                    self._next_unknown_idx += 1
                unknown_label = self.track_to_unknown_label[tid]

                track_info = self.uncertain_tracks.setdefault(
                    tid,
                    {
                        "track_id": tid,
                        "unknown_label": unknown_label,
                        "first_seen": timestamp,
                        "last_seen": timestamp,
                        "observations": 0,
                        "reason": uncertainty_reason or "UNKNOWN",
                    },
                )
                track_info["unknown_label"] = unknown_label
                track_info["last_seen"] = timestamp
                track_info["observations"] += 1
                if uncertainty_reason:
                    track_info["reason"] = uncertainty_reason

            profile = self.face_matcher.registry.get(matched_student_id) if matched_student_id else None
            frame_observations.append({
                "track_id": tid,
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
                "match_status": match_status,
            })

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        return {
            "frame_idx": frame_idx,
            "timestamp": timestamp,
            "latency_ms": round(latency_ms, 2),
            "frame_width": fw_frame,
            "frame_height": fh_frame,
            "active_students": len(active_tracks),
            "observations": frame_observations,
        }

    def benchmark_scaling(
        self,
        student_counts: List[int] = [5, 15, 30, 65],
        frames_per_benchmark: int = 5,
    ) -> Dict[str, Any]:
        """
        Benchmarks inference latency across 5, 15, 30, and 60-70 students.
        """
        logger.info("Executing ClassroomAI Scaling Benchmark...")
        benchmark_results = {}

        base_frame = np.full((720, 1280, 3), 200, dtype=np.uint8)

        for count in student_counts:
            test_frame = base_frame.copy()
            cols = 10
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
                "cpu_feasibility": "REAL_TIME" if fps >= 15 else "OFFLINE_BATCH",
            }
            logger.info(f"Benchmark [{count} students]: {avg_latency:.2f} ms ({fps} FPS on CPU)")

        return benchmark_results
