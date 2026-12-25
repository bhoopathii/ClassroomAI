"""
ClassroomAI - Multi-Model Behaviour Fusion Engine
Blends TSM temporal video sequence predictions with XGBoost structured classification.
Enforces that behaviour observations are experimental estimates, never psychological measurements.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple, Any
import numpy as np

from .tsm_model import TSMBehaviourClassifier, BEHAVIOUR_CLASSES
from .xgboost_classifier import XGBoostBehaviourClassifier
from ..pose.feature_extractor import ClassroomFeatureExtractor
from ..pose.head_pose import HeadOrientation
from ..pose.mediapipe_analyzer import _invalid_posture

logger = logging.getLogger("ClassroomAI.BehaviourEngine")


@dataclass
class BehaviourObservation:
    """Represents a student's observable visible classroom behaviour at a given moment."""
    track_id: int
    primary_behaviour: str
    confidence: float
    tsm_prediction: str
    xgboost_prediction: str
    is_observable: bool = True
    details: Dict[str, Any] = field(default_factory=dict)
    disclaimer: str = (
        "Experimental observable activity estimate; XGBoost weights are synthetic/unvalidated "
        "and do not measure mental attention or definitive behaviour."
    )


class BehaviourEngine:
    """
    Synchronizes structured pose/head-pose features with XGBoost classification
    (and optional TSM when genuinely trained weights are available).
    """

    def __init__(self, tsm_weight: float = 0.0, xgb_weight: float = 1.0):
        self.tsm_weight = tsm_weight
        self.xgb_weight = xgb_weight

        self.feature_extractor = ClassroomFeatureExtractor()
        self.tsm_classifier = TSMBehaviourClassifier() if tsm_weight > 0.0 else None
        self.xgb_classifier = XGBoostBehaviourClassifier()

        # Cumulative observation durations per track_id:
        # track_id -> {behaviour_class: total_observed_seconds}
        self.behaviour_durations: Dict[int, Dict[str, float]] = {}
        # Per-track cached pose/head features so high student counts stay fast across frames
        self._cached_track_features: Dict[int, Dict[str, Any]] = {}

    def prune_track(self, track_id: int) -> None:
        """Remove cached per-track behaviour feature state when ByteTrack prunes a track."""
        self._cached_track_features.pop(track_id, None)

    def update_student(
        self,
        track_id: int,
        student_crop: np.ndarray,
        phone_nearby: bool = False,
        book_nearby: bool = False,
        delta_time_sec: float = 0.033,
        face_box_in_crop: Optional[Tuple[int, int, int, int]] = None,
        face_kps_5pt: Optional[np.ndarray] = None,
        face_absent_hint: bool = False,
        run_heavy_pose: bool = True,
    ) -> BehaviourObservation:
        """
        Updates behaviour observation for a tracked student.

        Args:
            track_id: Temporary student track ID
            student_crop: BGR student image crop
            phone_nearby: Contextual flag if mobile phone is detected near the student
            book_nearby: Contextual flag if book is detected near the student
            delta_time_sec: Frame time interval in seconds (e.g. 1/30 = 0.033)
            face_box_in_crop: Pre-detected (x, y, w, h) face box inside student_crop
            face_kps_5pt: Pre-detected 5 facial landmarks (eyes, nose, mouth) in crop coords
            face_absent_hint: True if full-frame detector confirmed no visible face in crop
            run_heavy_pose: When False and cached posture exists for track_id, reuses cached
                upper-body pose while updating head orientation (if 5-pt available) and object cues.

        Returns:
            BehaviourObservation instance
        """
        if student_crop is None or student_crop.size == 0:
            return BehaviourObservation(
                track_id=track_id,
                primary_behaviour="other_or_unknown",
                confidence=0.0,
                tsm_prediction="other_or_unknown",
                xgboost_prediction="other_or_unknown",
                is_observable=False,
            )

        # 1. TSM disabled by default until genuinely trained weights exist
        if self.tsm_classifier is not None and self.tsm_weight > 0.0:
            self.tsm_classifier.push_frame(track_id, student_crop)
            tsm_class, _tsm_conf, _tsm_probs = self.tsm_classifier.predict_behaviour(track_id)
        else:
            tsm_class = "disabled_untrained"

        # 2. Extract or reuse cached MediaPipe Pose & HeadPose features (or fast 5-pt seed on frame 1 when throttled)
        cached = self._cached_track_features.get(track_id)
        if run_heavy_pose or (cached is None and face_kps_5pt is None and not face_absent_hint):
            features = self.feature_extractor.extract_features(
                student_crop,
                phone_nearby=phone_nearby,
                face_box_in_crop=face_box_in_crop,
                face_kps_5pt=face_kps_5pt,
                face_absent_hint=face_absent_hint,
            )
            self._cached_track_features[track_id] = {
                "head_orientation": features["head_orientation"],
                "posture": features["posture"],
            }
        else:
            if cached is not None:
                head_orient_cached = cached["head_orientation"]
                posture_cached = cached["posture"]
            else:
                head_orient_cached = HeadOrientation(0.0, 0.0, 0.0, "UNKNOWN", 0.0, 0.0, False, False)
                posture_cached = _invalid_posture()
            # Ultra-fast (~0.1 ms) head orientation refresh from 5-pt SCRFD landmarks when available
            if face_kps_5pt is not None:
                ch, cw = student_crop.shape[:2]
                fast_ho = self.feature_extractor.head_pose_estimator.estimate_from_5pt(face_kps_5pt, cw, ch)
                if fast_ho.is_valid:
                    head_orient_cached = fast_ho
            features = ClassroomFeatureExtractor.build_feature_dict(
                head_orient_cached,
                posture_cached,
                phone_nearby=phone_nearby,
            )

        head_orient = features["head_orientation"]
        posture = features["posture"]
        is_observable = bool(head_orient.is_valid or posture.is_valid or phone_nearby)

        if not is_observable:
            if track_id not in self.behaviour_durations:
                self.behaviour_durations[track_id] = {c: 0.0 for c in BEHAVIOUR_CLASSES}
            self.behaviour_durations[track_id]["other_or_unknown"] += delta_time_sec
            return BehaviourObservation(
                track_id=track_id,
                primary_behaviour="other_or_unknown",
                confidence=0.0,
                tsm_prediction=tsm_class,
                xgboost_prediction="unobservable",
                is_observable=False,
                details={
                    "head_direction": head_orient.direction,
                    "pose_valid": posture.is_valid,
                    "head_valid": head_orient.is_valid,
                    "mouth_open_ratio": head_orient.mouth_open_ratio,
                    "mouth_open": head_orient.mouth_open,
                    "model_validation_status": "UNVALIDATED_SYNTHETIC_XGBOOST",
                },
            )

        xgb_class, _xgb_conf, _xgb_probs = self.xgb_classifier.predict(features["vector"])

        # 3. Classify using verified MediaPipe Pose + FaceMesh + YOLO object cues.
        # Do NOT let unvalidated synthetic XGBoost override genuine landmark observations.
        facing_up_or_forward = head_orient.is_valid and head_orient.pitch < 20.0
        if phone_nearby:
            primary_behaviour = "using_mobile_phone"
            confidence = 0.85
        elif posture.hand_raised:
            primary_behaviour = "raising_hand"
            confidence = max(0.75, posture.hand_raised_confidence)
        elif (
            (posture.hands_near_desk or book_nearby)
            and (posture.head_down or (head_orient.is_valid and 10.0 <= head_orient.pitch < 35.0))
            and (not head_orient.is_valid or abs(head_orient.yaw) < 38.0)
        ):
            primary_behaviour = "writing"
            confidence = 0.78
        elif (
            head_orient.is_valid and head_orient.pitch >= 28.0 and not posture.hands_near_desk and not book_nearby
        ) or (
            posture.head_down and not facing_up_or_forward and not posture.hands_near_desk and not book_nearby
        ):
            primary_behaviour = "head_down_posture"
            confidence = 0.82
        elif head_orient.is_valid and head_orient.direction in ("LOOKING_LEFT", "LOOKING_RIGHT"):
            primary_behaviour = "looking_away"
            confidence = 0.80
        elif posture.hands_near_face and not posture.head_down:
            primary_behaviour = "head_resting_on_hand"
            confidence = 0.75
        elif head_orient.is_valid and head_orient.direction in ("FACING_FORWARD", "LOOKING_UP"):
            primary_behaviour = "facing_teaching_area"
            confidence = 0.85
        elif posture.is_valid and posture.nose_visible and not posture.head_down:
            primary_behaviour = "facing_teaching_area"
            confidence = 0.72
        else:
            primary_behaviour = "other_or_unknown"
            confidence = 0.0

        # 4. Accumulate observation durations
        if track_id not in self.behaviour_durations:
            self.behaviour_durations[track_id] = {c: 0.0 for c in BEHAVIOUR_CLASSES}
        self.behaviour_durations[track_id][primary_behaviour] += delta_time_sec

        return BehaviourObservation(
            track_id=track_id,
            primary_behaviour=primary_behaviour,
            confidence=confidence,
            tsm_prediction=tsm_class,
            xgboost_prediction=xgb_class,
            is_observable=True,
            details={
                "head_direction": head_orient.direction,
                "pitch": head_orient.pitch,
                "yaw": head_orient.yaw,
                "roll": head_orient.roll,
                "pose_valid": posture.is_valid,
                "head_valid": head_orient.is_valid,
                "hand_raised": posture.hand_raised,
                "hands_near_desk": posture.hands_near_desk,
                "hands_near_face": posture.hands_near_face,
                "mouth_open_ratio": head_orient.mouth_open_ratio,
                "mouth_open": head_orient.mouth_open,
                "model_validation_status": "UNVALIDATED_SYNTHETIC_XGBOOST",
            },
        )

    def get_summary_for_track(self, track_id: int) -> Dict[str, float]:
        """Return cumulative observation duration in seconds for each activity class."""
        return self.behaviour_durations.get(track_id, {c: 0.0 for c in BEHAVIOUR_CLASSES})

    def close(self) -> None:
        """Release feature extractor resources and clear temporal buffers."""
        self.feature_extractor.close()
        self._cached_track_features.clear()
        if self.tsm_classifier is not None:
            self.tsm_classifier.buffers.clear()
