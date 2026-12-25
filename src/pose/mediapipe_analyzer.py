"""
ClassroomAI - MediaPipe Upper-Body Posture Analyzer
Extracts genuine upper-body pose landmarks using MediaPipe Pose:
- Shoulder lateral tilt
- Torso inclination
- Wrist-above-shoulder (hand raising)
- Hands near desk (lower torso / hip-wrist proximity)
- Hands near face (wrist-to-nose/ear proximity)
Returns is_valid=False when required landmarks are unavailable rather than guessing.
"""

import math
import logging
from dataclasses import dataclass
import cv2
import mediapipe as mp
import numpy as np

logger = logging.getLogger("ClassroomAI.Posture")

# MediaPipe Pose landmark indices
_NOSE = 0
_LEFT_EAR = 7
_RIGHT_EAR = 8
_LEFT_SHOULDER = 11
_RIGHT_SHOULDER = 12
_LEFT_WRIST = 15
_RIGHT_WRIST = 16
_LEFT_HIP = 23
_RIGHT_HIP = 24


@dataclass
class PostureFeatures:
    """Quantitative upper-body posture metrics from MediaPipe Pose."""
    shoulder_tilt_deg: float      # Shoulder lateral tilt
    torso_inclination_deg: float  # Forward/lateral upper-body inclination
    hand_raised: bool             # Wrist raised above shoulder line
    hand_raised_confidence: float
    hands_near_desk: bool         # Wrists positioned near or below hip/desk level
    hands_near_face: bool         # Wrist positioned near nose/ear region
    head_down: bool = False       # Nose dropped to/near shoulder line (sleeping/head down)
    nose_visible: bool = False    # True when face/nose is visible (not turned away)
    is_valid: bool = True


def _invalid_posture() -> PostureFeatures:
    return PostureFeatures(
        shoulder_tilt_deg=0.0,
        torso_inclination_deg=0.0,
        hand_raised=False,
        hand_raised_confidence=0.0,
        hands_near_desk=False,
        hands_near_face=False,
        is_valid=False,
    )


class PostureAnalyzer:
    """
    MediaPipe Pose upper-body analyzer for CPU execution.
    """

    def __init__(self, min_detection_confidence: float = 0.35, min_visibility: float = 0.20):
        self.min_visibility = min_visibility
        self._mp_pose = mp.solutions.pose
        self._pose = self._mp_pose.Pose(
            static_image_mode=True,
            model_complexity=0,
            enable_segmentation=False,
            min_detection_confidence=min_detection_confidence,
        )
        logger.info("PostureAnalyzer initialized with MediaPipe Pose (model_complexity=0).")

    def _is_visible(self, lm) -> bool:
        return getattr(lm, "visibility", 0.0) >= self.min_visibility

    def close(self) -> None:
        """Release MediaPipe Pose resources."""
        if getattr(self, "_pose", None) is not None:
            try:
                self._pose.close()
            except Exception:
                pass
            self._pose = None

    def analyze_student_crop(self, crop: np.ndarray) -> PostureFeatures:
        """
        Analyzes upper-body posture cues from a BGR student bounding box crop.
        Returns is_valid=False if shoulder landmarks are not reliably detected.
        """
        if crop is None or crop.size == 0 or crop.shape[0] < 20 or crop.shape[1] < 20:
            return _invalid_posture()

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        if rgb.shape[1] < 160:
            scale = 160.0 / max(1, rgb.shape[1])
            rgb = cv2.resize(
                rgb,
                (160, max(32, int(rgb.shape[0] * scale))),
                interpolation=cv2.INTER_LINEAR,
            )
        results = self._pose.process(rgb)
        if not results.pose_landmarks:
            return _invalid_posture()

        lms = results.pose_landmarks.landmark
        l_sh = lms[_LEFT_SHOULDER]
        r_sh = lms[_RIGHT_SHOULDER]

        # Require both shoulders to be visible; do not guess if missing
        if not (self._is_visible(l_sh) and self._is_visible(r_sh)):
            return _invalid_posture()

        # 1. Shoulder tilt (degrees)
        dx_sh = r_sh.x - l_sh.x
        dy_sh = r_sh.y - l_sh.y
        shoulder_tilt_deg = round(float(np.clip(math.degrees(math.atan2(dy_sh, max(1e-5, abs(dx_sh)))), -45.0, 45.0)), 2)

        shoulder_mid_y = (l_sh.y + r_sh.y) / 2.0
        shoulder_mid_x = (l_sh.x + r_sh.x) / 2.0
        shoulder_width = max(1e-4, math.hypot(dx_sh, dy_sh))

        # 2. Torso inclination using hip midpoint when hips are visible
        l_hip = lms[_LEFT_HIP]
        r_hip = lms[_RIGHT_HIP]
        if self._is_visible(l_hip) and self._is_visible(r_hip):
            hip_mid_x = (l_hip.x + r_hip.x) / 2.0
            hip_mid_y = (l_hip.y + r_hip.y) / 2.0
            torso_inclination_deg = round(
                float(np.clip(math.degrees(math.atan2(abs(shoulder_mid_x - hip_mid_x), max(1e-5, abs(hip_mid_y - shoulder_mid_y)))), 0.0, 45.0)),
                2,
            )
        else:
            torso_inclination_deg = 0.0

        # 3. Wrist measurements (hand raised, hands near desk, hands near face)
        l_wr = lms[_LEFT_WRIST]
        r_wr = lms[_RIGHT_WRIST]
        nose = lms[_NOSE]
        l_ear = lms[_LEFT_EAR]
        r_ear = lms[_RIGHT_EAR]

        hand_raised = False
        hand_raised_conf = 0.0
        hands_near_desk = False
        hands_near_face = False
        nose_visible = bool(getattr(nose, "visibility", 0.0) >= 0.5)
        # Head down: nose drops genuinely close to or below the shoulder line
        head_down = bool(
            self._is_visible(nose) and nose.y >= (shoulder_mid_y - 0.05 * shoulder_width)
        )

        visible_wrists = [w for w in (l_wr, r_wr) if getattr(w, "visibility", 0.0) >= 0.5]
        for wr in visible_wrists:
            # In image coordinates, smaller y = higher in frame
            if wr.y < (shoulder_mid_y - 0.12 * shoulder_width):
                hand_raised = True
                hand_raised_conf = max(hand_raised_conf, round(float(np.clip(wr.visibility, 0.0, 1.0)), 3))

            # Hands near desk: wrist below shoulder line (independent of head_down so writing is detected)
            if wr.y > (shoulder_mid_y + 0.20 * shoulder_width):
                hands_near_desk = True

            # Hands near face: wrist close to visible nose or ears
            for head_lm in (nose, l_ear, r_ear):
                if self._is_visible(head_lm):
                    dist = math.hypot(wr.x - head_lm.x, wr.y - head_lm.y)
                    if dist < 0.45 * shoulder_width:
                        hands_near_face = True

        return PostureFeatures(
            shoulder_tilt_deg=shoulder_tilt_deg,
            torso_inclination_deg=torso_inclination_deg,
            hand_raised=hand_raised,
            hand_raised_confidence=hand_raised_conf,
            hands_near_desk=hands_near_desk,
            hands_near_face=hands_near_face,
            head_down=head_down,
            nose_visible=nose_visible,
            is_valid=True,
        )
