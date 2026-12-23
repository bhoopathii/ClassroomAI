"""
ClassroomAI - MediaPipe Face Mesh + solvePnP Head Pose Estimator
Estimates continuous 3D Euler angles (Pitch, Yaw, Roll) and mouth-opening cues
using MediaPipe Face Mesh landmarks and cv2.solvePnP.
Returns direction="UNKNOWN" and is_valid=False when landmarks are unavailable.
IMPORTANT: Head direction and mouth-opening cues alone are NOT definitive proof
of cognitive attention or talking.
"""

import logging
from dataclasses import dataclass
import cv2
import mediapipe as mp
import numpy as np

logger = logging.getLogger("ClassroomAI.HeadPose")

# MediaPipe Face Mesh landmark indices for 6-point 3D PnP head pose
_LM_NOSE_TIP = 1
_LM_CHIN = 152
_LM_LEFT_EYE_OUTER = 263
_LM_RIGHT_EYE_OUTER = 33
_LM_LEFT_MOUTH = 287
_LM_RIGHT_MOUTH = 57

# Inner lip and mouth corner landmarks for mouth-opening cue
_LM_UPPER_LIP = 13
_LM_LOWER_LIP = 14
_LM_MOUTH_LEFT_INNER = 78
_LM_MOUTH_RIGHT_INNER = 308


@dataclass
class HeadOrientation:
    """Euler angles in degrees, categorical orientation, and mouth-opening cue."""
    pitch: float  # Up (-) / Down (+)
    yaw: float    # Right (-) / Left (+)
    roll: float   # Tilt
    direction: str  # "FACING_FORWARD", "LOOKING_DOWN", "LOOKING_LEFT", "LOOKING_RIGHT", "LOOKING_UP", "UNKNOWN"
    confidence: float
    mouth_open_ratio: float = 0.0
    mouth_open: bool = False
    is_valid: bool = False


class HeadPoseEstimator:
    """
    Estimates 3D head pose using MediaPipe Face Mesh and cv2.solvePnP.
    """

    def __init__(
        self,
        pitch_down_threshold: float = 28.0,
        yaw_turn_threshold: float = 30.0,
        mouth_open_threshold: float = 0.25,
        min_detection_confidence: float = 0.4,
    ):
        self.pitch_down_threshold = pitch_down_threshold
        self.yaw_turn_threshold = yaw_turn_threshold
        self.mouth_open_threshold = mouth_open_threshold

        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=min_detection_confidence,
        )
        self._face_detection = mp.solutions.face_detection.FaceDetection(
            model_selection=1,
            min_detection_confidence=min_detection_confidence,
        )
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(cascade_path)

        # Camera-aligned 3D facial landmark model points (+X right in image, +Y down, +Z behind nose)
        self.model_points_3d = np.array([
            (0.0, 0.0, 0.0),          # Nose tip (1)
            (0.0, 330.0, 65.0),       # Chin (152)
            (225.0, -170.0, 135.0),   # Left eye outer corner (263, +X right in image)
            (-225.0, -170.0, 135.0),  # Right eye outer corner (33, -X left in image)
            (150.0, 150.0, 125.0),    # Left mouth corner (287)
            (-150.0, 150.0, 125.0),   # Right mouth corner (57)
        ], dtype=np.float64)

    def close(self) -> None:
        """Release MediaPipe FaceMesh and FaceDetection resources."""
        for attr in ("_face_mesh", "_face_detection"):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
                setattr(self, attr, None)

    def _detect_padded_face_crop(self, rgb: np.ndarray):
        """Locate the primary face via MediaPipe FaceDetection or Haar Cascade and return a padded RGB crop."""
        h, w = rgb.shape[:2]
        fx = fy = fw = fh = 0
        found = False

        if self._face_detection is not None:
            for pad_px in (0, max(16, int(min(h, w) * 0.2)) if min(h, w) < 200 else 0):
                if pad_px > 0:
                    det_img = cv2.copyMakeBorder(
                        rgb, pad_px, pad_px, pad_px, pad_px, cv2.BORDER_CONSTANT, value=(0, 0, 0)
                    )
                else:
                    det_img = rgb
                dh, dw = det_img.shape[:2]
                det_res = self._face_detection.process(det_img)
                if det_res.detections:
                    best_det = max(
                        det_res.detections,
                        key=lambda d: d.location_data.relative_bounding_box.width * d.location_data.relative_bounding_box.height,
                    )
                    rbox = best_det.location_data.relative_bounding_box
                    fx = max(0, int(rbox.xmin * dw) - pad_px)
                    fy = max(0, int(rbox.ymin * dh) - pad_px)
                    fw = min(w - fx, int(rbox.width * dw))
                    fh = min(h - fy, int(rbox.height * dh))
                    found = fw >= 18 and fh >= 18
                    if found:
                        break
                if min(h, w) >= 200:
                    break

        if not found and getattr(self, "_cascade", None) is not None and not self._cascade.empty():
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            faces = self._cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(20, 20))
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda f: int(f[2]) * int(f[3]))
                found = fw >= 18 and fh >= 18

        if not found:
            return None

        pad_x, pad_y = int(fw * 0.25), int(fh * 0.25)
        px1, py1 = max(0, fx - pad_x), max(0, fy - pad_y)
        px2, py2 = min(w, fx + fw + pad_x), min(h, fy + fh + pad_y)
        face_crop = rgb[py1:py2, px1:px2]
        if face_crop.size == 0:
            return None
        if face_crop.shape[1] < 160:
            scale = 160.0 / max(1, face_crop.shape[1])
            face_crop = cv2.resize(
                face_crop,
                (160, max(24, int(face_crop.shape[0] * scale))),
                interpolation=cv2.INTER_CUBIC,
            )
        return face_crop

    def estimate_from_crop(self, face_or_student_crop: np.ndarray) -> HeadOrientation:
        """
        Estimate 3D head orientation and mouth-opening cue from a BGR image crop.
        Returns is_valid=False and direction="UNKNOWN" when Face Mesh detects no landmarks.
        """
        if face_or_student_crop is None or face_or_student_crop.size == 0:
            return HeadOrientation(0.0, 0.0, 0.0, "UNKNOWN", 0.0, 0.0, False, False)

        h, w = face_or_student_crop.shape[:2]
        if h < 20 or w < 20:
            return HeadOrientation(0.0, 0.0, 0.0, "UNKNOWN", 0.0, 0.0, False, False)

        rgb = (
            cv2.cvtColor(face_or_student_crop, cv2.COLOR_BGR2RGB)
            if len(face_or_student_crop.shape) == 3
            else cv2.cvtColor(face_or_student_crop, cv2.COLOR_GRAY2RGB)
        )

        results = self._face_mesh.process(rgb)
        if not results.multi_face_landmarks:
            # Retry using FaceDetection to isolate the face inside full/medium student crops
            detected_face = self._detect_padded_face_crop(rgb)
            if detected_face is not None:
                results = self._face_mesh.process(detected_face)
                if results.multi_face_landmarks:
                    h, w = detected_face.shape[:2]

        if not results.multi_face_landmarks:
            # Retry on upper 55% (head region) upscaled for wide-angle classroom CCTV crops
            uh = max(24, int(h * 0.55))
            upper = rgb[:uh, :]
            if upper.shape[1] < 240:
                scale = 240.0 / max(1, upper.shape[1])
                upper = cv2.resize(
                    upper,
                    (240, max(24, int(upper.shape[0] * scale))),
                    interpolation=cv2.INTER_CUBIC,
                )
            pad = max(12, int(min(upper.shape[0], upper.shape[1]) * 0.15))
            padded_rgb = cv2.copyMakeBorder(
                upper, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0)
            )
            results = self._face_mesh.process(padded_rgb)
            if not results.multi_face_landmarks:
                return HeadOrientation(0.0, 0.0, 0.0, "UNKNOWN", 0.0, 0.0, False, False)
            h, w = padded_rgb.shape[:2]

        lms = results.multi_face_landmarks[0].landmark
        pnp_indices = [
            _LM_NOSE_TIP,
            _LM_CHIN,
            _LM_LEFT_EYE_OUTER,
            _LM_RIGHT_EYE_OUTER,
            _LM_LEFT_MOUTH,
            _LM_RIGHT_MOUTH,
        ]
        image_points_2d = np.array(
            [(lms[idx].x * w, lms[idx].y * h) for idx in pnp_indices],
            dtype=np.float64,
        )

        focal_length = float(w)
        center = (w / 2.0, h / 2.0)
        camera_matrix = np.array(
            [
                [focal_length, 0.0, center[0]],
                [0.0, focal_length, center[1]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        # Use SQPNP first to avoid ITERATIVE converging to mirrored tvec.z < 0 behind camera
        pnp_flag = getattr(cv2, "SOLVEPNP_SQPNP", cv2.SOLVEPNP_ITERATIVE)
        success, rvec, tvec = cv2.solvePnP(
            self.model_points_3d,
            image_points_2d,
            camera_matrix,
            dist_coeffs,
            flags=pnp_flag,
        )
        if (not success or float(tvec[2, 0]) <= 0.0) and pnp_flag != cv2.SOLVEPNP_ITERATIVE:
            rvec_init = np.zeros((3, 1), dtype=np.float64)
            tvec_init = np.array([[0.0], [0.0], [1000.0]], dtype=np.float64)
            success, rvec, tvec = cv2.solvePnP(
                self.model_points_3d,
                image_points_2d,
                camera_matrix,
                dist_coeffs,
                rvec=rvec_init,
                tvec=tvec_init,
                useExtrinsicGuess=True,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
        if not success or float(tvec[2, 0]) <= 0.0:
            return HeadOrientation(0.0, 0.0, 0.0, "UNKNOWN", 0.0, 0.0, False, False)

        rmat, _ = cv2.Rodrigues(rvec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
        # Negate angles[0] so looking down is positive (+pitch) and looking up is negative (-pitch)
        pitch = float(np.clip(-angles[0], -60.0, 60.0))
        yaw = float(np.clip(angles[1], -75.0, 75.0))
        roll = float(np.clip(angles[2], -45.0, 45.0))

        # Mouth-opening measurement as a possible talking cue (not a definitive classification)
        up_lip = np.array([lms[_LM_UPPER_LIP].x * w, lms[_LM_UPPER_LIP].y * h])
        lo_lip = np.array([lms[_LM_LOWER_LIP].x * w, lms[_LM_LOWER_LIP].y * h])
        m_left = np.array([lms[_LM_MOUTH_LEFT_INNER].x * w, lms[_LM_MOUTH_LEFT_INNER].y * h])
        m_right = np.array([lms[_LM_MOUTH_RIGHT_INNER].x * w, lms[_LM_MOUTH_RIGHT_INNER].y * h])
        mouth_width = float(np.linalg.norm(m_right - m_left))
        mouth_height = float(np.linalg.norm(lo_lip - up_lip))
        mouth_open_ratio = round(mouth_height / max(1e-5, mouth_width), 3)
        mouth_open = bool(mouth_open_ratio >= self.mouth_open_threshold)

        if pitch > self.pitch_down_threshold:
            direction = "LOOKING_DOWN"
        elif yaw > self.yaw_turn_threshold:
            direction = "LOOKING_LEFT"
        elif yaw < -self.yaw_turn_threshold:
            direction = "LOOKING_RIGHT"
        elif pitch < -15.0:
            direction = "LOOKING_UP"
        else:
            direction = "FACING_FORWARD"

        return HeadOrientation(
            pitch=round(pitch, 2),
            yaw=round(yaw, 2),
            roll=round(roll, 2),
            direction=direction,
            confidence=0.9,
            mouth_open_ratio=mouth_open_ratio,
            mouth_open=mouth_open,
            is_valid=True,
        )
