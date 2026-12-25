"""
ClassroomAI - MediaPipe Face Mesh + solvePnP Head Pose Estimator
Estimates continuous 3D Euler angles (Pitch, Yaw, Roll) and mouth-opening cues
using MediaPipe Face Mesh landmarks and cv2.solvePnP, with fast 5-point PnP fallback
when SCRFD facial landmarks are supplied for small/distant classroom faces.
Returns direction="UNKNOWN" and is_valid=False when landmarks are unavailable.
IMPORTANT: Head direction and mouth-opening cues alone are NOT definitive proof
of cognitive attention or talking.
"""

import logging
from dataclasses import dataclass
from typing import Optional, Tuple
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

# Canonical 5-point 3D head coordinates for SCRFD landmarks:
# [viewer-left eye center, viewer-right eye center, nose tip, viewer-left mouth, viewer-right mouth]
_MODEL_5PT_3D = np.array([
    (-165.0, -170.0, 125.0),
    (165.0, -170.0, 125.0),
    (0.0, 0.0, 0.0),
    (-140.0, 150.0, 125.0),
    (140.0, 150.0, 125.0),
], dtype=np.float64)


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
    Estimates 3D head pose using MediaPipe Face Mesh (and optional 5-point SCRFD landmarks)
    with cv2.solvePnP.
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

    def _classify_angles(self, pitch: float, yaw: float) -> str:
        if pitch > self.pitch_down_threshold:
            return "LOOKING_DOWN"
        if yaw > self.yaw_turn_threshold:
            return "LOOKING_LEFT"
        if yaw < -self.yaw_turn_threshold:
            return "LOOKING_RIGHT"
        if pitch < -15.0:
            return "LOOKING_UP"
        return "FACING_FORWARD"

    def estimate_from_5pt(
        self,
        kps5: np.ndarray,
        img_w: int,
        img_h: int,
    ) -> HeadOrientation:
        """Estimate 3D Euler angles from 5 facial landmarks (eyes, nose, mouth corners) via solvePnP."""
        if kps5 is None or np.asarray(kps5).shape != (5, 2) or img_w < 16 or img_h < 16:
            return HeadOrientation(0.0, 0.0, 0.0, "UNKNOWN", 0.0, 0.0, False, False)

        image_points_2d = np.asarray(kps5, dtype=np.float64)
        focal_length = float(max(img_w, img_h))
        center = (img_w / 2.0, img_h / 2.0)
        camera_matrix = np.array(
            [
                [focal_length, 0.0, center[0]],
                [0.0, focal_length, center[1]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)
        pnp_flag = getattr(cv2, "SOLVEPNP_SQPNP", cv2.SOLVEPNP_ITERATIVE)
        success, rvec, tvec = cv2.solvePnP(
            _MODEL_5PT_3D,
            image_points_2d,
            camera_matrix,
            dist_coeffs,
            flags=pnp_flag,
        )
        if not success or float(tvec[2, 0]) <= 0.0:
            rvec_init = np.zeros((3, 1), dtype=np.float64)
            tvec_init = np.array([[0.0], [0.0], [1000.0]], dtype=np.float64)
            success, rvec, tvec = cv2.solvePnP(
                _MODEL_5PT_3D,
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
        pitch = float(np.clip(-angles[0], -60.0, 60.0))
        yaw = float(np.clip(angles[1], -75.0, 75.0))
        roll = float(np.clip(angles[2], -45.0, 45.0))
        direction = self._classify_angles(pitch, yaw)
        return HeadOrientation(
            pitch=round(pitch, 2),
            yaw=round(yaw, 2),
            roll=round(roll, 2),
            direction=direction,
            confidence=0.78,
            mouth_open_ratio=0.0,
            mouth_open=False,
            is_valid=True,
        )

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
                interpolation=cv2.INTER_LINEAR,
            )
        return face_crop

    def _solve_from_facemesh_landmarks(self, lms, w: int, h: int) -> HeadOrientation:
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
        pitch = float(np.clip(-angles[0], -60.0, 60.0))
        yaw = float(np.clip(angles[1], -75.0, 75.0))
        roll = float(np.clip(angles[2], -45.0, 45.0))

        up_lip = np.array([lms[_LM_UPPER_LIP].x * w, lms[_LM_UPPER_LIP].y * h])
        lo_lip = np.array([lms[_LM_LOWER_LIP].x * w, lms[_LM_LOWER_LIP].y * h])
        m_left = np.array([lms[_LM_MOUTH_LEFT_INNER].x * w, lms[_LM_MOUTH_LEFT_INNER].y * h])
        m_right = np.array([lms[_LM_MOUTH_RIGHT_INNER].x * w, lms[_LM_MOUTH_RIGHT_INNER].y * h])
        mouth_width = float(np.linalg.norm(m_right - m_left))
        mouth_height = float(np.linalg.norm(lo_lip - up_lip))
        mouth_open_ratio = round(mouth_height / max(1e-5, mouth_width), 3)
        mouth_open = bool(mouth_open_ratio >= self.mouth_open_threshold)

        return HeadOrientation(
            pitch=round(pitch, 2),
            yaw=round(yaw, 2),
            roll=round(roll, 2),
            direction=self._classify_angles(pitch, yaw),
            confidence=0.9,
            mouth_open_ratio=mouth_open_ratio,
            mouth_open=mouth_open,
            is_valid=True,
        )

    def estimate_from_crop(
        self,
        face_or_student_crop: np.ndarray,
        face_box_in_crop: Optional[Tuple[int, int, int, int]] = None,
        face_kps_5pt: Optional[np.ndarray] = None,
        face_absent_hint: bool = False,
    ) -> HeadOrientation:
        """
        Estimate 3D head orientation and mouth-opening cue from a BGR image crop.
        When `face_box_in_crop` / `face_kps_5pt` or `face_absent_hint` are provided from
        full-frame face detection, avoids redundant multi-pass scanning.
        Returns is_valid=False and direction="UNKNOWN" when no landmarks are available.
        """
        if face_or_student_crop is None or face_or_student_crop.size == 0:
            return HeadOrientation(0.0, 0.0, 0.0, "UNKNOWN", 0.0, 0.0, False, False)

        h, w = face_or_student_crop.shape[:2]
        if h < 20 or w < 20:
            return HeadOrientation(0.0, 0.0, 0.0, "UNKNOWN", 0.0, 0.0, False, False)

        # Fast path when full-frame SCRFD already detected the face in this crop
        if face_box_in_crop is not None:
            fx, fy, fw, fh = face_box_in_crop
            # On small/mid classroom faces (< 65px), 5-point solvePnP avoids expensive FaceMesh passes
            if fw < 65 and fh < 65 and face_kps_5pt is not None:
                return self.estimate_from_5pt(face_kps_5pt, w, h)

            pad_x, pad_y = max(6, int(fw * 0.28)), max(6, int(fh * 0.28))
            px1, py1 = max(0, fx - pad_x), max(0, fy - pad_y)
            px2, py2 = min(w, fx + fw + pad_x), min(h, fy + fh + pad_y)
            roi_bgr = face_or_student_crop[py1:py2, px1:px2]
            if roi_bgr.size > 0 and self._face_mesh is not None:
                roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
                if roi_rgb.shape[1] < 160:
                    scale = 160.0 / max(1, roi_rgb.shape[1])
                    roi_rgb = cv2.resize(
                        roi_rgb,
                        (160, max(24, int(roi_rgb.shape[0] * scale))),
                        interpolation=cv2.INTER_LINEAR,
                    )
                res = self._face_mesh.process(roi_rgb)
                if res.multi_face_landmarks:
                    rh, rw = roi_rgb.shape[:2]
                    return self._solve_from_facemesh_landmarks(res.multi_face_landmarks[0].landmark, rw, rh)

            if face_kps_5pt is not None:
                return self.estimate_from_5pt(face_kps_5pt, w, h)
            return HeadOrientation(0.0, 0.0, 0.0, "UNKNOWN", 0.0, 0.0, False, False)

        # Fast skip when full-frame SCRFD already scanned the image and found no visible face in this crop
        if face_absent_hint:
            return HeadOrientation(0.0, 0.0, 0.0, "UNKNOWN", 0.0, 0.0, False, False)

        rgb = (
            cv2.cvtColor(face_or_student_crop, cv2.COLOR_BGR2RGB)
            if len(face_or_student_crop.shape) == 3
            else cv2.cvtColor(face_or_student_crop, cv2.COLOR_GRAY2RGB)
        )

        results = self._face_mesh.process(rgb)
        if not results.multi_face_landmarks and not face_absent_hint:
            detected_face = self._detect_padded_face_crop(rgb)
            if detected_face is not None:
                results = self._face_mesh.process(detected_face)
                if results.multi_face_landmarks:
                    h, w = detected_face.shape[:2]

        if not results.multi_face_landmarks and not face_absent_hint:
            uh = max(24, int(h * 0.55))
            upper = rgb[:uh, :]
            if upper.shape[1] < 240:
                scale = 240.0 / max(1, upper.shape[1])
                upper = cv2.resize(
                    upper,
                    (240, max(24, int(upper.shape[0] * scale))),
                    interpolation=cv2.INTER_LINEAR,
                )
            pad = max(12, int(min(upper.shape[0], upper.shape[1]) * 0.15))
            padded_rgb = cv2.copyMakeBorder(
                upper, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0)
            )
            results = self._face_mesh.process(padded_rgb)
            if not results.multi_face_landmarks:
                return HeadOrientation(0.0, 0.0, 0.0, "UNKNOWN", 0.0, 0.0, False, False)
            h, w = padded_rgb.shape[:2]

        if not results.multi_face_landmarks:
            return HeadOrientation(0.0, 0.0, 0.0, "UNKNOWN", 0.0, 0.0, False, False)

        return self._solve_from_facemesh_landmarks(results.multi_face_landmarks[0].landmark, w, h)
