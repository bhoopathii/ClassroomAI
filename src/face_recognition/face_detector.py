"""
ClassroomAI - Face Detection & 5-Point Alignment Module
Locates faces inside detected student bounding boxes or full frames and aligns them
to the canonical 112x112 ArcFace 5-point template for InsightFace recognition.
"""

import logging
from typing import Any, Dict, Optional, Tuple
import cv2
import mediapipe as mp
import numpy as np

logger = logging.getLogger("ClassroomAI.FaceDetection")

# Standard InsightFace 112x112 5-point reference template
_ARCFACE_DST = np.array([
    [38.2946, 51.6963],  # Viewer-left eye
    [73.5318, 51.5014],  # Viewer-right eye
    [56.0252, 71.7366],  # Nose tip
    [41.5493, 92.3655],  # Viewer-left mouth corner
    [70.7299, 92.2041],  # Viewer-right mouth corner
], dtype=np.float32)


class FaceDetector:
    """
    Detects faces within student bounding boxes or entire frames and produces
    5-point affine-aligned 112x112 RGB crops for ArcFace feature extraction.
    """

    def __init__(self, min_face_size: Tuple[int, int] = (30, 30), min_detection_confidence: float = 0.4):
        self.min_face_size = min_face_size
        self._mp_face = mp.solutions.face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=min_detection_confidence,
        )
        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.35,
        )
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(cascade_path)
        if self.cascade.empty():
            logger.error("Failed to load OpenCV face Haar Cascade.")
        else:
            logger.info("FaceDetector initialized with MediaPipe FaceMesh 5-point alignment + Haar Cascade.")

    def close(self) -> None:
        """Release MediaPipe FaceDetection and FaceMesh resources."""
        for attr in ("_mp_face", "_face_mesh"):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
                setattr(self, attr, None)

    def _align_with_facemesh(self, rgb: np.ndarray) -> Optional[np.ndarray]:
        """Return 5-point affine-aligned 112x112 RGB face crop if landmarks are found."""
        h, w = rgb.shape[:2]
        if h < 20 or w < 20:
            return None
        res = self._face_mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None
        lms = res.multi_face_landmarks[0].landmark
        # Eye centers: midpoint of outer/inner corners (33+133)/2 and (362+263)/2
        # 1=nose tip, 61=viewer-left mouth, 291=viewer-right mouth
        le_x = (lms[33].x + lms[133].x) * 0.5 * w
        le_y = (lms[33].y + lms[133].y) * 0.5 * h
        re_x = (lms[362].x + lms[263].x) * 0.5 * w
        re_y = (lms[362].y + lms[263].y) * 0.5 * h
        src = np.array([
            [le_x, le_y],
            [re_x, re_y],
            [lms[1].x * w, lms[1].y * h],
            [lms[61].x * w, lms[61].y * h],
            [lms[291].x * w, lms[291].y * h],
        ], dtype=np.float32)
        M, _ = cv2.estimateAffinePartial2D(src, _ARCFACE_DST, method=cv2.LMEDS)
        if M is None:
            return None
        return cv2.warpAffine(rgb, M, (112, 112), borderValue=0.0)

    def detect_face_in_crop(
        self,
        student_crop: np.ndarray
    ) -> Optional[Dict[str, Any]]:
        """
        Locates and aligns the primary face within a student body crop or full photo.
        Returns:
            Dict containing 'face_crop' (112x112 RGB), 'box' (x, y, w, h), and 'is_fallback' (bool).
        """
        if student_crop is None or student_crop.size == 0:
            return None

        h, w = student_crop.shape[:2]
        if h < 20 or w < 20:
            return None

        rgb = cv2.cvtColor(student_crop, cv2.COLOR_BGR2RGB)

        # 1. Primary: MediaPipe Face Detection on padded crop (handles close-up webcams) + 5-point alignment
        pad = max(16, int(min(h, w) * 0.2))
        padded_rgb = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        ph, pw = padded_rgb.shape[:2]
        mp_res = self._mp_face.process(padded_rgb)
        if mp_res.detections:
            best_det = max(
                mp_res.detections,
                key=lambda d: d.location_data.relative_bounding_box.width * d.location_data.relative_bounding_box.height,
            )
            rbox = best_det.location_data.relative_bounding_box
            fx = max(0, int(rbox.xmin * pw) - pad)
            fy = max(0, int(rbox.ymin * ph) - pad)
            fw = min(w - fx, int(rbox.width * pw))
            fh = min(h - fy, int(rbox.height * ph))
            if fw >= 18 and fh >= 18:
                pad_x, pad_y = int(fw * 0.2), int(fh * 0.2)
                px1, py1 = max(0, fx - pad_x), max(0, fy - pad_y)
                px2, py2 = min(w, fx + fw + pad_x), min(h, fy + fh + pad_y)
                aligned = self._align_with_facemesh(rgb[py1:py2, px1:px2])
                if aligned is None:
                    aligned = cv2.resize(rgb[fy:fy + fh, fx:fx + fw], (112, 112), interpolation=cv2.INTER_LINEAR)
                return {
                    "face_crop": aligned,
                    "box": (fx, fy, fw, fh),
                    "is_fallback": False,
                }

        # 1b. Direct FaceMesh on upper 65% of crop (upscaled if small for classroom video)
        upper_fm = rgb[:max(20, int(h * 0.65)), :]
        if upper_fm.shape[1] < 200:
            scale = 200.0 / max(1, upper_fm.shape[1])
            upper_fm = cv2.resize(
                upper_fm,
                (200, max(20, int(upper_fm.shape[0] * scale))),
                interpolation=cv2.INTER_CUBIC,
            )
        aligned_direct = self._align_with_facemesh(upper_fm)
        if aligned_direct is not None:
            return {
                "face_crop": aligned_direct,
                "box": (0, 0, w, upper_fm.shape[0]),
                "is_fallback": False,
            }

        # 2. Secondary: OpenCV Haar Cascade on upper body region + 5-point alignment
        if not self.cascade.empty():
            gray = cv2.cvtColor(student_crop, cv2.COLOR_BGR2GRAY)
            upper_h = max(int(h * 0.60), min(h, 40))
            gray_upper = gray[:upper_h, :]

            faces = self.cascade.detectMultiScale(
                gray_upper,
                scaleFactor=1.1,
                minNeighbors=3,
                minSize=(20, 20)
            )

            if len(faces) > 0:
                faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
                fx, fy, fw, fh = faces[0]
                aligned = self._align_with_facemesh(rgb[fy:fy + fh, fx:fx + fw])
                if aligned is None:
                    aligned = cv2.resize(rgb[fy:fy + fh, fx:fx + fw], (112, 112), interpolation=cv2.INTER_LINEAR)
                return {
                    "face_crop": aligned,
                    "box": (fx, fy, fw, fh),
                    "is_fallback": False
                }

        # 3. Heuristic fallback (never used for automatic identity matching)
        fh_fallback = int(h * 0.28)
        fw_fallback = int(w * 0.55)
        fx_fallback = max(0, (w - fw_fallback) // 2)
        fy_fallback = max(0, int(h * 0.04))

        face_img = rgb[fy_fallback:fy_fallback + fh_fallback, fx_fallback:fx_fallback + fw_fallback]
        if face_img.size == 0:
            return None

        face_resized = cv2.resize(face_img, (112, 112), interpolation=cv2.INTER_LINEAR)
        return {
            "face_crop": face_resized,
            "box": (fx_fallback, fy_fallback, fw_fallback, fh_fallback),
            "is_fallback": True
        }
