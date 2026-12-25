"""
ClassroomAI - Face Detection & 5-Point Alignment Module
Locates faces via InsightFace SCRFD (det_500m.onnx) in full classroom frames or student crops,
with MediaPipe/Haar fallback, and aligns 5 facial landmarks via Umeyama similarity transform
to the canonical 112x112 ArcFace template for w600k_mbf.onnx recognition.
"""

import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

logger = logging.getLogger("ClassroomAI.FaceDetection")

# Standard InsightFace 112x112 5-point reference template (viewer-left/right)
_ARCFACE_DST = np.array([
    [38.2946, 51.6963],  # Viewer-left eye
    [73.5318, 51.5014],  # Viewer-right eye
    [56.0252, 71.7366],  # Nose tip
    [41.5493, 92.3655],  # Viewer-left mouth corner
    [70.7299, 92.2041],  # Viewer-right mouth corner
], dtype=np.float32)

_SCRFD_SESSION_LOCK = threading.Lock()
_SCRFD_SESSION_CACHE: Dict[str, Any] = {}


def _get_scrfd_session(onnx_path: Path):
    """Return a cached thread-safe ONNX Runtime session for det_500m.onnx."""
    if not ONNX_AVAILABLE or not onnx_path.exists():
        return None
    key = str(onnx_path.resolve())
    with _SCRFD_SESSION_LOCK:
        if key not in _SCRFD_SESSION_CACHE:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.log_severity_level = 3
            _SCRFD_SESSION_CACHE[key] = ort.InferenceSession(
                key,
                opts,
                providers=["CPUExecutionProvider"],
            )
        return _SCRFD_SESSION_CACHE[key]


def _umeyama_similarity_2d(src: np.ndarray, dst: np.ndarray) -> Optional[np.ndarray]:
    """Compute exact least-squares 2D similarity matrix (2x3) from 5 landmarks."""
    src_f = np.asarray(src, dtype=np.float64)
    dst_f = np.asarray(dst, dtype=np.float64)
    if src_f.shape != (5, 2) or dst_f.shape != (5, 2):
        return None
    num = src_f.shape[0]
    src_mean = src_f.mean(axis=0)
    dst_mean = dst_f.mean(axis=0)
    src_demean = src_f - src_mean
    dst_demean = dst_f - dst_mean

    var = float(np.sum(np.square(src_demean))) / num
    if var < 1e-8:
        return None

    cov = (dst_demean.T @ src_demean) / num
    d = np.ones((2,), dtype=np.float64)
    if np.linalg.det(cov) < 0:
        d[1] = -1.0

    U, S, Vt = np.linalg.svd(cov)
    rank = int(np.linalg.matrix_rank(cov))
    if rank == 0:
        return None

    R = np.eye(2, dtype=np.float64)
    if rank == 1:
        if np.linalg.det(U) * np.linalg.det(Vt) > 0:
            R = U @ Vt
        else:
            d_tmp = d.copy()
            d_tmp[1] = -1.0
            R = U @ np.diag(d_tmp) @ Vt
    else:
        R = U @ np.diag(d) @ Vt

    scale = (1.0 / var) * float(np.sum(S * d))
    if not np.isfinite(scale) or scale <= 0.0:
        return None

    SR = scale * R
    t = dst_mean - (SR @ src_mean)
    M = np.zeros((2, 3), dtype=np.float32)
    M[:, :2] = SR
    M[:, 2] = t
    return M


def align_face_from_keypoints(
    image: np.ndarray,
    kps5: np.ndarray,
    is_rgb: bool = False,
) -> Optional[np.ndarray]:
    """Align a face to 112x112 RGB using 5 facial landmarks and Umeyama similarity transform."""
    if image is None or image.size == 0 or kps5 is None or np.asarray(kps5).shape != (5, 2):
        return None
    M = _umeyama_similarity_2d(np.asarray(kps5, dtype=np.float32), _ARCFACE_DST)
    if M is None:
        M, _ = cv2.estimateAffinePartial2D(np.asarray(kps5, dtype=np.float32), _ARCFACE_DST, method=cv2.LMEDS)
    if M is None:
        return None
    rgb = image if is_rgb else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return cv2.warpAffine(rgb, M, (112, 112), flags=cv2.INTER_LINEAR, borderValue=0.0)


def assess_face_quality(
    face_rgb_112: np.ndarray,
    det_score: float,
    box: Tuple[int, int, int, int],
    kps5: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Evaluate face size, focus sharpness, and 5-point geometric frontal quality
    so blurry/turned profiles remain UNKNOWN instead of forcing false matches.
    """
    _, _, fw, fh = box
    min_dim = int(min(fw, fh))
    gray = cv2.cvtColor(face_rgb_112[16:96, 16:96], cv2.COLOR_RGB2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_32F).var())

    eye_dist = float(fw) * 0.42
    yaw_proxy = 0.0
    geom_ok = True

    if kps5 is not None and np.asarray(kps5).shape == (5, 2):
        pts = np.asarray(kps5, dtype=np.float32)
        le, re, nose, lm, rm = pts
        eye_dist = float(np.linalg.norm(re - le))
        eye_mid_x = float((le[0] + re[0]) * 0.5)
        eye_mid_y = float((le[1] + re[1]) * 0.5)
        mouth_mid_y = float((lm[1] + rm[1]) * 0.5)
        if re[0] <= le[0] + 2.0 or eye_dist < 6.0 or mouth_mid_y <= eye_mid_y + 3.0:
            geom_ok = False
        else:
            yaw_proxy = float((nose[0] - eye_mid_x) / max(1e-4, eye_dist))
            if abs(yaw_proxy) > 0.42:
                geom_ok = False

    is_recognizable = bool(
        geom_ok
        and det_score >= 0.42
        and min_dim >= 20
        and eye_dist >= 8.0
        and blur_score >= 5.0
    )
    quality_score = float(
        max(0.0, det_score)
        * min(1.0, min_dim / 48.0)
        * max(0.2, 1.0 - abs(yaw_proxy))
        * min(1.0, blur_score / 40.0)
    )
    return {
        "min_dim": min_dim,
        "eye_dist": round(eye_dist, 2),
        "yaw_proxy": round(yaw_proxy, 3),
        "blur_score": round(blur_score, 2),
        "geom_ok": geom_ok,
        "is_recognizable": is_recognizable,
        "quality_score": round(quality_score, 4),
    }


def _distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    return np.stack([
        points[:, 0] - distance[:, 0],
        points[:, 1] - distance[:, 1],
        points[:, 0] + distance[:, 2],
        points[:, 1] + distance[:, 3],
    ], axis=-1)


def _distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    preds = []
    for i in range(0, distance.shape[1], 2):
        preds.append(points[:, 0] + distance[:, i])
        preds.append(points[:, 1] + distance[:, i + 1])
    return np.stack(preds, axis=-1)


class FaceDetector:
    """
    Detects faces within full classroom frames or student body crops using
    SCRFD (det_500m.onnx) as primary detector with MediaPipe/Haar fallback,
    producing 5-point Umeyama-aligned 112x112 RGB crops for ArcFace extraction.
    """

    def __init__(self, min_face_size: Tuple[int, int] = (20, 20), min_detection_confidence: float = 0.4):
        self.min_face_size = min_face_size
        self.min_detection_confidence = float(min_detection_confidence)

        project_root = Path(__file__).resolve().parent.parent.parent
        self.scrfd_path = project_root / "models" / "arcface" / "det_500m.onnx"
        self._scrfd_sess = _get_scrfd_session(self.scrfd_path)
        self._scrfd_input_name = self._scrfd_sess.get_inputs()[0].name if self._scrfd_sess is not None else None
        self._center_cache: Dict[Tuple[int, int, int], np.ndarray] = {}

        # Lazy-initialized MediaPipe fallback (zero overhead unless SCRFD fails or is unavailable)
        self._mp_face = None
        self._face_mesh = None
        self._cascade = None

        if self._scrfd_sess is not None:
            logger.info("FaceDetector initialized with SCRFD ONNX (%s) + Umeyama 5-point alignment.", self.scrfd_path.name)
        else:
            self._ensure_fallback_detectors()
            logger.info("FaceDetector initialized with MediaPipe FaceMesh 5-point alignment + Haar Cascade.")

    def _ensure_fallback_detectors(self) -> None:
        if self._mp_face is None or self._face_mesh is None:
            import mediapipe as mp
            if self._mp_face is None:
                self._mp_face = mp.solutions.face_detection.FaceDetection(
                    model_selection=1,
                    min_detection_confidence=self.min_detection_confidence,
                )
            if self._face_mesh is None:
                self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=True,
                    max_num_faces=1,
                    refine_landmarks=False,
                    min_detection_confidence=0.35,
                )
        if self._cascade is None:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._cascade = cv2.CascadeClassifier(cascade_path)

    def close(self) -> None:
        """Release any lazily initialized MediaPipe resources."""
        for attr in ("_mp_face", "_face_mesh"):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
                setattr(self, attr, None)

    def _run_scrfd(
        self,
        bgr: np.ndarray,
        input_size: Tuple[int, int],
        score_threshold: float,
        nms_threshold: float = 0.4,
    ) -> List[Dict[str, Any]]:
        if self._scrfd_sess is None or bgr is None or bgr.size == 0:
            return []

        h, w = bgr.shape[:2]
        in_w, in_h = input_size
        im_ratio = float(h) / max(1, w)
        model_ratio = float(in_h) / in_w
        if im_ratio > model_ratio:
            new_h = in_h
            new_w = max(1, int(new_h / im_ratio))
        else:
            new_w = in_w
            new_h = max(1, int(new_w * im_ratio))

        det_scale = float(new_h) / max(1, h)
        resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        det_img = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        det_img[:new_h, :new_w, :] = resized

        blob = cv2.dnn.blobFromImage(
            det_img,
            1.0 / 128.0,
            (in_w, in_h),
            (127.5, 127.5, 127.5),
            swapRB=True,
        )
        outs = self._scrfd_sess.run(None, {self._scrfd_input_name: blob})

        fmc = 3
        strides = (8, 16, 32)
        scores_list, bboxes_list, kpss_list = [], [], []
        for idx, stride in enumerate(strides):
            scores = outs[idx]
            bbox_preds = outs[idx + fmc] * stride
            kps_preds = outs[idx + fmc * 2] * stride
            fh, fw = in_h // stride, in_w // stride
            key = (fh, fw, stride)
            anchor_centers = self._center_cache.get(key)
            if anchor_centers is None:
                ac = np.stack(np.mgrid[:fh, :fw][::-1], axis=-1).astype(np.float32)
                ac = (ac * stride).reshape((-1, 2))
                ac = np.stack([ac, ac], axis=1).reshape((-1, 2))
                self._center_cache[key] = ac
                anchor_centers = ac

            pos_inds = np.where(scores[:, 0] >= score_threshold)[0]
            if len(pos_inds) == 0:
                continue

            bboxes = _distance2bbox(anchor_centers[pos_inds], bbox_preds[pos_inds]) / det_scale
            kpss = (_distance2kps(anchor_centers[pos_inds], kps_preds[pos_inds]).reshape((-1, 5, 2))) / det_scale
            scores_list.append(scores[pos_inds, 0])
            bboxes_list.append(bboxes)
            kpss_list.append(kpss)

        if not scores_list:
            return []

        all_scores = np.concatenate(scores_list)
        all_bboxes = np.concatenate(bboxes_list)
        all_kpss = np.concatenate(kpss_list)

        order = all_scores.argsort()[::-1]
        all_scores = all_scores[order]
        all_bboxes = all_bboxes[order]
        all_kpss = all_kpss[order]

        xywh = np.stack([
            all_bboxes[:, 0],
            all_bboxes[:, 1],
            all_bboxes[:, 2] - all_bboxes[:, 0],
            all_bboxes[:, 3] - all_bboxes[:, 1],
        ], axis=1)
        keep = cv2.dnn.NMSBoxes(xywh.tolist(), all_scores.tolist(), float(score_threshold), nms_threshold)
        if len(keep) == 0:
            return []
        keep_idx = np.asarray(keep).reshape(-1)

        detections: List[Dict[str, Any]] = []
        for k in keep_idx:
            x1, y1, x2, y2 = all_bboxes[k]
            bx1 = max(0, int(round(x1)))
            by1 = max(0, int(round(y1)))
            bx2 = min(w, int(round(x2)))
            by2 = min(h, int(round(y2)))
            if bx2 - bx1 < 12 or by2 - by1 < 12:
                continue
            detections.append({
                "box": (bx1, by1, bx2 - bx1, by2 - by1),
                "xyxy": (bx1, by1, bx2, by2),
                "score": float(all_scores[k]),
                "kps": all_kpss[k].astype(np.float32),
            })
        return detections

    def detect_faces_in_frame(
        self,
        frame_bgr: np.ndarray,
        score_threshold: float = 0.36,
        input_size: Optional[Tuple[int, int]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Detect all visible faces and 5-point landmarks across an entire classroom frame
        in a single ONNX pass (~30-64 ms regardless of 5 vs 70 students).
        """
        if frame_bgr is None or frame_bgr.size == 0 or self._scrfd_sess is None:
            return []
        h, w = frame_bgr.shape[:2]
        if input_size is None:
            if max(w, h) >= 1400:
                input_size = (1280, 736)
            elif max(w, h) >= 1080:
                input_size = (960, 544)
            else:
                input_size = (640, 384) if w > h * 1.25 else (640, 640)
        return self._run_scrfd(frame_bgr, input_size=input_size, score_threshold=score_threshold)

    def _align_with_facemesh(self, rgb: np.ndarray) -> Optional[np.ndarray]:
        """Return 5-point affine-aligned 112x112 RGB face crop if MediaPipe FaceMesh landmarks are found."""
        self._ensure_fallback_detectors()
        h, w = rgb.shape[:2]
        if h < 20 or w < 20 or self._face_mesh is None:
            return None
        res = self._face_mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None
        lms = res.multi_face_landmarks[0].landmark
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
        return align_face_from_keypoints(rgb, src, is_rgb=True)

    def detect_face_in_crop(
        self,
        student_crop: np.ndarray,
    ) -> Optional[Dict[str, Any]]:
        """
        Locates and aligns the primary face within a student body crop or enrollment photo.
        Returns:
            Dict containing 'face_crop' (112x112 RGB), 'box' (x, y, w, h), 'is_fallback' (bool),
            and optional 'score', 'kps', 'quality'.
        """
        if student_crop is None or student_crop.size == 0:
            return None

        h, w = student_crop.shape[:2]
        if h < 20 or w < 20:
            return None

        rgb = cv2.cvtColor(student_crop, cv2.COLOR_BGR2RGB)

        # 1. Primary: SCRFD det_500m on padded crop (handles both portrait close-ups and small crops)
        if self._scrfd_sess is not None:
            pad = max(16, int(min(h, w) * 0.15))
            padded_bgr = cv2.copyMakeBorder(student_crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            in_sz = (640, 640) if max(padded_bgr.shape[:2]) >= 420 else (320, 320)
            dets = self._run_scrfd(padded_bgr, input_size=in_sz, score_threshold=0.36)
            if dets:
                best = max(dets, key=lambda d: d["box"][2] * d["box"][3] * d["score"])
                kps_crop = best["kps"] - np.array([pad, pad], dtype=np.float32)
                fx = max(0, best["box"][0] - pad)
                fy = max(0, best["box"][1] - pad)
                fw = min(w - fx, best["box"][2])
                fh = min(h - fy, best["box"][3])
                aligned = align_face_from_keypoints(rgb, kps_crop, is_rgb=True)
                if aligned is None and fw >= 14 and fh >= 14:
                    aligned = cv2.resize(rgb[fy:fy + fh, fx:fx + fw], (112, 112), interpolation=cv2.INTER_LINEAR)
                if aligned is not None:
                    box_t = (fx, fy, fw, fh)
                    quality = assess_face_quality(aligned, best["score"], box_t, kps_crop)
                    return {
                        "face_crop": aligned,
                        "box": box_t,
                        "score": best["score"],
                        "kps": kps_crop,
                        "quality": quality,
                        "is_fallback": False,
                    }

        # 2. Secondary: MediaPipe FaceDetection + 5-point FaceMesh alignment
        self._ensure_fallback_detectors()
        if self._mp_face is not None:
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
                    box_t = (fx, fy, fw, fh)
                    return {
                        "face_crop": aligned,
                        "box": box_t,
                        "score": 0.65,
                        "quality": assess_face_quality(aligned, 0.65, box_t, None),
                        "is_fallback": False,
                    }

        # 3. Direct FaceMesh on upper 65% of crop (upscaled if small)
        upper_fm = rgb[:max(20, int(h * 0.65)), :]
        if upper_fm.shape[1] < 200:
            scale = 200.0 / max(1, upper_fm.shape[1])
            upper_fm = cv2.resize(
                upper_fm,
                (200, max(20, int(upper_fm.shape[0] * scale))),
                interpolation=cv2.INTER_LINEAR,
            )
        aligned_direct = self._align_with_facemesh(upper_fm)
        if aligned_direct is not None:
            box_t = (0, 0, w, upper_fm.shape[0])
            return {
                "face_crop": aligned_direct,
                "box": box_t,
                "score": 0.55,
                "quality": assess_face_quality(aligned_direct, 0.55, box_t, None),
                "is_fallback": False,
            }

        # 4. Haar Cascade last resort for genuine face detection
        if self._cascade is not None and not self._cascade.empty():
            gray = cv2.cvtColor(student_crop, cv2.COLOR_BGR2GRAY)
            upper_h = max(int(h * 0.60), min(h, 40))
            faces = self._cascade.detectMultiScale(
                gray[:upper_h, :],
                scaleFactor=1.1,
                minNeighbors=3,
                minSize=(20, 20),
            )
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda f: int(f[2]) * int(f[3]))
                aligned = self._align_with_facemesh(rgb[fy:fy + fh, fx:fx + fw])
                if aligned is None:
                    aligned = cv2.resize(rgb[fy:fy + fh, fx:fx + fw], (112, 112), interpolation=cv2.INTER_LINEAR)
                box_t = (int(fx), int(fy), int(fw), int(fh))
                return {
                    "face_crop": aligned,
                    "box": box_t,
                    "score": 0.50,
                    "quality": assess_face_quality(aligned, 0.50, box_t, None),
                    "is_fallback": False,
                }

        # 5. Heuristic fallback (never used for automatic identity matching)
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
            "is_fallback": True,
        }

    def extract_enrollment_face(self, image_bgr: np.ndarray) -> Dict[str, Any]:
        """
        Strict single-face extraction & quality validation for student photo enrollment.
        Rejects photos with 0 faces, >=2 distinct faces, poor blur/size, or failed 5-pt alignment.
        """
        if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
            return {
                "ok": False,
                "status": "INVALID_IMAGE",
                "face_count": 0,
                "message": "Invalid or empty image.",
            }

        h, w = image_bgr.shape[:2]
        if h < 48 or w < 48:
            return {
                "ok": False,
                "status": "FACE_TOO_SMALL",
                "face_count": 0,
                "message": "Image resolution is too small for reliable face enrollment.",
            }

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        if self._scrfd_sess is not None:
            pad = max(24, int(min(h, w) * 0.15))
            padded_bgr = cv2.copyMakeBorder(
                image_bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0)
            )
            dets = self._run_scrfd(padded_bgr, input_size=(640, 640), score_threshold=0.38)
            genuine = [
                d for d in dets
                if float(d.get("score", 0.0)) >= 0.45 and min(d["box"][2], d["box"][3]) >= 24
            ]
            if not genuine:
                return {
                    "ok": False,
                    "status": "NO_FACE",
                    "face_count": 0,
                    "message": "No clear face detected in reference photograph. Please upload a sharp front-facing photo.",
                }

            if len(genuine) > 1:
                max_area = max(int(d["box"][2]) * int(d["box"][3]) for d in genuine)
                significant = [
                    d for d in genuine
                    if (int(d["box"][2]) * int(d["box"][3])) >= max(576, int(max_area * 0.12))
                ]
                if len(significant) > 1:
                    return {
                        "ok": False,
                        "status": "MULTIPLE_FACES",
                        "face_count": len(significant),
                        "message": (
                            f"Ambiguous photograph: {len(significant)} faces detected. "
                            "Please upload a photo showing only this student."
                        ),
                    }

            best = max(genuine, key=lambda d: d["box"][2] * d["box"][3] * d["score"])
            kps_crop = best["kps"] - np.array([pad, pad], dtype=np.float32)
            fx = max(0, best["box"][0] - pad)
            fy = max(0, best["box"][1] - pad)
            fw = min(w - fx, best["box"][2])
            fh = min(h - fy, best["box"][3])

            aligned = align_face_from_keypoints(rgb, kps_crop, is_rgb=True)
            if aligned is None:
                return {
                    "ok": False,
                    "status": "ALIGNMENT_FAILED",
                    "face_count": 1,
                    "message": "Could not align facial landmarks. Please upload a clear front-facing photo.",
                }

            box_t = (fx, fy, fw, fh)
            det_score = float(best["score"])
            quality = assess_face_quality(aligned, det_score, box_t, kps_crop)

            if quality["min_dim"] < 40 or quality["eye_dist"] < 14.0:
                return {
                    "ok": False,
                    "status": "FACE_TOO_SMALL",
                    "face_count": 1,
                    "quality": quality,
                    "message": "Detected face is too small or low-resolution for enrollment. Please upload a closer portrait.",
                }
            if quality["blur_score"] < 10.0:
                return {
                    "ok": False,
                    "status": "LOW_BLUR_QUALITY",
                    "face_count": 1,
                    "quality": quality,
                    "message": "Uploaded photograph is too blurry. Please upload a clearer, sharp photograph.",
                }
            if (not quality["geom_ok"]) or abs(quality["yaw_proxy"]) > 0.35 or det_score < 0.50:
                return {
                    "ok": False,
                    "status": "BAD_POSE_OR_ALIGNMENT",
                    "face_count": 1,
                    "quality": quality,
                    "message": "Face angle or visibility is too poor for enrollment. Please upload a direct front-facing photo.",
                }

            return {
                "ok": True,
                "status": "OK",
                "face_crop": aligned,
                "box": box_t,
                "score": det_score,
                "kps": kps_crop,
                "quality": quality,
                "face_count": 1,
            }

        # Fallback only if SCRFD ONNX model is unavailable
        res = self.detect_face_in_crop(image_bgr)
        if res is None or res.get("is_fallback", False):
            return {
                "ok": False,
                "status": "NO_FACE",
                "face_count": 0,
                "message": "No clear face detected in reference photograph.",
            }
        return {
            "ok": True,
            "status": "OK",
            "face_crop": res["face_crop"],
            "box": res["box"],
            "score": float(res.get("score", 0.6)),
            "kps": res.get("kps"),
            "quality": res.get("quality") or assess_face_quality(
                res["face_crop"], float(res.get("score", 0.6)), res["box"], res.get("kps")
            ),
            "face_count": 1,
        }
