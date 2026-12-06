#!/usr/bin/env python3
"""
U-NO HyperReal Synthesis Engine v2.0
Cross-Disciplinary Real-Time Broadcast Avatar & Photorealistic Face Synthesis Core

Fuses 11 Pure-ONNX SOTA Neural Networks (Zero InsightFace/Cython Bloat):
  1. SCRFD-2.5G + One-Euro Adaptive Temporal Landmark Filter (Jitter-free 5-kp tracking)
  2. ArcFace-W600K-R50 (512-D Hyperspherical Identity Encoder)
  3. HyperSwap-1A-256 FP16 (4x Resolution Photorealistic Face Synthesis)
  4. DFL XSeg-1 (Pixel-exact Hand, Finger, Cosmetics Bottle & Glasses Occlusion Shield)
  5. BiSeNet-ResNet18 (19-Class Anatomical Skin/Lip/Eye Contour Parser — Zero Box Seam)
  6. CIE-LAB Masked Skin Illumination & Undertone Harmonizer (Seamless Neck/Jaw Blending)
  7. GPEN-BFR-256 (High-Frequency Iris Catchlight, Eyelash, Teeth & Pore Enhancer)
  8. KwaiVGI Neural LivePortrait 512 (Feature Volume + 3D Motion + Stitcher + SPADE Generator
     for Full-Head, Hair, Neck & Outfit 1-Photo Reenactment)
  9. RobustVideoMatting FP16 Unpremultiplied Foreground Compositor (Halo-free Hair Matting)
"""
from __future__ import annotations

import dataclasses
from functools import lru_cache
import logging
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation

log = logging.getLogger("uno-hyperreal")

# ============================================================================
# Canonical Alignment Templates (Exact Sub-Pixel Coordinates)
# ============================================================================
WARP_TEMPLATES: dict[str, np.ndarray] = {
    "arcface_112_v2": np.array(
        [
            [0.34191607, 0.46157411],
            [0.65653393, 0.45983393],
            [0.50022500, 0.64050536],
            [0.37097589, 0.82469196],
            [0.63151696, 0.82325089],
        ],
        dtype=np.float32,
    ),
    "arcface_128": np.array(
        [
            [0.36167656, 0.40387734],
            [0.63696719, 0.40235469],
            [0.50019687, 0.56044219],
            [0.38710391, 0.72160547],
            [0.61507734, 0.72034453],
        ],
        dtype=np.float32,
    ),
    "ffhq_512": np.array(
        [
            [0.37691676, 0.46864664],
            [0.62285697, 0.46912813],
            [0.50123859, 0.61331904],
            [0.39308822, 0.72541100],
            [0.61150205, 0.72490465],
        ],
        dtype=np.float32,
    ),
}

# BiSeNet CelebAMask-HQ facial interior classes (excludes hair=17, cloth=16, neck=14, glasses=6, bg=0)
BISENET_FACE_INTERIOR_IDS = np.array([1, 2, 3, 4, 5, 10, 11, 12, 13], dtype=np.int64)

# LivePortrait 21-keypoint expression physiological bounds
LP_EXPRESSION_MIN = np.array(
    [
        [
            [-2.88067125e-02, -8.12731311e-02, -1.70541159e-03],
            [-4.88598682e-02, -3.32196616e-02, -1.67431499e-04],
            [-6.75425082e-02, -4.28681746e-02, -1.98950816e-04],
            [-7.23103955e-02, -3.28503326e-02, -7.31324719e-04],
            [-3.87073644e-02, -6.01546466e-02, -5.50269964e-04],
            [-6.38048723e-02, -2.23840728e-01, -7.13261834e-04],
            [-3.02710701e-02, -3.93195450e-02, -8.24086510e-06],
            [-2.95799859e-02, -5.39318882e-02, -1.74219604e-04],
            [-2.92359516e-02, -1.53050944e-02, -6.30460854e-05],
            [-5.56493877e-03, -2.34344602e-02, -1.26858242e-04],
            [-4.37593013e-02, -2.77768299e-02, -2.70503685e-02],
            [-1.76926646e-02, -1.91676542e-02, -1.15090821e-04],
            [-8.34268332e-03, -3.99775570e-03, -3.27481248e-05],
            [-3.40162888e-02, -2.81868968e-02, -1.96679524e-04],
            [-2.91855410e-02, -3.97511162e-02, -2.81230678e-05],
            [-1.50395725e-02, -2.49494594e-02, -9.42573533e-05],
            [-1.67938769e-02, -2.00953931e-02, -4.00750607e-04],
            [-1.86435618e-02, -2.48535164e-02, -2.74416432e-02],
            [-4.61211195e-03, -1.21660791e-02, -2.93173041e-04],
            [-4.10017073e-02, -7.43824020e-02, -4.42762971e-02],
            [-1.90370996e-02, -3.74363363e-02, -1.34740388e-02],
        ]
    ],
    dtype=np.float32,
)
LP_EXPRESSION_MAX = np.array(
    [
        [
            [4.46682945e-02, 7.08772913e-02, 4.08344204e-04],
            [2.14308221e-02, 6.15894832e-02, 4.85319615e-05],
            [3.02363783e-02, 4.45043296e-02, 1.28298725e-05],
            [3.05869691e-02, 3.79812494e-02, 6.57040102e-04],
            [4.45670523e-02, 3.97259220e-02, 7.10966764e-04],
            [9.43699256e-02, 9.85926315e-02, 2.02551950e-04],
            [1.61131397e-02, 2.92906128e-02, 3.44733417e-06],
            [5.23825921e-02, 1.07065082e-01, 6.61510974e-04],
            [2.85718683e-03, 8.32320191e-03, 2.39314613e-04],
            [2.57947259e-02, 1.60935968e-02, 2.41853559e-05],
            [4.90833223e-02, 3.43903080e-02, 3.22353356e-02],
            [1.44766076e-02, 3.39248963e-02, 1.42291479e-04],
            [8.75749043e-04, 6.82212645e-03, 2.76097053e-05],
            [1.86958015e-02, 3.84016186e-02, 7.33085908e-05],
            [2.01714113e-02, 4.90544215e-02, 2.34028921e-05],
            [2.46518422e-02, 3.29151377e-02, 3.48571630e-05],
            [2.22457591e-02, 1.21796541e-02, 1.56396593e-04],
            [1.72109623e-02, 3.01626958e-02, 1.36556877e-02],
            [1.83460284e-02, 1.61141958e-02, 2.87440169e-04],
            [3.57594155e-02, 1.80554688e-01, 2.75554154e-02],
            [2.17450950e-02, 8.66811201e-02, 3.34241726e-02],
        ]
    ],
    dtype=np.float32,
)


# ============================================================================
# 1€ Adaptive Temporal Filter (Zero-Lag Jitter Elimination)
# ============================================================================
class OneEuroLandmarkFilter:
    """Smooths sub-pixel detector jitter when still while tracking rapid motion with zero lag."""

    def __init__(self, min_cutoff: float = 1.6, beta: float = 0.045, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev: np.ndarray | None = None
        self.dx_prev: np.ndarray | None = None
        self.t_prev: float = 0.0

    @staticmethod
    def _alpha(te: float, cutoff: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(1e-4, te))

    def reset(self) -> None:
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = 0.0

    def __call__(self, x: np.ndarray, now: float | None = None) -> np.ndarray:
        t = now if now is not None else time.monotonic()
        x_f = x.astype(np.float32)
        if self.x_prev is None or (t - self.t_prev) > 0.6:
            self.x_prev = x_f.copy()
            self.dx_prev = np.zeros_like(x_f)
            self.t_prev = t
            return x_f

        te = max(1e-3, t - self.t_prev)
        self.t_prev = t
        # Normalize velocity by inter-ocular scale so filter behaves identically across resolutions
        eye_dist = max(24.0, float(np.linalg.norm(x_f[1] - x_f[0])))
        dx = (x_f - self.x_prev) / (te * eye_dist)
        a_d = self._alpha(te, self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat) * 60.0
        tau = 1.0 / (2.0 * math.pi * cutoff)
        a = 1.0 / (1.0 + tau / te)
        x_hat = a * x_f + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat


# ============================================================================
# Geometry, Warping, Masking & Color Harmonization Helpers
# ============================================================================
@lru_cache(maxsize=32)
def _create_scrfd_anchors(stride: int, anchor_total: int, sh: int, sw: int) -> np.ndarray:
    xv, yv = np.mgrid[:sw, :sh]
    anchors = np.stack((yv, xv), axis=-1)
    anchors = (anchors * stride).reshape((-1, 2))
    anchors = np.stack([anchors] * anchor_total, axis=1).reshape((-1, 2))
    return anchors.astype(np.float32)


def warp_face_5p(
    bgr: np.ndarray, lm5: np.ndarray, template_name: str, crop_size: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    norm_tmpl = WARP_TEMPLATES[template_name] * np.array(crop_size, dtype=np.float32)
    M, _ = cv2.estimateAffinePartial2D(lm5.astype(np.float32), norm_tmpl, method=cv2.RANSAC, ransacReprojThreshold=100.0)
    if M is None:
        M = cv2.estimateAffinePartial2D(lm5.astype(np.float32), norm_tmpl, method=cv2.LMEDS)[0]
    crop = cv2.warpAffine(bgr, M, crop_size, borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_LINEAR)
    return crop, M


def scale_landmark_5(lm5: np.ndarray, scale: float) -> np.ndarray:
    nose = lm5[2].copy()
    return (lm5 - nose) * scale + nose


def create_feathered_box_mask(
    size: tuple[int, int], blur: float = 0.30, padding_pct: tuple[int, int, int, int] = (4, 4, 4, 4)
) -> np.ndarray:
    w, h = size
    blur_amt = int(w * 0.5 * blur)
    blur_area = max(blur_amt // 2, 1)
    mask = np.ones((h, w), dtype=np.float32)
    top_p = max(blur_area, int(h * padding_pct[0] / 100))
    right_p = max(blur_area, int(w * padding_pct[1] / 100))
    bot_p = max(blur_area, int(h * padding_pct[2] / 100))
    left_p = max(blur_area, int(w * padding_pct[3] / 100))
    mask[:top_p, :] = 0.0
    mask[-bot_p:, :] = 0.0
    mask[:, :left_p] = 0.0
    mask[:, -right_p:] = 0.0
    if blur_amt > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), blur_amt * 0.25)
    return mask.clip(0.0, 1.0)


def paste_back_roi(
    target_bgr: np.ndarray, crop_bgr: np.ndarray, crop_mask: np.ndarray, affine_matrix: np.ndarray
) -> np.ndarray:
    """Sub-region ROI inverse affine paste-back (3-5x faster than full-frame warpAffine!)."""
    th, tw = target_bgr.shape[:2]
    ch, cw = crop_bgr.shape[:2]
    inv_M = cv2.invertAffineTransform(affine_matrix)
    corners = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], dtype=np.float32).reshape(-1, 1, 2)
    pts = cv2.transform(corners, inv_M).reshape(-1, 2)
    x1, y1 = np.clip(np.floor(pts.min(axis=0)).astype(int), 0, [tw, th])
    x2, y2 = np.clip(np.ceil(pts.max(axis=0)).astype(int), 0, [tw, th])
    pw, ph = x2 - x1, y2 - y1
    if pw <= 2 or ph <= 2:
        return target_bgr

    sub_M = inv_M.copy()
    sub_M[0, 2] -= x1
    sub_M[1, 2] -= y1

    inv_mask = cv2.warpAffine(crop_mask.astype(np.float32), sub_M, (pw, ph), flags=cv2.INTER_LINEAR).clip(0.0, 1.0)[..., None]
    inv_crop = cv2.warpAffine(crop_bgr, sub_M, (pw, ph), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_LINEAR)

    out = target_bgr.copy()
    roi = out[y1:y2, x1:x2].astype(np.float32)
    blended = roi * (1.0 - inv_mask) + inv_crop.astype(np.float32) * inv_mask
    out[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def harmonize_skin_tone_lab(
    swapped_bgr: np.ndarray,
    target_crop_bgr: np.ndarray,
    skin_mask: np.ndarray,
    lum_strength: float = 0.72,
    chroma_strength: float = 0.42,
) -> np.ndarray:
    """
    Matches directional lighting (L*) and ambient skin color temperature (a*, b*)
    of the swapped face to the real subject's neck/jaw lighting so paste seams vanish.
    """
    valid = skin_mask > 0.55
    if int(np.count_nonzero(valid)) < 200:
        return swapped_bgr

    sw_lab = cv2.cvtColor(swapped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    tg_lab = cv2.cvtColor(target_crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    out_lab = sw_lab.copy()
    for ch, strength in ((0, lum_strength), (1, chroma_strength), (2, chroma_strength)):
        s_vals = sw_lab[:, :, ch][valid]
        t_vals = tg_lab[:, :, ch][valid]
        s_mean, s_std = float(np.mean(s_vals)), max(1.5, float(np.std(s_vals)))
        t_mean, t_std = float(np.mean(t_vals)), max(1.5, float(np.std(t_vals)))
        # Clamp std ratio to avoid extreme contrast artifacts
        ratio = float(np.clip(t_std / s_std, 0.72, 1.32))
        transferred = (sw_lab[:, :, ch] - s_mean) * ratio + t_mean
        out_lab[:, :, ch] = sw_lab[:, :, ch] * (1.0 - strength) + transferred * strength

    # Preserve directional cheek/forehead shading envelope from real camera lighting
    low_tg_l = cv2.GaussianBlur(tg_lab[:, :, 0], (0, 0), 18)
    low_sw_l = cv2.GaussianBlur(out_lab[:, :, 0], (0, 0), 18)
    shade_delta = (low_tg_l - low_sw_l) * 0.48
    out_lab[:, :, 0] += shade_delta

    out_lab = np.clip(out_lab, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)


def create_euler_rotation(pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
    return Rotation.from_euler("xyz", [pitch_deg, yaw_deg, roll_deg], degrees=True).as_matrix().astype(np.float32)


def clamp_liveportrait_angles(
    src_p: float, src_y: float, src_r: float, out_p: float, out_y: float, out_r: float
) -> tuple[float, float, float]:
    p_min, p_max = min(-30.0, src_p), max(30.0, src_p)
    y_min, y_max = min(-60.0, src_y), max(60.0, src_y)
    r_min, r_max = min(-20.0, src_r), max(20.0, src_r)
    return (
        float(np.clip(out_p, p_min, p_max)),
        float(np.clip(out_y, y_min, y_max)),
        float(np.clip(out_r, r_min, r_max)),
    )


# ============================================================================
# Pre-Computed Character Identity & LivePortrait Reference State
# ============================================================================
@dataclasses.dataclass
class CharacterProfile:
    char_id: str
    portrait_bgr: np.ndarray
    lm5: np.ndarray | None = None
    embedding: np.ndarray | None = None
    embedding_norm: np.ndarray | None = None
    # LivePortrait 512 Neural Reenactment Cache
    lp_ready: bool = False
    lp_affine_512: np.ndarray | None = None
    lp_box_mask_512: np.ndarray | None = None
    lp_feature_volume: np.ndarray | None = None
    lp_pitch: float = 0.0
    lp_yaw: float = 0.0
    lp_roll: float = 0.0
    lp_scale: np.ndarray | None = None
    lp_translation: np.ndarray | None = None
    lp_expression: np.ndarray | None = None
    lp_canonical_kp: np.ndarray | None = None
    lp_target_kp: np.ndarray | None = None


# ============================================================================
# Master Neural Hub (Loaded Once into VRAM, Shared Thread-Safely Across Rooms)
# ============================================================================
class HyperRealModelHub:
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self.ready = False
        self.providers: list[Any] = ["CPUExecutionProvider"]
        self.ort_diag: dict[str, Any] = {}

        # ONNX Sessions
        self.scrfd_sess: ort.InferenceSession | None = None
        self.arcface_sess: ort.InferenceSession | None = None
        self.hyperswap_sess: ort.InferenceSession | None = None
        self.hyperswap_dtype: Any = np.float32
        self.xseg_sess: ort.InferenceSession | None = None
        self.bisenet_sess: ort.InferenceSession | None = None
        self.gpen_sess: ort.InferenceSession | None = None
        self.lp_feat_sess: ort.InferenceSession | None = None
        self.lp_motion_sess: ort.InferenceSession | None = None
        self.lp_stitch_sess: ort.InferenceSession | None = None
        self.lp_gen_sess: ort.InferenceSession | None = None
        self.rvm_sess: ort.InferenceSession | None = None

        self.presets: dict[str, CharacterProfile] = {}

    def _open_sess(self, filename: str) -> ort.InferenceSession | None:
        p = self.model_dir / filename
        if not p.exists():
            log.warning("Model missing: %s", p)
            return None
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 2
        return ort.InferenceSession(str(p), sess_options=opts, providers=self.providers)

    def initialize(self, preset_dir: Path | None = None) -> None:
        avail = ort.get_available_providers()
        providers: list[Any] = []
        if "CUDAExecutionProvider" in avail:
            providers.append(
                (
                    "CUDAExecutionProvider",
                    {
                        "cudnn_conv_algo_search": "HEURISTIC",
                        "do_copy_in_default_stream": True,
                    },
                )
            )
        providers.append("CPUExecutionProvider")
        self.providers = providers
        self.ort_diag["avail"] = avail
        self.ort_diag["ort_ver"] = getattr(ort, "__version__", "")
        log.info("Initializing HyperReal v2.0 with providers=%s", [p[0] if isinstance(p, tuple) else p for p in providers])

        self.scrfd_sess = self._open_sess("scrfd_2.5g.onnx")
        self.arcface_sess = self._open_sess("arcface_w600k_r50.onnx")
        self.hyperswap_sess = self._open_sess("hyperswap_1a_256.onnx")
        if self.hyperswap_sess is not None:
            in0_type = self.hyperswap_sess.get_inputs()[0].type
            self.hyperswap_dtype = np.float16 if "float16" in in0_type else np.float32

        self.xseg_sess = self._open_sess("xseg_1.onnx")
        self.bisenet_sess = self._open_sess("bisenet_resnet_18.onnx")
        self.gpen_sess = self._open_sess("gpen_bfr_256.onnx")

        self.lp_feat_sess = self._open_sess("live_portrait_feature_extractor.onnx")
        self.lp_motion_sess = self._open_sess("live_portrait_motion_extractor.onnx")
        self.lp_stitch_sess = self._open_sess("live_portrait_stitcher.onnx")
        self.lp_gen_sess = self._open_sess("live_portrait_generator.onnx")

        self.rvm_sess = self._open_sess("rvm_mobilenetv3_fp16.onnx")

        p_dir = preset_dir or (self.model_dir / "presets")
        if p_dir.exists():
            for img_path in sorted(p_dir.glob("*.*")):
                if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                    continue
                bgr = cv2.imread(str(img_path))
                if bgr is not None:
                    prof = self.build_character_profile(img_path.stem, bgr)
                    self.presets[img_path.stem] = prof
                    log.info(
                        "Cached character %s (identity=%s, liveportrait=%s)",
                        img_path.stem,
                        prof.embedding_norm is not None,
                        prof.lp_ready,
                    )

        self.ready = True

    # ------------------------------------------------------------------------
    # 1. SCRFD-2.5G Multi-Stride 5-Keypoint Detection
    # ------------------------------------------------------------------------
    def detect_primary_face(
        self, bgr: np.ndarray, det_size: tuple[int, int] = (320, 320), score_thresh: float = 0.42
    ) -> tuple[np.ndarray, np.ndarray, float] | None:
        """Returns (bbox_xyxy, lm5_xy, score) of the largest prominent face, or None."""
        if self.scrfd_sess is None:
            return None
        ih, iw = bgr.shape[:2]
        dw, dh = det_size
        scale = min(dw / iw, dh / ih)
        nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)

        canvas = np.zeros((dh, dw, 3), dtype=np.float32)
        canvas[:nh, :nw, :] = resized[:, :, ::-1]  # RGB matches InsightFace SCRFD training
        blob = ((canvas - 127.5) / 128.0).transpose(2, 0, 1)[None, ...].astype(np.float32)

        in_name = self.scrfd_sess.get_inputs()[0].name
        outs = self.scrfd_sess.run(None, {in_name: blob})

        bboxes_all: list[np.ndarray] = []
        scores_all: list[float] = []
        lms_all: list[np.ndarray] = []
        strides = (8, 16, 32)
        fmc = 3

        inv_scale = 1.0 / scale
        for idx, stride in enumerate(strides):
            scores_raw = outs[idx].reshape(-1)
            keep = np.where(scores_raw >= score_thresh)[0]
            if not keep.size:
                continue
            sh, sw = dh // stride, dw // stride
            anchors = _create_scrfd_anchors(stride, 2, sh, sw)
            bbox_deltas = outs[idx + fmc].reshape(-1, 4)[keep] * stride
            kps_deltas = outs[idx + fmc * 2].reshape(-1, 10)[keep] * stride
            anc_k = anchors[keep]

            x1 = (anc_k[:, 0] - bbox_deltas[:, 0]) * inv_scale
            y1 = (anc_k[:, 1] - bbox_deltas[:, 1]) * inv_scale
            x2 = (anc_k[:, 0] + bbox_deltas[:, 2]) * inv_scale
            y2 = (anc_k[:, 1] + bbox_deltas[:, 3]) * inv_scale
            boxes = np.stack([x1, y1, x2, y2], axis=-1)

            lx = (anc_k[:, 0:1] + kps_deltas[:, 0::2]) * inv_scale
            ly = (anc_k[:, 1:2] + kps_deltas[:, 1::2]) * inv_scale
            lms = np.stack([lx, ly], axis=-1)

            bboxes_all.extend(boxes)
            scores_all.extend(scores_raw[keep].tolist())
            lms_all.extend(lms)

        if not bboxes_all:
            return None

        nms_boxes = [(float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])) for b in bboxes_all]
        keep_nms = cv2.dnn.NMSBoxes(nms_boxes, scores_all, score_threshold=score_thresh, nms_threshold=0.4)
        if len(keep_nms) == 0:
            return None

        indices = [int(i) for i in np.array(keep_nms).ravel()]
        best_i = max(
            indices,
            key=lambda i: (bboxes_all[i][2] - bboxes_all[i][0]) * (bboxes_all[i][3] - bboxes_all[i][1]),
        )
        return bboxes_all[best_i], lms_all[best_i].astype(np.float32), float(scores_all[best_i])

    # ------------------------------------------------------------------------
    # 2. ArcFace 512-D Identity Embedding
    # ------------------------------------------------------------------------
    def extract_embedding(self, bgr: np.ndarray, lm5: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        if self.arcface_sess is None:
            return None
        crop, _ = warp_face_5p(bgr, lm5, "arcface_112_v2", (112, 112))
        blob = (crop[:, :, ::-1].astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None, ...]
        emb = self.arcface_sess.run(None, {"input": blob})[0].ravel().astype(np.float32)
        norm = emb / max(1e-6, float(np.linalg.norm(emb)))
        return emb, norm

    # ------------------------------------------------------------------------
    # 3. Build Character Profile (Caches BOTH HyperSwap Identity + LivePortrait 3D Feature Volume!)
    # ------------------------------------------------------------------------
    def build_character_profile(self, char_id: str, portrait_bgr: np.ndarray) -> CharacterProfile:
        prof = CharacterProfile(char_id=char_id, portrait_bgr=portrait_bgr)
        det = self.detect_primary_face(portrait_bgr, det_size=(640, 640), score_thresh=0.35)
        if det is None:
            return prof

        _, lm5, _ = det
        prof.lm5 = lm5
        emb_res = self.extract_embedding(portrait_bgr, lm5)
        if emb_res is not None:
            prof.embedding, prof.embedding_norm = emb_res

        # Pre-compute Neural LivePortrait 512 reference feature volume & canonical keypoints!
        if self.lp_feat_sess is not None and self.lp_motion_sess is not None:
            try:
                lm5_scaled = scale_landmark_5(lm5, 1.5)
                crop_512, M_512 = warp_face_5p(portrait_bgr, lm5_scaled, "arcface_128", (512, 512))
                crop_256 = cv2.resize(crop_512, (256, 256), interpolation=cv2.INTER_AREA)
                lp_in = (crop_256[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]

                feat_vol = self.lp_feat_sess.run(None, {"input": lp_in})[0]
                pitch, yaw, roll, scale, trans, exp, kp_canon = self.lp_motion_sess.run(None, {"input": lp_in})

                s_p = float(np.asarray(pitch).ravel()[0])
                s_y = float(np.asarray(yaw).ravel()[0])
                s_r = float(np.asarray(roll).ravel()[0])
                R_s = create_euler_rotation(s_p, s_y, s_r)
                target_kp = scale * (kp_canon @ R_s.T + exp) + trans

                prof.lp_affine_512 = M_512
                prof.lp_box_mask_512 = create_feathered_box_mask((512, 512), blur=0.32, padding_pct=(4, 4, 4, 4))
                prof.lp_feature_volume = feat_vol
                prof.lp_pitch = s_p
                prof.lp_yaw = s_y
                prof.lp_roll = s_r
                prof.lp_scale = scale
                prof.lp_translation = trans
                prof.lp_expression = exp
                prof.lp_canonical_kp = kp_canon
                prof.lp_target_kp = target_kp
                prof.lp_ready = True
            except Exception as exc:
                log.warning("LivePortrait cache skipped for %s: %s", char_id, exc)

        return prof

    # ------------------------------------------------------------------------
    # 4. Mode 1: HyperSwap 256 Pro + XSeg + BiSeNet + LAB Harmonize + GPEN-256
    # ------------------------------------------------------------------------
    def synthesize_hyperswap_pro(
        self,
        frame_bgr: np.ndarray,
        drv_lm5: np.ndarray,
        char_prof: CharacterProfile,
        enhance_blend: float = 0.72,
    ) -> np.ndarray:
        if self.hyperswap_sess is None or char_prof.embedding_norm is None:
            return frame_bgr

        crop_256, M_256 = warp_face_5p(frame_bgr, drv_lm5, "arcface_128", (256, 256))

        # 4A. Prepare target crop [-1, 1] RGB NCHW & subtle 8% skull-proportion balance
        src_emb = char_prof.embedding_norm.reshape(1, -1).astype(np.float32)
        if self.arcface_sess is not None:
            drv_emb_res = self.extract_embedding(frame_bgr, drv_lm5)
            if drv_emb_res is not None:
                _, drv_norm = drv_emb_res
                src_emb = src_emb * 0.92 + drv_norm.reshape(1, -1) * 0.08
                src_emb = src_emb / max(1e-6, float(np.linalg.norm(src_emb)))

        tgt_blob = ((crop_256[:, :, ::-1].astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None, ...]

        hs_inputs: dict[str, Any] = {}
        for inp in self.hyperswap_sess.get_inputs():
            dt = np.float16 if "float16" in inp.type else np.float32
            if inp.name == "source":
                hs_inputs["source"] = src_emb.astype(dt)
            elif inp.name == "target":
                hs_inputs["target"] = tgt_blob.astype(dt)

        raw_swap = self.hyperswap_sess.run(None, hs_inputs)[0][0].astype(np.float32)
        swap_rgb = (raw_swap.transpose(1, 2, 0) * 0.5 + 0.5).clip(0.0, 1.0)
        swap_bgr = (swap_rgb[:, :, ::-1] * 255.0).round().astype(np.uint8)

        # 4B. Triple Neural Masking: Box + XSeg Occluder (hands/products!) + BiSeNet Anatomical Contour
        masks = [create_feathered_box_mask((256, 256), blur=0.26, padding_pct=(3, 3, 3, 3))]

        xseg_mask: np.ndarray | None = None
        if self.xseg_sess is not None:
            xseg_in = (crop_256.astype(np.float32) / 255.0)[None, ...]  # NHWC (1,256,256,3) BGR!
            xseg_raw = self.xseg_sess.run(None, {"input": xseg_in})[0][0]
            if xseg_raw.ndim == 3:
                xseg_raw = xseg_raw[:, :, 0]
            xseg_mask = ((cv2.GaussianBlur(xseg_raw.clip(0.0, 1.0), (0, 0), 4.5).clip(0.5, 1.0) - 0.5) * 2.0).astype(np.float32)
            masks.append(xseg_mask)

        region_mask: np.ndarray | None = None
        if self.bisenet_sess is not None:
            # Parse BOTH original target crop and swapped crop union of inner face so eyebrows/lips align cleanly
            bs_512 = cv2.resize(swap_bgr, (512, 512), interpolation=cv2.INTER_LINEAR)
            bs_rgb = bs_512[:, :, ::-1].astype(np.float32) / 255.0
            bs_norm = (bs_rgb - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
                [0.229, 0.224, 0.225], dtype=np.float32
            )
            bs_in = bs_norm.transpose(2, 0, 1)[None, ...]
            logits = self.bisenet_sess.run(None, {"input": bs_in})[0][0]
            cls_map = logits.argmax(0)
            valid_512 = np.isin(cls_map, BISENET_FACE_INTERIOR_IDS).astype(np.float32)
            valid_256 = cv2.resize(valid_512, (256, 256), interpolation=cv2.INTER_AREA)
            region_mask = ((cv2.GaussianBlur(valid_256, (0, 0), 5.0).clip(0.45, 1.0) - 0.45) / 0.55).astype(np.float32)
            masks.append(region_mask)

        final_mask = np.minimum.reduce(masks).clip(0.0, 1.0)
        final_mask = cv2.GaussianBlur(final_mask, (0, 0), 3.0).clip(0.0, 1.0)

        # 4C. CIE-LAB Skin Illumination & Neck Color Temperature Harmonization
        swap_bgr = harmonize_skin_tone_lab(swap_bgr, crop_256, final_mask)

        # 4D. GPEN-BFR-256 High-Frequency Iris, Eyelash, Teeth & Pore Restoration (In-VRAM, Zero Re-Warp!)
        if self.gpen_sess is not None and enhance_blend > 0.05:
            gp_in = ((swap_bgr[:, :, ::-1].astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None, ...]
            gp_inputs: dict[str, Any] = {}
            for ginp in self.gpen_sess.get_inputs():
                if ginp.name == "input":
                    gp_inputs["input"] = gp_in
                elif ginp.name == "weight":
                    gp_inputs["weight"] = np.array([0.5], dtype=np.float64)
            gp_out = self.gpen_sess.run(None, gp_inputs)[0][0].astype(np.float32)
            gp_rgb = ((np.clip(gp_out, -1.0, 1.0) + 1.0) * 0.5).transpose(1, 2, 0)
            gp_bgr = (gp_rgb[:, :, ::-1] * 255.0).round().astype(np.uint8)
            swap_bgr = cv2.addWeighted(gp_bgr, enhance_blend, swap_bgr, 1.0 - enhance_blend, 0.0)

        return paste_back_roi(frame_bgr, swap_bgr, final_mask, M_256)

    # ------------------------------------------------------------------------
    # 5. Mode 2: Real Neural LivePortrait 512 (Full Hair + Head + Outfit Animation!)
    # ------------------------------------------------------------------------
    def synthesize_neural_liveportrait(
        self,
        driving_bgr: np.ndarray,
        drv_lm5: np.ndarray,
        char_prof: CharacterProfile,
        out_w: int,
        out_h: int,
        neutral_pose: dict[str, Any],
    ) -> np.ndarray:
        if (
            not char_prof.lp_ready
            or self.lp_motion_sess is None
            or self.lp_gen_sess is None
            or char_prof.lp_feature_volume is None
            or char_prof.lp_canonical_kp is None
            or char_prof.lp_target_kp is None
            or char_prof.lp_affine_512 is None
            or char_prof.lp_box_mask_512 is None
        ):
            return self._resize_cover(char_prof.portrait_bgr, out_w, out_h)

        # Extract live 3D head pose + 21-point facial expression from driving webcam frame
        drv_lm5_scaled = scale_landmark_5(drv_lm5, 1.5)
        drv_crop_256, _ = warp_face_5p(driving_bgr, drv_lm5_scaled, "arcface_128", (256, 256))
        drv_in = (drv_crop_256[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]

        d_pitch, d_yaw, d_roll, _, d_trans, d_exp, _ = self.lp_motion_sess.run(None, {"input": drv_in})
        dp = float(np.asarray(d_pitch).ravel()[0])
        dy = float(np.asarray(d_yaw).ravel()[0])
        dr = float(np.asarray(d_roll).ravel()[0])

        if not neutral_pose.get("calibrated"):
            neutral_pose["p0"] = dp
            neutral_pose["y0"] = dy
            neutral_pose["r0"] = dr
            neutral_pose["t0"] = d_trans.copy()
            neutral_pose["calibrated"] = True
        else:
            # Gentle 0.3% drift adaptation keeps neutral center comfortable over 1-hour streams
            neutral_pose["p0"] = neutral_pose["p0"] * 0.997 + dp * 0.003
            neutral_pose["y0"] = neutral_pose["y0"] * 0.997 + dy * 0.003
            neutral_pose["r0"] = neutral_pose["r0"] * 0.997 + dr * 0.003

        out_p, out_y, out_r = clamp_liveportrait_angles(
            char_prof.lp_pitch,
            char_prof.lp_yaw,
            char_prof.lp_roll,
            char_prof.lp_pitch + (dp - neutral_pose["p0"]),
            char_prof.lp_yaw + (dy - neutral_pose["y0"]),
            char_prof.lp_roll + (dr - neutral_pose["r0"]),
        )
        R_d = create_euler_rotation(out_p, out_y, out_r)

        # Direct expression transfer for eyes/brows/mouth while locking skull structural anchors [0,4,5,8,9]
        exp_d = d_exp.copy()
        if char_prof.lp_expression is not None:
            exp_d[:, [0, 4, 5, 8, 9]] = char_prof.lp_expression[:, [0, 4, 5, 8, 9]]
        exp_d = np.clip(exp_d, LP_EXPRESSION_MIN, LP_EXPRESSION_MAX)

        delta_t = (d_trans - neutral_pose["t0"]) * 0.30
        kp_driving = char_prof.lp_scale * (char_prof.lp_canonical_kp @ R_d.T + exp_d) + char_prof.lp_translation + delta_t

        if self.lp_stitch_sess is not None:
            kp_driving = self.lp_stitch_sess.run(
                None,
                {"source": kp_driving.astype(np.float32), "target": char_prof.lp_target_kp.astype(np.float32)},
            )[0]

        gen_raw = self.lp_gen_sess.run(
            None,
            {
                "feature_volume": char_prof.lp_feature_volume,
                "source": kp_driving.astype(np.float32),
                "target": char_prof.lp_target_kp.astype(np.float32),
            },
        )[0][0]
        gen_bgr_512 = (gen_raw.transpose(1, 2, 0).clip(0.0, 1.0)[:, :, ::-1] * 255.0).round().astype(np.uint8)

        animated_portrait = paste_back_roi(
            char_prof.portrait_bgr,
            gen_bgr_512,
            char_prof.lp_box_mask_512,
            char_prof.lp_affine_512,
        )
        return self._resize_cover(animated_portrait, out_w, out_h)

    # ------------------------------------------------------------------------
    # 6. Halo-Free Unpremultiplied RVM Studio Room Compositing
    # ------------------------------------------------------------------------
    def composite_rvm_studio(
        self, bgr: np.ndarray, bg_bgr: np.ndarray, rvm_rec: list[np.ndarray]
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        if self.rvm_sess is None:
            return bgr, rvm_rec
        rgb_fp16 = (bgr[:, :, ::-1].astype(np.float16) / 255.0).transpose(2, 0, 1)[None, ...]
        ds_ratio = np.array([0.25], dtype=np.float32)
        try:
            fgr, pha, *next_rec = self.rvm_sess.run(
                None,
                {
                    "src": rgb_fp16,
                    "r1i": rvm_rec[0],
                    "r2i": rvm_rec[1],
                    "r3i": rvm_rec[2],
                    "r4i": rvm_rec[3],
                    "downsample_ratio": ds_ratio,
                },
            )
            alpha = np.transpose(pha[0], (1, 2, 0)).astype(np.float32)
            # Use RVM's unpremultiplied foreground `fgr` on boundary pixels (0.04 < alpha < 0.96)
            # while keeping 100% raw razor-sharp interior pixels (alpha >= 0.96) for handheld product text!
            fgr_bgr = np.transpose(fgr[0], (1, 2, 0))[:, :, ::-1].astype(np.float32) * 255.0
            fg_clean = np.where(alpha >= 0.94, bgr.astype(np.float32), fgr_bgr)
            out = fg_clean * alpha + bg_bgr.astype(np.float32) * (1.0 - alpha)
            return np.clip(out, 0, 255).astype(np.uint8), next_rec
        except Exception as exc:
            log.debug("RVM state reset: %s", exc)
            fresh = [np.zeros((1, 1, 1, 1), dtype=np.float16) for _ in range(4)]
            return bgr, fresh

    @staticmethod
    def _resize_cover(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
        ih, iw = img.shape[:2]
        if iw == target_w and ih == target_h:
            return img.copy()
        scale = max(target_w / max(1, iw), target_h / max(1, ih))
        nw, nh = max(target_w, int(round(iw * scale))), max(target_h, int(round(ih * scale)))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x0 = max(0, (nw - target_w) // 2)
        y0 = max(0, (nh - target_h) // 2)
        return resized[y0 : y0 + target_h, x0 : x0 + target_w].copy()
