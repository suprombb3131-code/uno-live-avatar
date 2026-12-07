"""
U-NO HyperReal v3.0 — VIP Full-Body Tier Engine (EditaLive + Wan2.2-Animate-14B)
Powered by GVCLab/EditaLive + Wan-AI/Wan2.2-Animate-14B + ViTPose-H WholeBody (133 Joints)
  - Full-body + 2-hand + facial skeletal animation & live text-prompted outfit/style editing
  - 133-joint ViTPose-H WholeBody + YOLOv10m tracking + Automatic Bone-Proportion Retargeting
  - Distilled 2-step causal flow-matching (custom_timesteps=[1000, 250]) + Flash-VAED + FP8 + VSA
  - Asynchronous chunk streamer (9 initial -> 12 causal frames) + 30 FPS sub-frame playback pacer
"""
from __future__ import annotations

from collections import deque
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np

log = logging.getLogger("uno-editalive-vip")

EDITALIVE_REPO_URL = "https://github.com/GVCLab/EditaLive.git"


def ensure_editalive_assets(root_dir: Path) -> Path:
    """Ensures GVCLab/EditaLive repo + Wan2.2-Animate-14B + EditaLive LoRAs + Flash-VAED exist."""
    repo_dir = root_dir / "EditaLive"
    if not (repo_dir / "editalive" / "pipeline" / "editalive_streaming.py").exists():
        log.info("Cloning GVCLab/EditaLive into %s ...", repo_dir)
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", EDITALIVE_REPO_URL, str(repo_dir)],
            check=True,
        )

    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    weights_dir = repo_dir / "weights"
    wan_marker = weights_dir / "Wan-Animate" / "process_checkpoint" / "pose2d" / "vitpose_h_wholebody.onnx"
    dit_marker = weights_dir / "Wan-Animate" / "diffusion_pytorch_model-00004-of-00004.safetensors"
    lora_marker = weights_dir / "EditaLive" / "editalive_streaming.safetensors"
    vaed_marker = weights_dir / "Flash-VAED" / "Flash_VAED_Wan.pth"

    if not (wan_marker.exists() and dit_marker.exists() and lora_marker.exists() and vaed_marker.exists()):
        log.info("Downloading Wan2.2-Animate-14B + EditaLive LoRAs + Flash-VAED into %s ...", weights_dir)
        dl_script = repo_dir / "tools" / "download_weights.py"
        clean_env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN") or v.startswith("hf_")}
        subprocess.run(
            [sys.executable, str(dl_script), "--weights-dir", str(weights_dir)],
            env=clean_env,
            check=True,
        )
    return repo_dir


def _resize_cover_exact(bgr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    scale = max(target_w / max(1, w), target_h / max(1, h))
    nw = max(target_w, int(round(w * scale)))
    nh = max(target_h, int(round(h * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    x0 = (nw - target_w) // 2
    y0 = max(0, min(nh - target_h, int((nh - target_h) * 0.25)))
    return resized[y0 : y0 + target_h, x0 : x0 + target_w].copy()


class OnlineWholeBodyRetargeter:
    """Extracts 133-joint ViTPose-H WholeBody + 68-pt face crops and optionally retargets limb
    bone lengths onto the reference character's proportions (`retarget_pose.py`)."""

    def __init__(self, repo_dir: Path, weights_dir: Path, width: int, height: int, device_str: str = "cuda:0") -> None:
        prep_dir = str(repo_dir / "editalive" / "utils" / "preprocess")
        if prep_dir not in sys.path:
            sys.path.insert(0, prep_dir)

        from human_visualization import draw_aapose_by_meta_new
        from pose2d import Pose2d
        from pose2d_utils import AAPoseMeta
        from retarget_pose import limbSeq, rescale_skeleton
        from utils import get_face_bboxes

        self._draw = draw_aapose_by_meta_new
        self._meta_cls = AAPoseMeta
        self._face_box = get_face_bboxes
        self._limb_seq = limbSeq
        self._rescale_skeleton = rescale_skeleton
        self.width = width
        self.height = height

        ckpt_base = weights_dir / "Wan-Animate" / "process_checkpoint"
        self.pose = Pose2d(
            str(ckpt_base / "pose2d" / "vitpose_h_wholebody.onnx"),
            detector_checkpoint=str(ckpt_base / "det" / "yolov10m.onnx"),
            device=device_str,
            vitpose_batch_size=12,
            smooth=True,
        )

    def compute_ref_bone_lengths(self, ref_rgb: np.ndarray) -> list[float] | None:
        try:
            metas = self.pose([ref_rgb])
            if not metas:
                return None
            kp = metas[0].get("keypoints_body")
            if kp is None:
                return None
            h, w = ref_rgb.shape[:2]
            lengths: list[float] = []
            for k1, k2 in self._limb_seq:
                p1, p2 = kp[k1 - 1], kp[k2 - 1]
                if p1 is None or p2 is None or len(p1) < 2 or len(p2) < 2:
                    lengths.append(0.0)
                else:
                    dx = (float(p1[0]) - float(p2[0])) * w
                    dy = (float(p1[1]) - float(p2[1])) * h
                    lengths.append(float((dx * dx + dy * dy) ** 0.5))
            return lengths
        except Exception as exc:
            log.warning("Reference skeleton calibration skipped: %s", exc)
            return None

    def extract_batch(
        self, rgb_frames: list[np.ndarray], ref_bone_lengths: list[float] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        poses: list[np.ndarray] = []
        faces: list[np.ndarray] = []
        metas = self.pose(rgb_frames)
        for img, meta in zip(rgb_frames, metas):
            ih, iw = img.shape[:2]
            try:
                box = self._face_box(meta["keypoints_face"][:, :2], scale=1.3, image_shape=(ih, iw))
                x0, x1, y0, y1 = [int(v) for v in box]
                face_crop = img[max(0, y0) : min(ih, y1), max(0, x0) : min(iw, x1)]
                if face_crop.size == 0:
                    raise ValueError("empty face")
            except Exception:
                # Fallback upper-center crop if user turns 90 deg or steps briefly back
                side = max(32, min(ih, iw) // 3)
                cx, cy = iw // 2, ih // 4
                face_crop = img[max(0, cy - side // 2) : min(ih, cy + side // 2), max(0, cx - side // 2) : min(iw, cx + side // 2)]

            faces.append(cv2.resize(face_crop, (512, 512), interpolation=cv2.INTER_LINEAR))

            # Optional limb bone-length retargeting onto character body proportions
            if ref_bone_lengths is not None and meta.get("keypoints_body") is not None:
                try:
                    kp_body = meta["keypoints_body"]
                    ratios: list[float] = []
                    for idx, (k1, k2) in enumerate(self._limb_seq):
                        p1, p2 = kp_body[k1 - 1], kp_body[k2 - 1]
                        ref_len = ref_bone_lengths[idx] if idx < len(ref_bone_lengths) else 0.0
                        if p1 is None or p2 is None or ref_len <= 2.0:
                            ratios.append(1.0)
                        else:
                            dx = (float(p1[0]) - float(p2[0])) * iw
                            dy = (float(p1[1]) - float(p2[1])) * ih
                            drv_len = max(2.0, float((dx * dx + dy * dy) ** 0.5))
                            ratios.append(float(np.clip(ref_len / drv_len, 0.72, 1.35)))
                    rescaled = self._rescale_skeleton(ih, iw, [list(p) if p is not None else None for p in kp_body], ratios)
                    for bi, pt in enumerate(rescaled):
                        if pt is not None and kp_body[bi] is not None:
                            meta["keypoints_body"][bi][0] = float(np.clip(pt[0] / iw, 0.0, 1.0))
                            meta["keypoints_body"][bi][1] = float(np.clip(pt[1] / ih, 0.0, 1.0))
                except Exception:
                    pass

            canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            pose_meta = self._meta_cls.from_humanapi_meta(meta).resize(self.width, self.height)
            poses.append(self._draw(canvas, pose_meta))

        return np.stack(poses, axis=0), np.stack(faces, axis=0)


class EditaLiveWanHub:
    """Singleton GPU holder for VIP Full-Body EditaLive / Wan2.2-Animate-14B Streaming Pipeline."""

    def __init__(self, model_root: Path) -> None:
        self.model_root = model_root
        self.repo_dir: Path | None = None
        self.pipeline: Any = None
        self.retargeter_portrait: OnlineWholeBodyRetargeter | None = None
        self.retargeter_landscape: OnlineWholeBodyRetargeter | None = None
        self.ready: bool = False
        self.loading: bool = False
        self.error: str = ""
        self.last_chunk_error: str = ""
        self.gpu_lock = threading.Lock()
        self.last_chunk_ms: float = 0.0

    def initialize(self) -> bool:
        if self.ready:
            return True
        if self.loading:
            return False
        self.loading = True
        try:
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA GPU is required for VIP Wan2.2-Animate-14B")

            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if vram_gb < 36.0:
                raise RuntimeError(
                    f"VIP Wan2.2-Animate-14B requires >=40GB VRAM (L40S 48GB / H100 80GB), current card has {vram_gb:.1f}GB"
                )

            self.repo_dir = ensure_editalive_assets(self.model_root)
            repo_str = str(self.repo_dir)
            if repo_str not in sys.path:
                sys.path.insert(0, repo_str)

            import types
            import torch.nn.functional as F

            try:
                import flash_attn as _real_fa  # noqa: F401
            except ImportError:
                log.info("Installing universal PyTorch CUDA 12.4 FlashAttention-2 SDPA shim for flash_attn ...")
                fa_mod = types.ModuleType("flash_attn")

                def _flash_attn_func(
                    q: Any,
                    k: Any,
                    v: Any,
                    dropout_p: float = 0.0,
                    softmax_scale: float | None = None,
                    causal: bool = False,
                    window_size: tuple[int, int] = (-1, -1),
                    alibi_slopes: Any = None,
                    deterministic: bool = False,
                    return_attn_probs: bool = False,
                ) -> Any:
                    # q: [B, Sq, Hq, D], k/v: [B, Sk, Hk, D]
                    qt = q.transpose(1, 2)
                    kt = k.transpose(1, 2)
                    vt = v.transpose(1, 2)
                    if qt.size(1) != kt.size(1):
                        rep = qt.size(1) // kt.size(1)
                        kt = kt.repeat_interleave(rep, dim=1)
                        vt = vt.repeat_interleave(rep, dim=1)
                    out = F.scaled_dot_product_attention(
                        qt, kt, vt, dropout_p=dropout_p, is_causal=causal, scale=softmax_scale
                    )
                    return out.transpose(1, 2).contiguous()

                def _flash_attn_varlen_func(
                    q: Any,
                    k: Any,
                    v: Any,
                    cu_seqlens_q: Any,
                    cu_seqlens_k: Any,
                    max_seqlen_q: int,
                    max_seqlen_k: int,
                    dropout_p: float = 0.0,
                    softmax_scale: float | None = None,
                    causal: bool = False,
                    window_size: tuple[int, int] = (-1, -1),
                    alibi_slopes: Any = None,
                    deterministic: bool = False,
                    return_attn_probs: bool = False,
                    block_table: Any = None,
                ) -> Any:
                    # Fast zero-loop path when batch sequences are uniform length (99.9% of DiT calls)
                    bsz = int(cu_seqlens_q.numel()) - 1
                    hq, d_q = q.size(1), q.size(2)
                    hk, d_v = k.size(1), v.size(2)
                    if bsz > 0 and q.size(0) == bsz * max_seqlen_q and k.size(0) == bsz * max_seqlen_k:
                        qt = q.view(bsz, max_seqlen_q, hq, d_q).transpose(1, 2)
                        kt = k.view(bsz, max_seqlen_k, hk, d_q).transpose(1, 2)
                        vt = v.view(bsz, max_seqlen_k, hk, d_v).transpose(1, 2)
                        if hq != hk:
                            rep = hq // hk
                            kt = kt.repeat_interleave(rep, dim=1)
                            vt = vt.repeat_interleave(rep, dim=1)
                        out = F.scaled_dot_product_attention(
                            qt, kt, vt, dropout_p=dropout_p, is_causal=causal, scale=softmax_scale
                        )
                        return out.transpose(1, 2).reshape(q.size(0), hq, d_v)

                    # Variable-length fallback
                    cu_q = cu_seqlens_q.tolist()
                    cu_k = cu_seqlens_k.tolist()
                    outs = []
                    for bi in range(bsz):
                        q0, q1 = int(cu_q[bi]), int(cu_q[bi + 1])
                        k0, k1 = int(cu_k[bi]), int(cu_k[bi + 1])
                        if q1 <= q0:
                            continue
                        qi = q[q0:q1].unsqueeze(0).transpose(1, 2)
                        ki = k[k0:k1].unsqueeze(0).transpose(1, 2)
                        vi = v[k0:k1].unsqueeze(0).transpose(1, 2)
                        if hq != hk:
                            rep = hq // hk
                            ki = ki.repeat_interleave(rep, dim=1)
                            vi = vi.repeat_interleave(rep, dim=1)
                        oi = F.scaled_dot_product_attention(
                            qi, ki, vi, dropout_p=dropout_p, is_causal=causal, scale=softmax_scale
                        )
                        outs.append(oi.transpose(1, 2).squeeze(0))
                    return torch.cat(outs, dim=0) if outs else q.new_zeros((0, hq, d_v))

                fa_mod.flash_attn_func = _flash_attn_func
                fa_mod.flash_attn_varlen_func = _flash_attn_varlen_func
                sys.modules["flash_attn"] = fa_mod

            # Avoid 45-second first-chunk Triton max-autotune stall on elementwise quant_fp8
            try:
                import editalive.utils.fp8_linear as _fp8_mod

                if hasattr(_fp8_mod, "quant_fp8") and hasattr(_fp8_mod.quant_fp8, "__wrapped__"):
                    _fp8_mod.quant_fp8 = _fp8_mod.quant_fp8.__wrapped__
            except Exception:
                pass

            from editalive.configs import editalive_14B
            from editalive.pipeline.editalive_streaming import EditaLiveStreamingPipeline

            weights_dir = self.repo_dir / "weights"
            wan_dir = weights_dir / "Wan-Animate"
            loras = [
                str(weights_dir / "EditaLive" / f)
                for f in ("editalive_edit.safetensors", "lightx2v.safetensors", "editalive_streaming.safetensors")
            ]
            fast_dec = str(weights_dir / "Flash-VAED" / "Flash_VAED_Wan.pth")
            cc_major, cc_minor = torch.cuda.get_device_capability(0)
            use_fp8 = (cc_major, cc_minor) >= (8, 9)  # L40S (8.9) & H100 (9.0) native FP8!

            t0 = time.perf_counter()
            self.pipeline = EditaLiveStreamingPipeline.from_pretrained(
                model_path=str(wan_dir),
                config=editalive_14B,
                device=torch.device("cuda:0"),
                weight_dtype=torch.bfloat16,
                t5_cpu=False,
                lora_paths=loras,
                fp8=use_fp8,
                low_vram="off",
                fast_decode=True,
                vsa_sparsity=0.75,
                vsa_backend="sdpa",
                vsa_tile_size=(1, 8, 8),
                vsa_sink_frames=1,
                fast_decoder_pth=fast_dec,
            )
            self.retargeter_portrait = OnlineWholeBodyRetargeter(self.repo_dir, weights_dir, 384, 672, "cuda:0")
            self.retargeter_landscape = OnlineWholeBodyRetargeter(self.repo_dir, weights_dir, 672, 384, "cuda:0")
            log.info(
                "VIP Wan2.2-Animate-14B + EditaLive loaded in %.1fs (fp8=%s, VRAM=%.1fGB)!",
                time.perf_counter() - t0,
                use_fp8,
                vram_gb,
            )
            self.ready = True
            self.error = ""
            return True
        except Exception as exc:
            self.error = str(exc)
            log.exception("Failed initializing VIP EditaLive/Wan-Animate: %s", exc)
            return False
        finally:
            self.loading = False


class EditaLiveWanSessionRunner:
    """Per-session causal streaming runner for VIP Full-Body Wan2.2-Animate-14B / EditaLive."""

    def __init__(self, hub: EditaLiveWanHub) -> None:
        self.hub = hub
        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._stopped = False
        self._session_key = ""
        self._ref_bgr: np.ndarray | None = None
        self._vip_prompt = "Best quality."
        self._use_camera_self_ref = False
        self._stream_session: Any = None
        self._ref_bones: list[float] | None = None
        self._target_wh: tuple[int, int] = (384, 672)
        self._in_rgb_queue: deque[np.ndarray] = deque(maxlen=36)
        self._out_bgr_queue: deque[np.ndarray] = deque(maxlen=48)
        self._last_bgr: np.ndarray | None = None
        self._prev_bgr: np.ndarray | None = None
        self._last_pop_ts: float = 0.0
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def configure(self, ref_key: str, portrait_bgr: np.ndarray | None, vip_prompt: str, camera_self_ref: bool) -> None:
        clean_prompt = (vip_prompt or "").strip() or "Best quality."
        new_key = f"{ref_key}::{int(camera_self_ref)}::{clean_prompt}"
        with self._lock:
            if new_key != self._session_key:
                self._session_key = new_key
                self._ref_bgr = portrait_bgr.copy() if portrait_bgr is not None else None
                self._vip_prompt = clean_prompt
                self._use_camera_self_ref = camera_self_ref
                self._in_rgb_queue.clear()
                self._out_bgr_queue.clear()
                if self._stream_session is not None:
                    try:
                        self._stream_session.close()
                    except Exception:
                        pass
                    self._stream_session = None

    def _close_stream_locked(self) -> None:
        if self._stream_session is not None:
            try:
                self._stream_session.close()
            except Exception:
                pass
            self._stream_session = None

    def _worker_loop(self) -> None:
        import torch

        while not self._stopped:
            self._wakeup.wait(timeout=0.06)
            self._wakeup.clear()
            if self._stopped:
                break
            if not self.hub.ready:
                if not self.hub.loading:
                    self.hub.initialize()
                time.sleep(0.1)
                continue

            with self._lock:
                sess = self._stream_session
                needed = 9 if sess is None else int(sess.expected_frames)
                if len(self._in_rgb_queue) < needed:
                    continue
                rgb_batch = [self._in_rgb_queue.popleft() for _ in range(needed)]
                skey = self._session_key
                ref_bgr = self._ref_bgr
                prompt = self._vip_prompt
                cam_self = self._use_camera_self_ref
                tw, th = self._target_wh

            try:
                with self.hub.gpu_lock, torch.no_grad():
                    t0 = time.perf_counter()
                    retargeter = (
                        self.hub.retargeter_portrait if th >= tw else self.hub.retargeter_landscape
                    )
                    assert retargeter is not None

                    if sess is None:
                        if cam_self or ref_bgr is None:
                            ref_rgb_resized = cv2.cvtColor(
                                _resize_cover_exact(cv2.cvtColor(rgb_batch[0], cv2.COLOR_RGB2BGR), tw, th),
                                cv2.COLOR_BGR2RGB,
                            )
                            self._ref_bones = None
                        else:
                            ref_rgb_resized = cv2.cvtColor(_resize_cover_exact(ref_bgr, tw, th), cv2.COLOR_BGR2RGB)
                            self._ref_bones = retargeter.compute_ref_bone_lengths(ref_rgb_resized)

                        if self.hub.pipeline._active_session is not None:
                            try:
                                self.hub.pipeline._active_session.close()
                            except Exception:
                                self.hub.pipeline._clear_stream_state()
                                self.hub.pipeline._active_session = None

                        sess = self.hub.pipeline.stream_start(
                            ref_rgb_resized,
                            prompt=prompt,
                            seed=42,
                            fast_decode=True,
                            offload_model=True,
                            sampling_steps=2,
                            custom_timesteps=(1000, 250),
                        )
                        with self._lock:
                            if skey == self._session_key:
                                self._stream_session = sess
                            else:
                                sess.close()
                                continue

                    poses_np, faces_np = retargeter.extract_batch(rgb_batch, self._ref_bones)
                    noise = torch.randn(
                        sess.noise_shape,
                        device=self.hub.pipeline.device,
                        dtype=torch.float32,
                        generator=sess.generator,
                    )
                    frames_pinned, ready_evt = sess.push((poses_np, faces_np), noise, display=True)
                    ready_evt.synchronize()
                    frames_rgb = frames_pinned.numpy()  # (T, H, W, 3) uint8
                    out_bgrs = [cv2.cvtColor(frames_rgb[i], cv2.COLOR_RGB2BGR) for i in range(frames_rgb.shape[0])]
                    self.hub.last_chunk_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    self.hub.last_chunk_error = ""

                with self._lock:
                    if skey == self._session_key:
                        for f in out_bgrs:
                            self._out_bgr_queue.append(f)
            except Exception as exc:
                import traceback

                self.hub.last_chunk_error = f"{exc} | {traceback.format_exc().splitlines()[-2]}"
                log.warning("VIP EditaLive/Wan chunk error: %s", self.hub.last_chunk_error)
                with self._lock:
                    self._close_stream_locked()
                time.sleep(0.1)

    def step_frame(self, driving_bgr: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
        """Pushes 1 live webcam frame and returns smooth temporally interpolated VIP output at 25-30 FPS."""
        is_portrait = out_h >= out_w
        tw, th = (384, 672) if is_portrait else (672, 384)
        drv_resized_bgr = _resize_cover_exact(driving_bgr, tw, th)
        drv_rgb = cv2.cvtColor(drv_resized_bgr, cv2.COLOR_BGR2RGB)

        with self._lock:
            if (tw, th) != self._target_wh:
                self._target_wh = (tw, th)
                self._close_stream_locked()
                self._in_rgb_queue.clear()
                self._out_bgr_queue.clear()

            # Sample input queue cleanly around ~16 FPS equivalent so causal chunks match real-time motion!
            self._in_rgb_queue.append(drv_rgb)
            needed = 9 if self._stream_session is None else int(self._stream_session.expected_frames)
            need_wake = len(self._in_rgb_queue) >= needed

        if need_wake:
            self._wakeup.set()

        now = time.perf_counter()
        with self._lock:
            qlen = len(self._out_bgr_queue)
            # Native Wan chunks represent ~16 FPS; pacing pop every ~58ms + sub-frame blending yields smooth 30 FPS!
            pop_interval = 0.048 if qlen > 14 else 0.060
            if qlen > 0 and (now - self._last_pop_ts >= pop_interval or self._prev_bgr is None):
                self._prev_bgr = self._last_bgr if self._last_bgr is not None else self._out_bgr_queue[0]
                self._last_bgr = self._out_bgr_queue.popleft()
                self._last_pop_ts = now
                cur = self._last_bgr
            elif self._last_bgr is not None and self._prev_bgr is not None:
                alpha = float(np.clip((now - self._last_pop_ts) / pop_interval, 0.0, 1.0))
                cur = cv2.addWeighted(self._prev_bgr, 1.0 - alpha, self._last_bgr, alpha, 0.0)
            elif self._ref_bgr is not None and not self._use_camera_self_ref:
                cur = _resize_cover_exact(self._ref_bgr, tw, th)
            else:
                cur = drv_resized_bgr

        if cur.shape[1] != out_w or cur.shape[0] != out_h:
            return cv2.resize(cur, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        return cur

    def close(self) -> None:
        self._stopped = True
        self._wakeup.set()
        with self._lock:
            self._close_stream_locked()
