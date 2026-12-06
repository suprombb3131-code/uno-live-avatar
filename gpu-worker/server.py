#!/usr/bin/env python3
"""
U-NO Live Avatar Studio — Real-Time Multi-Tier 3D Skeletal & Diffusion GPU Server (v3.0)
Standalone Production Engine (Pre-Baked Docker Image + Instant Worldwide GPU Attach)

Unified 3-Tier Engine Architecture:
  1. faceswap    (Standard 2 THB/min) : HyperSwap 256 FP16 + XSeg Hand/Product Occlusion Shield
                                        + BiSeNet + CIE-LAB Neck Harmonizer + GPEN-256 + Halo-Free RVM
  2. personalive (Standard 3 THB/min) : GVCLab/PersonaLive (CVPR 2026) 3D Canonical Pose-Guided
                                        Streaming Diffusion (Zero rubber face distortion on 40° turns!
                                        Synthesizes full 3D cheeks, hair, neck & shoulders + optional RVM)
  3. wan_vip     (VIP Room 6 THB/min) : GVCLab/EditaLive + Wan2.2-Animate-14B + ViTPose-H 133-Joint
                                        WholeBody Skeleton Retargeting + Flash-VAED + FP8 + Prompt Edit
"""
from __future__ import annotations

import asyncio
import base64
from collections import deque
import ctypes
import dataclasses
import glob
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

# Preload CUDA 12 & cuDNN 9 shared libraries into RTLD_GLOBAL so ONNXRuntime-GPU & PyTorch share CUDA cleanly
try:
    import torch

    _torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if os.path.isdir(_torch_lib):
        for _pat in ("libcudart.so*", "libcublas.so*", "libcublasLt.so*", "libcufft.so*", "libcurand.so*", "libcudnn*.so*"):
            for _so in sorted(glob.glob(os.path.join(_torch_lib, _pat))):
                try:
                    ctypes.CDLL(_so, mode=ctypes.RTLD_GLOBAL)
                except Exception:
                    pass
except Exception:
    torch = None  # type: ignore[assignment]

import cv2
from fastapi import FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import numpy as np

from editalive_wan_runner import EditaLiveWanHub, EditaLiveWanSessionRunner
from hyperreal_engine import CharacterProfile, HyperRealModelHub, OneEuroLandmarkFilter
from personalive_runner import PersonaLiveHub, PersonaLiveSessionRunner

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("uno-gpu-live-v3")

MODEL_ROOT = Path(os.environ.get("UNO_MODEL_DIR", "/opt/uno-live/models"))
if not MODEL_ROOT.exists() and Path("/workspace/uno-live/models").exists():
    MODEL_ROOT = Path("/workspace/uno-live/models")

WORKER_SECRET = os.environ.get("UNO_WORKER_SECRET", "").strip()
POD_TIER = os.environ.get("UNO_TIER", "standard").strip().lower()  # "standard" | "vip"
PRELOAD_PERSONALIVE = os.environ.get("UNO_PRELOAD_PERSONALIVE", "1").strip() not in ("0", "false", "no")

app = FastAPI(title="U-NO Multi-Tier 3D Live Avatar GPU Engine", version="3.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

HUB = HyperRealModelHub(MODEL_ROOT)
PERSONALIVE_HUB = PersonaLiveHub(MODEL_ROOT)
WAN_VIP_HUB = EditaLiveWanHub(MODEL_ROOT)
LAST_ACTIVITY_TS: float = time.time()


def verify_secret(x_worker_secret: str | None) -> None:
    if WORKER_SECRET and (x_worker_secret or "").strip() != WORKER_SECRET:
        raise HTTPException(status_code=403, detail="Invalid worker secret")


def decode_data_url_bgr(data_url: str | None) -> np.ndarray | None:
    if not data_url:
        return None
    try:
        b64_part = data_url.split(",", 1)[1] if "," in data_url else data_url
        raw = base64.b64decode(b64_part)
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception as exc:
        log.warning("Failed decoding base64 image: %s", exc)
        return None


def load_or_generate_studio_scene(scene_id: str, width: int, height: int) -> np.ndarray:
    """Loads photorealistic DSLR studio scene if baked on disk, else renders soft studio gradient."""
    scene_file = MODEL_ROOT / "scenes" / f"{scene_id}.jpg"
    if scene_file.exists():
        img = cv2.imread(str(scene_file))
        if img is not None:
            return HyperRealModelHub._resize_cover(img, width, height)

    palettes = {
        "modern_shelf": ((225, 236, 244), (192, 209, 222)),
        "beauty_counter": ((242, 228, 252), (225, 198, 246)),
        "luxury_penthouse": ((48, 54, 64), (26, 30, 38)),
        "fashion_boutique": ((245, 242, 238), (218, 214, 208)),
        "tech_neon": ((68, 28, 36), (32, 16, 18)),
    }
    top_c, bot_c = palettes.get(scene_id, palettes["modern_shelf"])
    grad = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    bg = (np.array(top_c, dtype=np.float32) * (1.0 - grad) + np.array(bot_c, dtype=np.float32) * grad).astype(np.uint8)
    return np.broadcast_to(bg, (height, width, 3)).copy()


def normalize_engine_mode(mode: str | None) -> str:
    m = (mode or "faceswap").strip().lower()
    if m in ("liveportrait", "personalive", "diffusion_3d", "guava"):
        return "personalive"
    if m in ("wan_vip", "editalive", "vip", "wan_animate"):
        return "wan_vip"
    return "faceswap"


@dataclasses.dataclass
class SessionConfig:
    engine_mode: str = "faceswap"
    character_id: str = "preset_praew"
    bg_scene_id: str = "modern_shelf"
    beauty_level: int = 75
    vip_prompt: str = "Best quality."
    vip_camera_self: bool = False
    rvc_enabled: bool = False
    rvc_voice_id: str = "thai_sweet_host"
    rtmp_targets: list[str] = dataclasses.field(default_factory=list)
    rtmp_active: bool = False


class RtmpBroadcaster:
    """Streams transformed 30fps video + synced audio directly to Facebook/TikTok/YouTube via NVENC."""

    def __init__(self, width: int = 720, height: int = 1280, fps: int = 30) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.proc: subprocess.Popen | None = None
        self.targets: list[str] = []

    def start(self, targets: list[str], width: int, height: int) -> None:
        clean_targets = [t.strip() for t in targets if t and t.strip().startswith(("rtmp://", "rtmps://"))]
        if not clean_targets:
            self.stop()
            return
        if self.proc is not None and clean_targets == self.targets and width == self.width and height == self.height:
            return

        self.stop()
        self.width = width - (width % 2)
        self.height = height - (height % 2)
        self.targets = clean_targets

        has_nvenc = shutil.which("ffmpeg") is not None and Path("/dev/nvidia0").exists()
        vcodec = (
            ["-c:v", "h264_nvenc", "-preset", "p4", "-tune", "ull", "-b:v", "4200k", "-maxrate", "4500k", "-bufsize", "8400k"]
            if has_nvenc
            else ["-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency", "-b:v", "3800k"]
        )
        if len(clean_targets) == 1:
            out_args = ["-f", "flv", clean_targets[0]]
        else:
            tee_spec = "|".join(f"[f=flv:onfail=ignore]{u}" for u in clean_targets)
            out_args = ["-f", "tee", "-map", "0:v", "-map", "1:a", tee_spec]

        cmd = [
            "ffmpeg",
            "-loglevel",
            "warning",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            str(self.fps),
            "-i",
            "pipe:0",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=channel_layout=stereo:sample_rate=44100",
            "-shortest",
            *vcodec,
            "-pix_fmt",
            "yuv420p",
            "-g",
            str(self.fps * 2),
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            *out_args,
        ]
        try:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            log.info("Started NVENC RTMP broadcaster -> %d target(s)", len(clean_targets))
        except Exception as exc:
            log.error("Failed starting FFmpeg RTMP: %s", exc)
            self.proc = None

    def push_bgr(self, frame_bgr: np.ndarray) -> None:
        if self.proc is None or self.proc.stdin is None:
            return
        if self.proc.poll() is not None:
            self.proc = None
            return
        try:
            if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
                frame_bgr = cv2.resize(frame_bgr, (self.width, self.height))
            self.proc.stdin.write(frame_bgr.tobytes())
        except Exception:
            self.stop()

    def stop(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
                self.proc.terminate()
            except Exception:
                pass
            self.proc = None
        self.targets = []


class LiveAvatarRoom:
    """Per-session AI state across HyperSwap 256 Pro, PersonaLive 3D Diffusion, and VIP Wan-Animate."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.config = SessionConfig()
        self.custom_profile: CharacterProfile | None = None
        self.custom_char_rev: int = 0
        self.custom_bg_bgr: np.ndarray | None = None
        self.cached_bg: tuple[str, int, int, np.ndarray] | None = None
        self.lm_filter = OneEuroLandmarkFilter(min_cutoff=1.6, beta=0.045)
        self.rvm_rec = [np.zeros((1, 1, 1, 1), dtype=np.float16) for _ in range(4)]
        self.pl_runner: PersonaLiveSessionRunner | None = None
        self.vip_runner: EditaLiveWanSessionRunner | None = None
        self.rtmp = RtmpBroadcaster()
        self.ws_viewers: set[WebSocket] = set()

    def _ensure_pl_runner(self) -> PersonaLiveSessionRunner:
        if self.pl_runner is None:
            self.pl_runner = PersonaLiveSessionRunner(PERSONALIVE_HUB)
        return self.pl_runner

    def _ensure_vip_runner(self) -> EditaLiveWanSessionRunner:
        if self.vip_runner is None:
            self.vip_runner = EditaLiveWanSessionRunner(WAN_VIP_HUB)
        return self.vip_runner

    def update_config(self, payload: dict[str, Any]) -> None:
        if "engineMode" in payload and payload["engineMode"]:
            self.config.engine_mode = normalize_engine_mode(str(payload["engineMode"]))
        if "characterId" in payload and payload["characterId"]:
            self.config.character_id = str(payload["characterId"])
        if "bgSceneId" in payload and payload["bgSceneId"]:
            self.config.bg_scene_id = str(payload["bgSceneId"])
        if "beautyLevel" in payload and payload["beautyLevel"] is not None:
            self.config.beauty_level = int(payload["beautyLevel"])
        if "vipPrompt" in payload and payload["vipPrompt"] is not None:
            self.config.vip_prompt = str(payload["vipPrompt"]).strip() or "Best quality."
        if "vipCameraSelf" in payload and payload["vipCameraSelf"] is not None:
            self.config.vip_camera_self = bool(payload["vipCameraSelf"])
        if "rvcEnabled" in payload and payload["rvcEnabled"] is not None:
            self.config.rvc_enabled = bool(payload["rvcEnabled"])
        if "rvcVoiceId" in payload and payload["rvcVoiceId"]:
            self.config.rvc_voice_id = str(payload["rvcVoiceId"])

        char_img = decode_data_url_bgr(payload.get("characterDataUrl"))
        if char_img is not None:
            self.custom_profile = HUB.build_character_profile(self.config.character_id, char_img)
            self.custom_char_rev += 1

        bg_img = decode_data_url_bgr(payload.get("bgSceneDataUrl"))
        if bg_img is not None:
            self.custom_bg_bgr = bg_img
            self.cached_bg = None

        if "rtmpTargets" in payload and isinstance(payload["rtmpTargets"], list):
            self.config.rtmp_targets = [str(x) for x in payload["rtmpTargets"]]
        if "rtmpActive" in payload:
            self.config.rtmp_active = bool(payload["rtmpActive"])
            if not self.config.rtmp_active:
                self.rtmp.stop()

    def get_character_profile(self) -> CharacterProfile | None:
        if self.config.character_id.startswith("cust_") and self.custom_profile is not None:
            return self.custom_profile
        if self.config.character_id in HUB.presets:
            return HUB.presets[self.config.character_id]
        if self.custom_profile is not None:
            return self.custom_profile
        return next(iter(HUB.presets.values()), None)

    def get_ref_cache_key(self) -> str:
        return f"{self.session_id}:{self.config.character_id}:r{self.custom_char_rev}"

    def get_studio_bg(self, width: int, height: int) -> np.ndarray | None:
        scene_id = self.config.bg_scene_id
        if scene_id == "original_bg":
            return None
        if scene_id.startswith("cust_") and self.custom_bg_bgr is not None:
            return HyperRealModelHub._resize_cover(self.custom_bg_bgr, width, height)
        if self.cached_bg and self.cached_bg[:3] == (scene_id, width, height):
            return self.cached_bg[3]
        rendered = load_or_generate_studio_scene(scene_id, width, height)
        self.cached_bg = (scene_id, width, height, rendered)
        return rendered

    def apply_fast_studio_relight(self, bgr: np.ndarray, subtle: bool = False) -> np.ndarray:
        """Ultra-fast (<3ms) half-scale bilateral soft-glow + studio color temperature relighting."""
        beauty = self.config.beauty_level
        if beauty > 15 and not subtle:
            h, w = bgr.shape[:2]
            small = cv2.resize(bgr, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
            sigma = int(10 + beauty * 0.25)
            smooth_small = cv2.bilateralFilter(small, d=5, sigmaColor=sigma, sigmaSpace=sigma)
            smooth = cv2.resize(smooth_small, (w, h), interpolation=cv2.INTER_LINEAR)
            mix = min(0.35, beauty / 230.0)
            bgr = cv2.addWeighted(smooth, mix, bgr, 1.0 - mix, 1.0)

        scene = self.config.bg_scene_id
        if scene == "beauty_counter":
            bgr = np.clip(bgr.astype(np.float32) * np.array([1.01, 1.01, 1.04], dtype=np.float32), 0, 255).astype(np.uint8)
        elif scene in ("modern_shelf", "luxury_penthouse"):
            bgr = np.clip(bgr.astype(np.float32) * np.array([0.99, 1.01, 1.03], dtype=np.float32), 0, 255).astype(np.uint8)
        return bgr

    def process_video_bgr(self, frame_bgr: np.ndarray, sync_wait: bool = False) -> np.ndarray:
        global LAST_ACTIVITY_TS
        LAST_ACTIVITY_TS = time.time()
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        out = frame_bgr
        mode = self.config.engine_mode
        prof = self.get_character_profile()

        if mode == "wan_vip" and (POD_TIER == "vip" or WAN_VIP_HUB.ready):
            # Mode 3: VIP Full-Body Wan2.2-Animate-14B + 133-Joint ViTPose Skeleton Retargeting
            vip = self._ensure_vip_runner()
            vip.configure(
                ref_key=self.get_ref_cache_key(),
                portrait_bgr=prof.portrait_bgr if prof is not None else None,
                vip_prompt=self.config.vip_prompt,
                camera_self_ref=self.config.vip_camera_self,
            )
            out = vip.step_frame(frame_bgr, w, h)
            out = self.apply_fast_studio_relight(out, subtle=True)
            bg = self.get_studio_bg(w, h)
            if bg is not None and not self.config.vip_camera_self:
                out, self.rvm_rec = HUB.composite_rvm_studio(out, bg, self.rvm_rec)

        elif mode in ("personalive", "wan_vip") and (PERSONALIVE_HUB.ready or PRELOAD_PERSONALIVE):
            # Mode 2: Standard 3D Skeletal Pose-Guided Streaming Diffusion (GVCLab/PersonaLive)
            if prof is not None:
                pl = self._ensure_pl_runner()
                pl.set_reference(self.get_ref_cache_key(), prof.portrait_bgr)
                out = pl.step_frame(frame_bgr, w, h, sync_wait=sync_wait)
            out = self.apply_fast_studio_relight(out, subtle=True)
            bg = self.get_studio_bg(w, h)
            if bg is not None:
                out, self.rvm_rec = HUB.composite_rvm_studio(out, bg, self.rvm_rec)

        else:
            # Mode 1: HyperSwap 256 Pro + XSeg Hand/Product Occlusion Shield + BiSeNet + LAB + GPEN-256
            det = HUB.detect_primary_face(frame_bgr, det_size=(320, 320), score_thresh=0.40)
            if prof is not None and det is not None:
                _, raw_lm5, _ = det
                smooth_lm5 = self.lm_filter(raw_lm5)
                enhance_strength = float(np.interp(self.config.beauty_level, [0, 100], [0.45, 0.80]))
                out = HUB.synthesize_hyperswap_pro(
                    frame_bgr=frame_bgr,
                    drv_lm5=smooth_lm5,
                    char_prof=prof,
                    enhance_blend=enhance_strength,
                )
            out = self.apply_fast_studio_relight(out, subtle=False)
            bg = self.get_studio_bg(w, h)
            if bg is not None:
                out, self.rvm_rec = HUB.composite_rvm_studio(out, bg, self.rvm_rec)

        if self.config.rtmp_active and self.config.rtmp_targets:
            self.rtmp.start(self.config.rtmp_targets, w, h)
            self.rtmp.push_bgr(out)

        HUB.ort_diag["last_gpu_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return out

    async def close(self) -> None:
        self.rtmp.stop()
        if self.pl_runner is not None:
            self.pl_runner.close()
            self.pl_runner = None
        if self.vip_runner is not None:
            self.vip_runner.close()
            self.vip_runner = None


ROOMS: dict[str, LiveAvatarRoom] = {}


def _startup_init_all() -> None:
    HUB.initialize()
    if POD_TIER == "vip":
        WAN_VIP_HUB.initialize()
    elif PRELOAD_PERSONALIVE:
        PERSONALIVE_HUB.initialize()


@app.on_event("startup")
async def on_startup() -> None:
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, _startup_init_all)


@app.get("/health")
async def health_check(x_worker_secret: str | None = Header(default=None)) -> dict[str, Any]:
    verify_secret(x_worker_secret)
    gpu_name = "CPU"
    vram_gb = 0.0
    if torch is not None and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)

    tier_ready = HUB.ready and (WAN_VIP_HUB.ready if POD_TIER == "vip" else (PERSONALIVE_HUB.ready or not PRELOAD_PERSONALIVE))
    return {
        "ok": tier_ready,
        "engine": f"hyperreal-v3.0-{POD_TIER}",
        "tier": POD_TIER,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "active_sessions": len(ROOMS),
        "idle_seconds": round(max(0.0, time.time() - LAST_ACTIVITY_TS), 1),
        "providers": [p[0] if isinstance(p, tuple) else p for p in HUB.providers],
        "ort_diag": HUB.ort_diag,
        "faceswap_loaded": HUB.hyperswap_sess is not None,
        "personalive_loaded": PERSONALIVE_HUB.ready,
        "personalive_batch_ms": PERSONALIVE_HUB.last_batch_ms,
        "personalive_error": PERSONALIVE_HUB.error,
        "wan_vip_loaded": WAN_VIP_HUB.ready,
        "wan_vip_chunk_ms": WAN_VIP_HUB.last_chunk_ms,
        "wan_vip_error": WAN_VIP_HUB.error or WAN_VIP_HUB.last_chunk_error,
        "rvm_loaded": HUB.rvm_sess is not None,
        "presets_cached": list(HUB.presets.keys()),
    }


@app.post("/debug/render_sequence")
async def debug_render_sequence(
    request: Request, x_worker_secret: str | None = Header(default=None)
) -> dict[str, Any]:
    """Protected synchronous verification endpoint for visual QA across head-turn / body-motion sequences."""
    verify_secret(x_worker_secret)
    body = await request.json()
    mode = normalize_engine_mode(body.get("engineMode") or "personalive")
    char_id = str(body.get("characterId") or "preset_nana")
    bg_id = str(body.get("bgSceneId") or "luxury_penthouse")
    frames_b64: list[str] = body.get("framesB64") or []
    if not frames_b64:
        raise HTTPException(status_code=400, detail="framesB64 required")

    loop = asyncio.get_event_loop()

    def _run_seq() -> dict[str, Any]:
        room = LiveAvatarRoom("qa_verify")
        room.update_config({"engineMode": mode, "characterId": char_id, "bgSceneId": bg_id})
        if body.get("characterDataUrl"):
            room.update_config({"characterDataUrl": body["characterDataUrl"]})
        prof = room.get_character_profile()
        if prof is None:
            raise RuntimeError(f"Character {char_id} not found")

        in_bgrs = [decode_data_url_bgr(b) for b in frames_b64]
        in_bgrs = [f for f in in_bgrs if f is not None]
        if not in_bgrs:
            raise RuntimeError("No valid decoded frames")

        out_jpegs_b64: list[str] = []
        timings_ms: list[float] = []

        if mode == "personalive" and PERSONALIVE_HUB.ready:
            from personalive_runner import crop_upper_portrait_square, frame_square_to_canvas

            ref_512 = crop_upper_portrait_square(prof.portrait_bgr, 512)
            drv_512 = [crop_upper_portrait_square(f, 512) for f in in_bgrs]
            # Pad to multiple of 4 and run 2 warm-up chunks so temporal FIFO outputs crisp denoised frames
            while len(drv_512) % 4 != 0:
                drv_512.append(drv_512[-1])
            ref_key = f"qa:{char_id}:{int(time.time())}"
            _ = PERSONALIVE_HUB.infer_chunk(ref_key, ref_512, drv_512[:4])
            _ = PERSONALIVE_HUB.infer_chunk(ref_key, ref_512, drv_512[:4])

            rendered_all: list[np.ndarray] = []
            for idx in range(0, len(drv_512), 4):
                t_c = time.perf_counter()
                chunk_out = PERSONALIVE_HUB.infer_chunk(ref_key, ref_512, drv_512[idx : idx + 4])
                timings_ms.append(round((time.perf_counter() - t_c) * 1000.0, 1))
                rendered_all.extend(chunk_out)

            # Flush temporal DDIM pipeline (3 step lag in 4-window FIFO) so final head-turn angles emerge!
            for _ in range(3):
                t_c = time.perf_counter()
                chunk_out = PERSONALIVE_HUB.infer_chunk(ref_key, ref_512, [drv_512[-1]] * 4)
                timings_ms.append(round((time.perf_counter() - t_c) * 1000.0, 1))
                rendered_all.extend(chunk_out)

            # Take the aligned window after the 3-chunk FIFO latency
            aligned = rendered_all[12 : 12 + len(in_bgrs)]
            if not aligned:
                aligned = rendered_all[-len(in_bgrs) :]

            for i, sq in enumerate(aligned):
                h, w = in_bgrs[min(i, len(in_bgrs) - 1)].shape[:2]
                framed = frame_square_to_canvas(sq, w, h)
                framed = room.apply_fast_studio_relight(framed, subtle=True)
                bg = room.get_studio_bg(w, h)
                if bg is not None:
                    framed, room.rvm_rec = HUB.composite_rvm_studio(framed, bg, room.rvm_rec)
                ok, enc = cv2.imencode(".jpg", framed, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                if ok:
                    out_jpegs_b64.append(base64.b64encode(enc.tobytes()).decode("ascii"))
        else:
            for f in in_bgrs:
                t_c = time.perf_counter()
                out_f = room.process_video_bgr(f, sync_wait=True)
                timings_ms.append(round((time.perf_counter() - t_c) * 1000.0, 1))
                ok, enc = cv2.imencode(".jpg", out_f, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                if ok:
                    out_jpegs_b64.append(base64.b64encode(enc.tobytes()).decode("ascii"))

        return {
            "ok": True,
            "mode": mode,
            "count": len(out_jpegs_b64),
            "timings_ms": timings_ms,
            "avg_chunk_ms": round(float(np.mean(timings_ms)), 1) if timings_ms else 0.0,
            "est_fps": round(4000.0 / float(np.mean(timings_ms)), 1)
            if (mode == "personalive" and timings_ms)
            else 0.0,
            "framesB64": out_jpegs_b64,
        }

    return await loop.run_in_executor(None, _run_seq)


@app.websocket("/ws/live")
async def ws_live_stream(ws: WebSocket) -> None:
    """Firewall-proof Real-Time 25-30 FPS Binary JPEG GPU Streaming over HTTPS/WSS 443."""
    secret = (ws.query_params.get("secret") or ws.headers.get("x-worker-secret") or "").strip()
    if WORKER_SECRET and secret != WORKER_SECRET:
        await ws.close(code=1008)
        return

    session_id = str(ws.query_params.get("sessionId") or "default")
    await ws.accept()

    old_room = ROOMS.pop(session_id, None)
    if old_room:
        await old_room.close()

    room = LiveAvatarRoom(session_id)
    ROOMS[session_id] = room
    loop = asyncio.get_event_loop()
    log.info("WS Live session %s connected (tier=%s, active_sessions=%d)", session_id, POD_TIER, len(ROOMS))

    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if "text" in msg and msg["text"]:
                data = json.loads(msg["text"])
                if data.get("type") == "config":
                    room.update_config(data.get("config") or {})
                    await ws.send_text(
                        json.dumps(
                            {
                                "type": "ack_config",
                                "engine": room.config.engine_mode,
                                "tier": POD_TIER,
                                "character": room.config.character_id,
                            }
                        )
                    )
            elif "bytes" in msg and msg["bytes"]:
                arr = np.frombuffer(msg["bytes"], dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                out_bgr = await loop.run_in_executor(None, room.process_video_bgr, bgr)
                ok, enc = cv2.imencode(".jpg", out_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
                if not ok:
                    continue
                out_bytes = enc.tobytes()
                await ws.send_bytes(out_bytes)
                if room.ws_viewers:
                    stale: list[WebSocket] = []
                    for vws in list(room.ws_viewers):
                        try:
                            await vws.send_bytes(out_bytes)
                        except Exception:
                            stale.append(vws)
                    for s in stale:
                        room.ws_viewers.discard(s)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        log.warning("WS Live session %s ended: %s", session_id, exc)
    finally:
        popped = ROOMS.pop(session_id, None)
        if popped:
            await popped.close()
        log.info("WS Live session %s cleaned up (remaining=%d)", session_id, len(ROOMS))


@app.websocket("/ws/viewer")
async def ws_obs_viewer(ws: WebSocket) -> None:
    """Read-only WSS receiver for OBS Studio / TikTok Live Studio Browser Source."""
    secret = (ws.query_params.get("secret") or ws.headers.get("x-worker-secret") or "").strip()
    if WORKER_SECRET and secret != WORKER_SECRET:
        await ws.close(code=1008)
        return
    session_id = str(ws.query_params.get("sessionId") or "")
    room = ROOMS.get(session_id)
    if not room:
        await ws.close(code=1008)
        return
    await ws.accept()
    room.ws_viewers.add(ws)
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
    except Exception:
        pass
    finally:
        room.ws_viewers.discard(ws)


@app.post("/session/{session_id}/config")
async def hot_update_session_config(
    session_id: str, request: Request, x_worker_secret: str | None = Header(default=None)
) -> dict[str, Any]:
    verify_secret(x_worker_secret)
    room = ROOMS.get(session_id)
    if not room:
        raise HTTPException(status_code=404, detail="Session not active on GPU worker")
    body = await request.json()
    room.update_config(body)
    return {"ok": True, "engine": room.config.engine_mode, "rtmp_active": room.config.rtmp_active}


@app.post("/session/cleanup")
async def cleanup_all_sessions(
    request: Request, x_worker_secret: str | None = Header(default=None)
) -> dict[str, Any]:
    verify_secret(x_worker_secret)
    try:
        body = await request.json()
    except Exception:
        body = {}
    target_sid = body.get("sessionId") if isinstance(body, dict) else None
    if target_sid:
        r = ROOMS.pop(str(target_sid), None)
        if r:
            await r.close()
    else:
        for sid in list(ROOMS.keys()):
            r = ROOMS.pop(sid, None)
            if r:
                await r.close()
    return {"ok": True, "active_sessions": len(ROOMS)}
