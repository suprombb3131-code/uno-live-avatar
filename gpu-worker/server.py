#!/usr/bin/env python3
"""
U-NO Live Avatar Studio — Real-Time 30 FPS HyperReal v2.0 GPU Streaming Server
Standalone Production Engine (Zero Runtime Install — Pre-Baked Docker Image Ready)

Modes:
  - faceswap     : HyperSwap 256 FP16 + XSeg Hand/Product Shield + BiSeNet Contour
                   + CIE-LAB Neck/Light Harmonizer + GPEN-256 + Halo-Free RVM Studio Matting
  - liveportrait : Real 4-Network KwaiVGI Neural LivePortrait 512 SPADE Generator
                   (Full Hair + Head + Neck + Outfit 1-Photo Reenactment + Optional Studio Matting)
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
import sys
import time
from typing import Any

# Preload CUDA 12 & cuDNN 9 shared libraries into RTLD_GLOBAL if running inside PyTorch/CUDA container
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
    pass

import cv2
from fastapi import FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from scipy import signal as sp_signal

try:
    import av
    from aiortc import MediaStreamTrack, RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription
    from aiortc.contrib.media import MediaRelay

    HAS_WEBRTC = True
except Exception:
    HAS_WEBRTC = False
    MediaRelay = None

from hyperreal_engine import CharacterProfile, HyperRealModelHub, OneEuroLandmarkFilter

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("uno-gpu-live")

MODEL_ROOT = Path(os.environ.get("UNO_MODEL_DIR", "/opt/uno-live/models"))
if not MODEL_ROOT.exists() and Path("/workspace/uno-live/models").exists():
    MODEL_ROOT = Path("/workspace/uno-live/models")

WORKER_SECRET = os.environ.get("UNO_WORKER_SECRET", "").strip()

app = FastAPI(title="U-NO HyperReal Live Avatar GPU Engine", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

HUB = HyperRealModelHub(MODEL_ROOT)
relay = MediaRelay() if HAS_WEBRTC else None
LAST_ACTIVITY_TS: float = time.time()


def verify_secret(x_worker_secret: str | None) -> None:
    if WORKER_SECRET and (x_worker_secret or "").strip() != WORKER_SECRET:
        raise HTTPException(status_code=403, detail="Invalid worker secret")


def decode_data_url_bgr(data_url: str | None) -> np.ndarray | None:
    if not data_url or "," not in data_url:
        return None
    try:
        raw = base64.b64decode(data_url.split(",", 1)[1])
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception as exc:
        log.warning("Failed decoding data URL image: %s", exc)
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


@dataclasses.dataclass
class SessionConfig:
    engine_mode: str = "faceswap"
    character_id: str = "preset_praew"
    bg_scene_id: str = "modern_shelf"
    beauty_level: int = 75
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
    """Per-session AI state: Temporal 1-Euro landmark stabilizer, LivePortrait neutral pose, RVM tensors, RTMP."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.config = SessionConfig()
        self.custom_profile: CharacterProfile | None = None
        self.custom_bg_bgr: np.ndarray | None = None
        self.cached_bg: tuple[str, int, int, np.ndarray] | None = None
        self.lm_filter = OneEuroLandmarkFilter(min_cutoff=1.6, beta=0.045)
        self.lp_neutral_pose: dict[str, Any] = {}
        self.rvm_rec = [np.zeros((1, 1, 1, 1), dtype=np.float16) for _ in range(4)]
        self.rtmp = RtmpBroadcaster()
        self.ws_viewers: set[WebSocket] = set()
        self.publisher_pc: Any = None
        self.viewer_pcs: set[Any] = set()
        self.output_video_track: Any = None
        self.output_audio_track: Any = None
        self.video_delay_queue: deque[Any] = deque(maxlen=12)
        self.audio_latency_sec = 0.0

    def update_config(self, payload: dict[str, Any]) -> None:
        prev_char = self.config.character_id
        prev_mode = self.config.engine_mode

        if "engineMode" in payload and payload["engineMode"]:
            self.config.engine_mode = str(payload["engineMode"])
        if "characterId" in payload and payload["characterId"]:
            self.config.character_id = str(payload["characterId"])
        if "bgSceneId" in payload and payload["bgSceneId"]:
            self.config.bg_scene_id = str(payload["bgSceneId"])
        if "beautyLevel" in payload and payload["beautyLevel"] is not None:
            self.config.beauty_level = int(payload["beautyLevel"])
        if "rvcEnabled" in payload and payload["rvcEnabled"] is not None:
            self.config.rvc_enabled = bool(payload["rvcEnabled"])
            self.audio_latency_sec = 0.11 if self.config.rvc_enabled else 0.0
        if "rvcVoiceId" in payload and payload["rvcVoiceId"]:
            self.config.rvc_voice_id = str(payload["rvcVoiceId"])

        char_img = decode_data_url_bgr(payload.get("characterDataUrl"))
        if char_img is not None:
            self.custom_profile = HUB.build_character_profile(self.config.character_id, char_img)

        bg_img = decode_data_url_bgr(payload.get("bgSceneDataUrl"))
        if bg_img is not None:
            self.custom_bg_bgr = bg_img
            self.cached_bg = None

        if self.config.character_id != prev_char or self.config.engine_mode != prev_mode:
            self.lp_neutral_pose.clear()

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
        return self.custom_profile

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

    def apply_fast_studio_relight(self, bgr: np.ndarray) -> np.ndarray:
        """Ultra-fast (<4ms) half-scale bilateral soft-glow + studio color temperature relighting."""
        beauty = self.config.beauty_level
        if beauty > 15:
            h, w = bgr.shape[:2]
            small = cv2.resize(bgr, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
            sigma = int(10 + beauty * 0.25)
            smooth_small = cv2.bilateralFilter(small, d=5, sigmaColor=sigma, sigmaSpace=sigma)
            smooth = cv2.resize(smooth_small, (w, h), interpolation=cv2.INTER_LINEAR)
            mix = min(0.38, beauty / 220.0)
            bgr = cv2.addWeighted(smooth, mix, bgr, 1.0 - mix, 1.2)

        scene = self.config.bg_scene_id
        if scene == "beauty_counter":
            bgr = np.clip(bgr.astype(np.float32) * np.array([1.01, 1.01, 1.04], dtype=np.float32), 0, 255).astype(np.uint8)
        elif scene in ("modern_shelf", "luxury_penthouse"):
            bgr = np.clip(bgr.astype(np.float32) * np.array([0.99, 1.01, 1.03], dtype=np.float32), 0, 255).astype(np.uint8)
        return bgr

    def process_video_bgr(self, frame_bgr: np.ndarray) -> np.ndarray:
        global LAST_ACTIVITY_TS
        LAST_ACTIVITY_TS = time.time()
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        out = frame_bgr

        prof = self.get_character_profile()
        det = HUB.detect_primary_face(frame_bgr, det_size=(320, 320), score_thresh=0.40)

        if prof is not None and det is not None:
            _, raw_lm5, _ = det
            smooth_lm5 = self.lm_filter(raw_lm5)

            if self.config.engine_mode == "liveportrait":
                # Mode 2: Full-Head, Hair, Neck & Outfit 512px Neural LivePortrait Reenactment!
                out = HUB.synthesize_neural_liveportrait(
                    driving_bgr=frame_bgr,
                    drv_lm5=smooth_lm5,
                    char_prof=prof,
                    out_w=w,
                    out_h=h,
                    neutral_pose=self.lp_neutral_pose,
                )
            else:
                # Mode 1: HyperSwap 256 Pro + XSeg Hand/Product Shield + BiSeNet + LAB Harmonize + GPEN-256!
                enhance_strength = float(np.interp(self.config.beauty_level, [0, 100], [0.45, 0.80]))
                out = HUB.synthesize_hyperswap_pro(
                    frame_bgr=frame_bgr,
                    drv_lm5=smooth_lm5,
                    char_prof=prof,
                    enhance_blend=enhance_strength,
                )
        elif prof is not None and self.config.engine_mode == "liveportrait":
            out = HyperRealModelHub._resize_cover(prof.portrait_bgr, w, h)

        # Studio Relighting + Halo-Free Unpremultiplied RVM Studio Matting
        out = self.apply_fast_studio_relight(out)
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
        if self.publisher_pc:
            await self.publisher_pc.close()
            self.publisher_pc = None
        for vpc in list(self.viewer_pcs):
            await vpc.close()
        self.viewer_pcs.clear()


ROOMS: dict[str, LiveAvatarRoom] = {}


@app.on_event("startup")
async def on_startup() -> None:
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, HUB.initialize)


@app.get("/health")
async def health_check(x_worker_secret: str | None = Header(default=None)) -> dict[str, Any]:
    verify_secret(x_worker_secret)
    return {
        "ok": HUB.ready,
        "engine": "hyperreal-v2.0",
        "active_sessions": len(ROOMS),
        "idle_seconds": round(max(0.0, time.time() - LAST_ACTIVITY_TS), 1),
        "providers": [p[0] if isinstance(p, tuple) else p for p in HUB.providers],
        "ort_diag": HUB.ort_diag,
        "faceswap_loaded": HUB.hyperswap_sess is not None,
        "liveportrait_loaded": HUB.lp_gen_sess is not None,
        "xseg_loaded": HUB.xseg_sess is not None,
        "bisenet_loaded": HUB.bisenet_sess is not None,
        "gpen_loaded": HUB.gpen_sess is not None,
        "rvm_loaded": HUB.rvm_sess is not None,
        "presets_cached": list(HUB.presets.keys()),
    }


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
    log.info("WS Live session %s connected (active_sessions=%d)", session_id, len(ROOMS))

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
    return {"ok": True, "rtmp_active": room.config.rtmp_active}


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
