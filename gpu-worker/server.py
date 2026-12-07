#!/usr/bin/env python3
"""
U-NO Autonomous AI Live Studio — Real-Time 30 FPS Zero-Human Broadcast GPU & Home-PC Server (v4.0)
(gpu-worker/server.py)

100% AI-Only Autonomous Live Architecture:
  1. Studio Video Twin (20s Custom Loop OR 1-Photo Neural LivePortrait Loop) + MuseTalk 1.5 FP16 Lip-Sync
     + Automatic CPU/ONNX Syllable Jaw Fallback for Zero-Cost Home PC Mode (`localhost:8765` = 0 THB/min!)
  2. Action-Clip Bank (Product-pickup clips with live MuseTalk mouth) + Crisp Full HD Thai PiP Product Cards
  3. Autonomous Sales & Persona Brain + U-NO Custom Voice Library + `@username` Live Chat Radar + Anti-Ban Shield
  4. Frame-Locked 30 FPS Video (`0x01`) + 24 kHz PCM Audio (`0x02`) Streaming to:
     - Clean Broadcast Window (`/obs` & `/clean` — 1-click Window/Browser Capture with BOTH Video + Audio!)
     - 10-Channel Direct NVENC/x264 RTMP Simulcast (`RtmpBroadcaster` with real synced AAC speech audio!)
"""
from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
import ctypes
import dataclasses
import glob
import io
import json
import logging
import os
from pathlib import Path
import shutil
import socket
import subprocess
import threading
import time
from typing import Any
import wave

# Preload CUDA 12 & cuDNN 9 shared libraries into RTLD_GLOBAL on Linux so ONNXRuntime-GPU & PyTorch share CUDA cleanly
try:
    import torch

    _torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if os.name != "nt" and os.path.isdir(_torch_lib):
        for _pat in (
            "libcudart.so*",
            "libcublas.so*",
            "libcublasLt.so*",
            "libcufft.so*",
            "libcurand.so*",
            "libcudnn*.so*",
        ):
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
from fastapi.responses import HTMLResponse, Response
import numpy as np

from autonomous_director import AutonomousDirector, UnoVoiceSynthesizer, decode_compressed_audio_to_pcm24k
from hyperreal_engine import CharacterProfile, HyperRealModelHub
from musetalk_twin_runner import BroadcastCompositor, MuseTalkHub, StudioTwinActor, get_builtin_bgm_loop_24k

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("uno-autonomous-v4")

DEFAULT_MODEL_DIR = (
    str(Path.home() / ".uno-live-local" / "models")
    if os.name == "nt"
    else "/opt/uno-live/models"
)
MODEL_ROOT = Path(os.environ.get("UNO_MODEL_DIR", DEFAULT_MODEL_DIR))
if not MODEL_ROOT.exists() and Path("/workspace/uno-live/models").exists():
    MODEL_ROOT = Path("/workspace/uno-live/models")
MODEL_ROOT.mkdir(parents=True, exist_ok=True)

WORKER_SECRET = os.environ.get("UNO_WORKER_SECRET", "").strip()
POD_TIER = os.environ.get("UNO_TIER", "autonomous").strip().lower()
IS_LOCAL_HOME_PC = os.environ.get("UNO_LOCAL_MODE", "1" if not WORKER_SECRET else "0").strip() in ("1", "true", "yes")
PRELOAD_MUSETALK = os.environ.get("UNO_PRELOAD_MUSETALK", "1").strip() not in ("0", "false", "no")

app = FastAPI(title="U-NO Autonomous AI Live Studio Engine", version="4.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def allow_private_network_cors(request: Request, call_next: Any) -> Response:
    """Enables Chrome/Edge Private Network Access so `https://live.unoaistudio.com` connects to `127.0.0.1:8765` cleanly."""
    if request.method == "OPTIONS":
        resp = Response(status_code=204)
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "*"
        resp.headers["Access-Control-Allow-Private-Network"] = "true"
        return resp
    resp = await call_next(request)
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Private-Network"] = "true"
    return resp


HUB = HyperRealModelHub(MODEL_ROOT)
MUSE_HUB = MuseTalkHub(MODEL_ROOT)
COMPOSITOR = BroadcastCompositor(MODEL_ROOT)
VOICE_SYNTH = UnoVoiceSynthesizer()
LAST_ACTIVITY_TS: float = time.time()
_FFMPEG_HAS_NVENC: bool | None = None
STAGED_TWIN_VIDEOS: OrderedDict[str, bytes] = OrderedDict()
STAGED_VIDEOS_BY_SHA: OrderedDict[str, bytes] = OrderedDict()


def _cache_staged_video(session_id: str, raw_bytes: bytes, sha_key: str = "") -> None:
    if not raw_bytes or len(raw_bytes) < 4096:
        return
    if session_id:
        STAGED_TWIN_VIDEOS[session_id] = raw_bytes
        STAGED_TWIN_VIDEOS.move_to_end(session_id)
        while len(STAGED_TWIN_VIDEOS) > 6:
            STAGED_TWIN_VIDEOS.popitem(last=False)
    if sha_key:
        STAGED_VIDEOS_BY_SHA[sha_key] = raw_bytes
        STAGED_VIDEOS_BY_SHA.move_to_end(sha_key)
        while len(STAGED_VIDEOS_BY_SHA) > 4:
            STAGED_VIDEOS_BY_SHA.popitem(last=False)


def check_ffmpeg_nvenc() -> bool:
    global _FFMPEG_HAS_NVENC
    if _FFMPEG_HAS_NVENC is not None:
        return _FFMPEG_HAS_NVENC
    if not shutil.which("ffmpeg"):
        _FFMPEG_HAS_NVENC = False
        return False
    has_gpu = Path("/dev/nvidia0").exists() or bool(torch is not None and torch.cuda.is_available())
    if not has_gpu:
        _FFMPEG_HAS_NVENC = False
        return False
    try:
        res = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=5)
        _FFMPEG_HAS_NVENC = "h264_nvenc" in (res.stdout or "")
    except Exception:
        _FFMPEG_HAS_NVENC = False
    return _FFMPEG_HAS_NVENC


def verify_secret(x_worker_secret: str | None) -> None:
    if WORKER_SECRET and (x_worker_secret or "").strip() != WORKER_SECRET:
        raise HTTPException(status_code=403, detail="Invalid worker secret")


def decode_data_url_bytes(data_url: str | None) -> bytes | None:
    if not data_url:
        return None
    try:
        b64_part = data_url.split(",", 1)[1] if "," in data_url else data_url
        return base64.b64decode(b64_part)
    except Exception:
        return None


def decode_data_url_bgr(data_url: str | None) -> np.ndarray | None:
    raw = decode_data_url_bytes(data_url)
    if not raw:
        return None
    try:
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def pcm24k_to_wav_bytes(pcm_i16: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm_i16.tobytes())
    return buf.getvalue()


def load_or_generate_studio_scene(scene_id: str, width: int, height: int) -> np.ndarray:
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


# ============================================================================
# 1. Cross-Platform Synced Video + Real 24kHz PCM Audio RTMP Broadcaster (1-10 Channels!)
# ============================================================================
class RtmpBroadcaster:
    """Muxes 30 FPS raw BGR video + exact 24,000 Hz PCM speech audio into 1-to-10 RTMP/RTMPS channels."""

    def __init__(self, width: int = 720, height: int = 1280, fps: int = 30) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.proc: subprocess.Popen[bytes] | None = None
        self.targets: list[str] = []
        self._audio_srv: socket.socket | None = None
        self._audio_conn: socket.socket | None = None

    def start(self, targets: list[str], width: int, height: int) -> None:
        clean_targets = [t.strip() for t in targets if t and t.strip().startswith(("rtmp://", "rtmps://"))]
        if not clean_targets:
            self.stop()
            return
        w_even = width - (width % 2)
        h_even = height - (height % 2)
        if self.proc is not None and clean_targets == self.targets and w_even == self.width and h_even == self.height:
            return

        self.stop()
        if not shutil.which("ffmpeg"):
            log.warning("ffmpeg not found on PATH — RTMP direct streaming skipped")
            return

        self.width = w_even
        self.height = h_even
        self.targets = clean_targets

        # Ephemeral localhost TCP socket carries exact 24kHz s16le PCM audio on BOTH Windows & Linux!
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        srv.settimeout(4.0)
        audio_port = srv.getsockname()[1]
        self._audio_srv = srv

        def _accept_audio() -> None:
            try:
                conn, _ = srv.accept()
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._audio_conn = conn
            except Exception:
                pass

        accept_thread = threading.Thread(target=_accept_audio, daemon=True)
        accept_thread.start()

        vcodec = (
            ["-c:v", "h264_nvenc", "-preset", "p4", "-tune", "ull", "-b:v", "4200k", "-maxrate", "4500k", "-bufsize", "8400k"]
            if check_ffmpeg_nvenc()
            else ["-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency", "-b:v", "3600k"]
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
            "-thread_queue_size",
            "512",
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
            "-thread_queue_size",
            "512",
            "-f",
            "s16le",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-i",
            f"tcp://127.0.0.1:{audio_port}",
            *vcodec,
            "-pix_fmt",
            "yuv420p",
            "-g",
            str(self.fps * 2),
            "-c:a",
            "aac",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-b:a",
            "128k",
            *out_args,
        ]
        try:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            accept_thread.join(timeout=2.5)
            log.info("Started Synced Audio+Video RTMP Broadcaster -> %d target(s)", len(clean_targets))
        except Exception as exc:
            log.error("Failed starting FFmpeg RTMP: %s", exc)
            self.stop()

    def push_av(self, frame_bgr: np.ndarray, pcm_24k_bytes: bytes) -> None:
        if self.proc is None or self.proc.stdin is None:
            return
        if self.proc.poll() is not None:
            self.stop()
            return
        try:
            if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
                frame_bgr = cv2.resize(frame_bgr, (self.width, self.height))
            self.proc.stdin.write(frame_bgr.tobytes())
            if self._audio_conn is not None:
                self._audio_conn.sendall(pcm_24k_bytes)
        except Exception:
            self.stop()

    def stop(self) -> None:
        for sock in (self._audio_conn, self._audio_srv):
            if sock is not None:
                try:
                    sock.close()
                except Exception:
                    pass
        self._audio_conn = None
        self._audio_srv = None
        if self.proc is not None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
                self.proc.terminate()
            except Exception:
                pass
            self.proc = None
        self.targets = []


# ============================================================================
# 2. Autonomous Live Studio Session Room (30 FPS Headless A/V Broadcast Loop)
# ============================================================================
@dataclasses.dataclass
class AutonomousSessionConfig:
    character_id: str = "preset_praew"
    bg_scene_id: str = "beauty_counter"
    aspect_ratio: str = "9:16"  # "9:16" (720x1280) | "16:9" (1280x720)
    beauty_level: int = 68
    persona_mode: str = "seller"
    host_name: str = "น้องแพรว"
    channel_topic: str = "เซรั่มไฮยาโกลว์ ผิวอิ่มฟูฉ่ำน้ำ โปรส่งฟรีเฉพาะไลฟ์นี้"
    voice_id: str = "seller_sweet_plead"
    language: str = "th"
    tiktok_handle: str = ""
    pip_layout: str = "hidden"
    safe_speech_enabled: bool = True
    anti_ban_enabled: bool = True
    show_live_clock: bool = True
    musetalk_bbox_shift: int = 7
    musetalk_feather: int = 8
    musetalk_color_match: int = 75
    room_acoustic_preset: str = "natural_bedroom"
    room_acoustic_mix: int = 55
    bgm_track_id: str = "none"
    bgm_volume: int = 28
    bgm_duck_level: int = 24
    uno_api_key: str = ""
    gemini_api_key: str = ""
    prefer_uno_cloud_clone: bool = True
    rtmp_targets: list[str] = dataclasses.field(default_factory=list)
    rtmp_active: bool = False


class AutonomousLiveRoom:
    """Self-driving 30 FPS AI Live Studio Room — zero webcam required!"""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.config = AutonomousSessionConfig()
        self.custom_profile: CharacterProfile | None = None
        self.custom_char_rev: int = 0
        self.custom_twin_video_bytes: bytes | None = None
        self.custom_twin_rev: int = 0
        self.force_replace_video_bg: bool = False
        self.custom_bg_bgr: np.ndarray | None = None
        self.cached_bg: tuple[str, int, int, np.ndarray] | None = None
        self.rvm_rec = [np.zeros((1, 1, 1, 1), dtype=np.float16) for _ in range(4)]

        self.actor = StudioTwinActor(HUB, MUSE_HUB, COMPOSITOR)
        self.director = AutonomousDirector(
            actor=self.actor,
            voice_synth=VOICE_SYNTH,
            on_telemetry=self.broadcast_json_event,
        )
        self.rtmp = RtmpBroadcaster()
        self.ws_controllers: set[WebSocket] = set()
        self.ws_viewers: set[WebSocket] = set()
        self._broadcast_task: asyncio.Task[Any] | None = None
        self._running: bool = False
        self._enroll_lock = threading.Lock()

        # Seed default showcase product so first-click live demo immediately displays a crisp TV-Shopping card!
        self.actor.sync_products(
            [
                {
                    "id": "prod_1",
                    "slotNum": 1,
                    "name": "เซรั่มไฮยาโกลว์ Hya Glow",
                    "normalPrice": "590",
                    "salePrice": "299",
                    "promoBadge": "ซื้อ 1 แถม 1 · ส่งฟรี",
                    "sellingPoints": [
                        "เติมความชุ่มชื้นให้ผิวดูอิ่มฟูฉ่ำน้ำ",
                        "เนื้อบางเบาซึมไว ไม่เหนียวเหนอะหนะ",
                        "อ่อนโยนเหมาะกับทุกสภาพผิว",
                    ],
                }
            ],
            720,
            1280,
        )

    def canvas_size(self) -> tuple[int, int]:
        if self.config.aspect_ratio == "16:9":
            return (1280, 720)
        return (720, 1280)

    def get_character_profile(self) -> CharacterProfile:
        if self.config.character_id.startswith("cust_") and self.custom_profile is not None:
            return self.custom_profile
        if self.config.character_id in HUB.presets:
            return HUB.presets[self.config.character_id]
        if self.custom_profile is not None:
            return self.custom_profile
        if HUB.presets:
            return next(iter(HUB.presets.values()))
        # Synthetic studio fallback portrait if presets dir empty
        blank = np.full((720, 720, 3), (45, 38, 52), dtype=np.uint8)
        return CharacterProfile(char_id="fallback", portrait_bgr=blank)

    def get_studio_bg(self, width: int, height: int) -> np.ndarray | None:
        scene_id = self.config.bg_scene_id
        # Always preserve native room/desk/products in user-uploaded custom videos unless background cutout is explicitly forced!
        if scene_id in ("original_bg", "real_shop_lock"):
            return None
        if self.custom_twin_video_bytes is not None and not self.force_replace_video_bg:
            return None
        if scene_id.startswith("cust_") and self.custom_bg_bgr is not None:
            return HyperRealModelHub._resize_cover(self.custom_bg_bgr, width, height)
        if self.cached_bg and self.cached_bg[:3] == (scene_id, width, height):
            return self.cached_bg[3]
        rendered = load_or_generate_studio_scene(scene_id, width, height)
        self.cached_bg = (scene_id, width, height, rendered)
        return rendered

    def apply_fast_studio_relight(self, bgr: np.ndarray, subtle: bool = True) -> np.ndarray:
        beauty = self.config.beauty_level
        if beauty > 20 and not subtle:
            h, w = bgr.shape[:2]
            small = cv2.resize(bgr, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
            sigma = int(10 + beauty * 0.22)
            smooth = cv2.resize(cv2.bilateralFilter(small, d=5, sigmaColor=sigma, sigmaSpace=sigma), (w, h))
            mix = min(0.30, beauty / 250.0)
            bgr = cv2.addWeighted(smooth, mix, bgr, 1.0 - mix, 0.0)
        scene = self.config.bg_scene_id
        if scene == "beauty_counter":
            bgr = np.clip(bgr.astype(np.float32) * np.array([1.01, 1.01, 1.04], dtype=np.float32), 0, 255).astype(np.uint8)
        return bgr

    def ensure_twin_enrolled_sync(self) -> None:
        with self._enroll_lock:
            w, h = self.canvas_size()
            prof = self.get_character_profile()
            bg = self.get_studio_bg(w, h)
            bg_sig = f"{self.config.bg_scene_id}:{id(self.custom_bg_bgr) if self.custom_bg_bgr is not None else 0}"
            self.actor.musetalk_bbox_shift = self.config.musetalk_bbox_shift
            self.actor.musetalk_feather = self.config.musetalk_feather
            self.actor.musetalk_color_match = self.config.musetalk_color_match
            mt_tune_sig = f"s{self.config.musetalk_bbox_shift}_f{self.config.musetalk_feather}"
            sig = f"{prof.char_id}:c{self.custom_char_rev}:v{self.custom_twin_rev}:{bg_sig}:{w}x{h}:mt{int(MUSE_HUB.ready)}:{mt_tune_sig}"
            self.actor.enroll_from_character_or_video(
                sig=sig,
                char_prof=prof,
                out_w=w,
                out_h=h,
                twin_video_bytes=self.custom_twin_video_bytes,
                studio_bg_bgr=bg,
                relight_fn=self.apply_fast_studio_relight,
            )

    async def update_config(self, payload: dict[str, Any]) -> None:
        if payload.get("clearTwinVideo"):
            self.custom_twin_video_bytes = None
            self.force_replace_video_bg = False
            STAGED_TWIN_VIDEOS.pop(self.session_id, None)

        if "characterId" in payload and payload["characterId"]:
            new_cid = str(payload["characterId"])
            if new_cid != self.config.character_id:
                self.config.character_id = new_cid
        if "bgSceneId" in payload and payload["bgSceneId"]:
            self.config.bg_scene_id = str(payload["bgSceneId"])
            self.cached_bg = None
        if "aspectRatio" in payload and payload["aspectRatio"] in ("9:16", "16:9"):
            self.config.aspect_ratio = str(payload["aspectRatio"])
        if "beautyLevel" in payload and payload["beautyLevel"] is not None:
            self.config.beauty_level = int(np.clip(int(payload["beautyLevel"]), 0, 100))

        char_img = decode_data_url_bgr(payload.get("characterDataUrl"))
        if char_img is not None:
            self.custom_profile = HUB.build_character_profile(self.config.character_id, char_img)
            self.custom_char_rev += 1

        if "forceReplaceVideoBg" in payload:
            self.force_replace_video_bg = bool(payload["forceReplaceVideoBg"])

        twin_vid = decode_data_url_bytes(payload.get("twinVideoDataUrl"))
        if not twin_vid and not payload.get("clearTwinVideo"):
            sha_hint = str(payload.get("twinVideoSha") or "").strip()
            sid_hint = str(payload.get("sessionId") or self.session_id or "").strip()
            if sha_hint and sha_hint in STAGED_VIDEOS_BY_SHA:
                twin_vid = STAGED_VIDEOS_BY_SHA[sha_hint]
            elif sid_hint and sid_hint in STAGED_TWIN_VIDEOS:
                twin_vid = STAGED_TWIN_VIDEOS[sid_hint]
        if twin_vid and len(twin_vid) > 8_000:
            if self.custom_twin_video_bytes is None or len(self.custom_twin_video_bytes) != len(twin_vid) or self.custom_twin_video_bytes[:256] != twin_vid[:256]:
                self.custom_twin_video_bytes = twin_vid
                self.custom_twin_rev += 1
            if "forceReplaceVideoBg" not in payload:
                self.force_replace_video_bg = False
            if not payload.get("bgSceneId") or not self.force_replace_video_bg:
                self.config.bg_scene_id = "original_bg"

        bg_img = decode_data_url_bgr(payload.get("bgSceneDataUrl"))
        if bg_img is not None:
            self.custom_bg_bgr = bg_img
            self.cached_bg = None

        w, h = self.canvas_size()
        if isinstance(payload.get("products"), list):
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self.actor.sync_products, payload["products"], w, h)
        if "activeProductId" in payload and payload["activeProductId"] is not None:
            pid = str(payload["activeProductId"])
            if pid in self.actor.products or pid == "":
                self.actor.active_product_id = pid
        if "pipLayout" in payload and payload["pipLayout"]:
            self.config.pip_layout = str(payload["pipLayout"])
            self.actor.pip_layout = self.config.pip_layout
        if "antiBanEnabled" in payload and payload["antiBanEnabled"] is not None:
            self.config.anti_ban_enabled = bool(payload["antiBanEnabled"])
            self.actor.anti_ban_enabled = self.config.anti_ban_enabled
        if "showLiveClock" in payload and payload["showLiveClock"] is not None:
            self.config.show_live_clock = bool(payload["showLiveClock"])
            self.actor.show_live_clock = self.config.show_live_clock
        if "musetalkBboxShift" in payload and payload["musetalkBboxShift"] is not None:
            new_shift = int(np.clip(int(payload["musetalkBboxShift"]), -6, 18))
            if new_shift != self.config.musetalk_bbox_shift:
                self.config.musetalk_bbox_shift = new_shift
                self.actor.musetalk_bbox_shift = new_shift
                self.actor.clear_speech_queue()
        if "musetalkFeather" in payload and payload["musetalkFeather"] is not None:
            self.config.musetalk_feather = int(np.clip(int(payload["musetalkFeather"]), 3, 15))
            self.actor.musetalk_feather = self.config.musetalk_feather
        if "musetalkColorMatch" in payload and payload["musetalkColorMatch"] is not None:
            self.config.musetalk_color_match = int(np.clip(int(payload["musetalkColorMatch"]), 0, 100))
            self.actor.musetalk_color_match = self.config.musetalk_color_match

        # Director & Voice updates
        if "personaMode" in payload and payload["personaMode"]:
            self.config.persona_mode = str(payload["personaMode"])
            self.director.persona_mode = self.config.persona_mode
        if "hostName" in payload and payload["hostName"]:
            self.config.host_name = str(payload["hostName"])[:32]
            self.director.host_name = self.config.host_name
            self.actor.channel_badge_text = self.config.host_name
        if "channelTopic" in payload and payload["channelTopic"] is not None:
            self.config.channel_topic = str(payload["channelTopic"])[:300]
            self.director.channel_topic = self.config.channel_topic
        new_vid = str(payload.get("voiceId") or payload.get("rvcVoiceId") or "").strip()
        if new_vid:
            voice_changed = new_vid != self.config.voice_id
            self.config.voice_id = new_vid
            self.director.voice_id = new_vid
            if voice_changed:
                self.director.voice_epoch += 1
                self.actor.clear_speech_queue()
        if "language" in payload and payload["language"]:
            self.config.language = str(payload["language"])[:8]
            self.director.language = self.config.language
        if "safeSpeechEnabled" in payload and payload["safeSpeechEnabled"] is not None:
            self.config.safe_speech_enabled = bool(payload["safeSpeechEnabled"])
            self.director.safe_speech_enabled = self.config.safe_speech_enabled
        if "unoApiKey" in payload and isinstance(payload["unoApiKey"], str) and payload["unoApiKey"].strip():
            self.config.uno_api_key = payload["unoApiKey"].strip()
            self.director.uno_api_key = self.config.uno_api_key
        if "geminiApiKey" in payload and isinstance(payload["geminiApiKey"], str) and payload["geminiApiKey"].strip():
            self.config.gemini_api_key = payload["geminiApiKey"].strip()
            self.director.gemini_api_key = self.config.gemini_api_key
        if "roomAcousticPreset" in payload and payload["roomAcousticPreset"]:
            new_ac = str(payload["roomAcousticPreset"]).strip().lower()
            if new_ac != self.config.room_acoustic_preset:
                self.config.room_acoustic_preset = new_ac
                self.director.room_acoustic_preset = new_ac
        if "roomAcousticMix" in payload and payload["roomAcousticMix"] is not None:
            new_mix = int(np.clip(int(payload["roomAcousticMix"]), 0, 100))
            self.config.room_acoustic_mix = new_mix
            self.director.room_acoustic_mix = new_mix

        # DJ Auto-Ducking Background Music updates (built-in or uploaded MP3/WAV/M4A)
        custom_bgm_pcm: np.ndarray | None = None
        bgm_bytes = decode_data_url_bytes(payload.get("bgmAudioDataUrl"))
        if bgm_bytes and len(bgm_bytes) > 1024:
            loop_b = asyncio.get_running_loop()
            custom_bgm_pcm = await loop_b.run_in_executor(None, decode_compressed_audio_to_pcm24k, bgm_bytes)
        new_bgm_tid: str | None = None
        if "bgmTrackId" in payload and payload["bgmTrackId"] is not None:
            new_bgm_tid = str(payload["bgmTrackId"]).strip().lower() or "none"
            self.config.bgm_track_id = new_bgm_tid
        elif custom_bgm_pcm is not None and custom_bgm_pcm.size >= 2400:
            new_bgm_tid = "custom"
            self.config.bgm_track_id = "custom"
        new_bgm_vol: int | None = None
        if "bgmVolume" in payload and payload["bgmVolume"] is not None:
            new_bgm_vol = int(np.clip(int(payload["bgmVolume"]), 0, 100))
            self.config.bgm_volume = new_bgm_vol
        new_bgm_duck: int | None = None
        if "bgmDuckLevel" in payload and payload["bgmDuckLevel"] is not None:
            new_bgm_duck = int(np.clip(int(payload["bgmDuckLevel"]), 5, 100))
            self.config.bgm_duck_level = new_bgm_duck
        if new_bgm_tid is not None or custom_bgm_pcm is not None or new_bgm_vol is not None or new_bgm_duck is not None:
            self.actor.configure_bgm(
                track_id=new_bgm_tid,
                custom_pcm_24k=custom_bgm_pcm,
                volume_pct=new_bgm_vol,
                duck_pct=new_bgm_duck,
            )
        if "preferUnoCloudClone" in payload and payload["preferUnoCloudClone"] is not None:
            self.config.prefer_uno_cloud_clone = bool(payload["preferUnoCloudClone"])
            self.director.prefer_uno_cloud_clone = self.config.prefer_uno_cloud_clone
        if "autoPitchEnabled" in payload and payload["autoPitchEnabled"] is not None:
            self.director.enabled = bool(payload["autoPitchEnabled"])

        if "tiktokHandle" in payload and payload["tiktokHandle"] is not None:
            self.config.tiktok_handle = str(payload["tiktokHandle"]).strip()
            await self.director.radar.configure_tiktok_handle(self.config.tiktok_handle)

        if "rtmpTargets" in payload and isinstance(payload["rtmpTargets"], list):
            self.config.rtmp_targets = [str(x) for x in payload["rtmpTargets"][:10]]
        if "rtmpActive" in payload:
            self.config.rtmp_active = bool(payload["rtmpActive"])
            if not self.config.rtmp_active:
                self.rtmp.stop()

        self.director.notify_config_ready()
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self.ensure_twin_enrolled_sync)

    async def broadcast_json_event(self, event_obj: dict[str, Any]) -> None:
        txt = json.dumps(event_obj, ensure_ascii=False)
        for sock_set in (self.ws_controllers, self.ws_viewers):
            stale: list[WebSocket] = []
            for s in list(sock_set):
                try:
                    await s.send_text(txt)
                except Exception:
                    stale.append(s)
            for s in stale:
                sock_set.discard(s)

    async def _send_binary_all(self, packet: bytes) -> None:
        for sock_set in (self.ws_controllers, self.ws_viewers):
            stale: list[WebSocket] = []
            for s in list(sock_set):
                try:
                    await s.send_bytes(packet)
                except Exception:
                    stale.append(s)
            for s in stale:
                sock_set.discard(s)

    def start_autonomous_broadcast(self) -> None:
        if self._running:
            return
        self._running = True
        self.director.start()
        self._broadcast_task = asyncio.create_task(self._broadcast_loop())

    async def _broadcast_loop(self) -> None:
        global LAST_ACTIVITY_TS
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self.ensure_twin_enrolled_sync)

        fps = 30
        frame_interval = 1.0 / float(fps)
        next_t = time.perf_counter()
        audio_ws_buf = bytearray()
        audio_ws_frames = 0

        while self._running:
            try:
                # Auto-stop room if all controllers/viewers disconnected and RTMP is off
                if not self.ws_controllers and not self.ws_viewers and not self.config.rtmp_active:
                    await asyncio.sleep(0.25)
                    next_t = time.perf_counter()
                    continue

                LAST_ACTIVITY_TS = time.time()
                t0 = time.perf_counter()
                w, h = self.canvas_size()
                bg = self.get_studio_bg(w, h)

                def _step_sync() -> tuple[bytes, bytes, dict[str, Any] | None]:
                    frame_bgr, pcm_b, next_rec, ev = self.actor.step_broadcast_tick(
                        studio_bg_bgr=bg,
                        rvm_rec=self.rvm_rec,
                        relight_fn=self.apply_fast_studio_relight,
                    )
                    self.rvm_rec = next_rec
                    if self.config.rtmp_active and self.config.rtmp_targets:
                        self.rtmp.start(self.config.rtmp_targets, w, h)
                        self.rtmp.push_av(frame_bgr, pcm_b)
                    ok, enc = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    jpg_b = enc.tobytes() if ok else b""
                    return jpg_b, pcm_b, ev

                jpg_bytes, pcm_bytes, ev = await loop.run_in_executor(None, _step_sync)
                HUB.ort_diag["last_gpu_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

                if ev is not None:
                    await self.broadcast_json_event(ev)

                # Batch 3 frames (100ms = 4,800 bytes of 24kHz PCM) per WebSocket audio packet for ultra-smooth WebAudio playback!
                audio_ws_buf.extend(pcm_bytes)
                audio_ws_frames += 1
                if audio_ws_frames >= 3:
                    # Only transmit over WS if non-silent so idle breathing uses 0 audio bandwidth!
                    arr_chk = np.frombuffer(audio_ws_buf, dtype=np.int16)
                    if int(np.max(np.abs(arr_chk))) > 8:
                        await self._send_binary_all(b"\x02" + bytes(audio_ws_buf))
                    audio_ws_buf.clear()
                    audio_ws_frames = 0

                if jpg_bytes:
                    await self._send_binary_all(b"\x01" + jpg_bytes)

                next_t += frame_interval
                sleep_s = next_t - time.perf_counter()
                if sleep_s > 0.002:
                    await asyncio.sleep(sleep_s)
                else:
                    if sleep_s < -0.25:
                        next_t = time.perf_counter()
                    await asyncio.sleep(0.001)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                log.warning("Broadcast loop warning (%s): %s", self.session_id, exc)
                await asyncio.sleep(0.1)

    async def close(self) -> None:
        self._running = False
        await self.director.stop()
        if self._broadcast_task is not None:
            self._broadcast_task.cancel()
            try:
                await self._broadcast_task
            except (asyncio.CancelledError, Exception):
                pass
            self._broadcast_task = None
        self.rtmp.stop()


ROOMS: dict[str, AutonomousLiveRoom] = {}

ALL_OFFICIAL_PRESETS = (
    "preset_praew",
    "preset_nana",
    "preset_mintra",
    "preset_kin",
    "preset_airin_lp",
    "preset_luna_vtuber",
    "preset_chompoo",
    "preset_rome",
    "preset_baitoey",
    "preset_polar_mascot",
)


def _download_url_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1024:
        return
    try:
        import urllib.request

        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (UNO-Live-Studio/4.0)"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = resp.read()
        if len(data) > 1024:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
    except Exception as exc:
        log.warning("Optional asset sync skipped for %s: %s", dest.name, exc)


def _sync_missing_presets_and_scenes() -> None:
    origin = os.environ.get("UNO_LIVE_ORIGIN", "https://live.unoaistudio.com").rstrip("/")
    p_dir = MODEL_ROOT / "presets"
    s_dir = MODEL_ROOT / "scenes"
    p_dir.mkdir(parents=True, exist_ok=True)
    s_dir.mkdir(parents=True, exist_ok=True)
    for pid in ALL_OFFICIAL_PRESETS:
        _download_url_file(f"{origin}/presets/{pid}.jpg", p_dir / f"{pid}.jpg")
    for sid in ("modern_shelf", "beauty_counter", "luxury_penthouse", "fashion_boutique", "tech_neon"):
        _download_url_file(f"{origin}/scenes/{sid}.jpg", s_dir / f"{sid}.jpg")


def _startup_init_all() -> None:
    _sync_missing_presets_and_scenes()
    # Ensure base ONNX models exist on local Home PC too!
    dl_script = Path(__file__).parent / "download_models.py"
    if dl_script.exists() and not (MODEL_ROOT / "scrfd_2.5g.onnx").exists():
        try:
            subprocess.run([os.sys.executable, str(dl_script), str(MODEL_ROOT)], check=False)
        except Exception as exc:
            log.warning("Auto ONNX download warning: %s", exc)
    HUB.initialize()
    if PRELOAD_MUSETALK:
        MUSE_HUB.initialize(allow_download=True)


@app.on_event("startup")
async def on_startup() -> None:
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, _startup_init_all)


# ============================================================================
# 3. Health, U-NO Voice Library, Live Chat Radar, Whisper & Clean Window Endpoints
# ============================================================================
@app.get("/health")
async def health_check(x_worker_secret: str | None = Header(default=None)) -> dict[str, Any]:
    verify_secret(x_worker_secret)
    gpu_name = "CPU / Intel Graphics (Zero-Cost Home Mode)"
    vram_gb = 0.0
    has_cuda = bool(torch is not None and torch.cuda.is_available())
    if has_cuda:
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)

    # Ready as soon as HUB is ready AND (MuseTalk FP16 is ready on CUDA OR CPU fallback is active on non-CUDA PC)
    engine_ready = HUB.ready and (MUSE_HUB.ready or not has_cuda or not PRELOAD_MUSETALK)
    return {
        "ok": engine_ready,
        "engine": "uno-autonomous-twin-v6.3",
        "pro_version": "uno-musetalk-th-ultra-hd-v6.3",
        "pro_features": [
            "thai_acoustic_lip_gate",
            "gpen512_gan_teeth_lip_restorer",
            "full_sdvae_fp16_sdpa",
            "tight_bisenet_anatomical_paste_back",
            "full_face_prosody_coupling",
            "prebaked_vram_latent_cache",
            "sub_05s_cloned_clause_stream",
            "multi_room_8x_gpu_sharing",
        ],
        "gpen_512_loaded": MUSE_HUB.gpen_512_ready,
        "gpen_512_last_ms": MUSE_HUB.last_gpen_ms,
        "tier": POD_TIER,
        "local_mode": IS_LOCAL_HOME_PC,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "active_sessions": len(ROOMS),
        "max_shared_rooms": 8,
        "shared_loops_cached": len(MUSE_HUB.shared_loop_cache),
        "idle_seconds": round(max(0.0, time.time() - LAST_ACTIVITY_TS), 1),
        "musetalk_loaded": MUSE_HUB.ready,
        "musetalk_accel": MUSE_HUB.accel_backend,
        "musetalk_batch_ms": MUSE_HUB.last_batch_ms,
        "musetalk_batch_fps": MUSE_HUB.last_batch_fps,
        "musetalk_note": MUSE_HUB.error,
        "rvm_loaded": HUB.rvm_sess is not None,
        "ort_diag": HUB.ort_diag,
        "presets_cached": list(HUB.presets.keys()),
    }


@app.get("/voices")
async def list_uno_voices(
    uno_api_key: str = "",
    x_worker_secret: str | None = Header(default=None),
) -> dict[str, Any]:
    verify_secret(x_worker_secret)
    loop = asyncio.get_running_loop()
    voices = await loop.run_in_executor(None, VOICE_SYNTH.fetch_uno_account_voices, uno_api_key)
    priv_count = sum(1 for v in voices if v.get("group") == "uno_private")
    return {"ok": True, "privateCount": priv_count, "totalCount": len(voices), "voices": voices}


@app.post("/voices/preview")
async def preview_uno_voice(
    request: Request,
    x_worker_secret: str | None = Header(default=None),
) -> dict[str, Any]:
    verify_secret(x_worker_secret)
    body = await request.json()
    voice_id = str(body.get("voiceId") or "uno_live_praew_sweet")
    language = str(body.get("language") or "th")
    uno_api_key = str(body.get("unoApiKey") or "")
    gemini_api_key = str(body.get("geminiApiKey") or "")
    room_preset = str(body.get("roomAcousticPreset") or "natural_bedroom")
    room_mix = int(body.get("roomAcousticMix") if body.get("roomAcousticMix") is not None else 55)
    text = str(
        body.get("text")
        or "สวัสดีครับทุกคน วันนี้มาเจอกันสดๆ ทดสอบเสียงพากย์ต้นฉบับจากคลัง U-NO ชัดแจ๋วเลยครับ"
    )[:200]
    pcm = await VOICE_SYNTH.synthesize_pcm24k(
        text=text,
        voice_id=voice_id,
        language=language,
        uno_api_key=uno_api_key,
        gemini_api_key=gemini_api_key,
        prefer_uno_cloud_clone=bool(body.get("preferUnoCloudClone", True)),
        room_acoustic_preset=room_preset,
        room_acoustic_mix=room_mix,
    )
    wav_bytes = pcm24k_to_wav_bytes(pcm)
    return {
        "ok": True,
        "voiceId": voice_id,
        "voiceEngineUsed": VOICE_SYNTH.last_engine_used,
        "voiceError": VOICE_SYNTH.last_error,
        "durationSec": round(len(pcm) / 24000.0, 2),
        "audioDataUrl": "data:audio/wav;base64," + base64.b64encode(wav_bytes).decode("ascii"),
    }


def get_or_create_room(session_id: str) -> AutonomousLiveRoom:
    room = ROOMS.get(session_id)
    if room is None:
        room = AutonomousLiveRoom(session_id)
        ROOMS[session_id] = room
    return room


@app.post("/session/{session_id}/twin_video_binary")
async def upload_twin_video_binary(
    session_id: str,
    request: Request,
    x_worker_secret: str | None = Header(default=None),
) -> dict[str, Any]:
    """
    Zero-Base64 Direct Binary Video Upload Endpoint (supports 8–60s / up to 85 MB HD .MP4/.MOV/.WebM clips)
    with SHA fingerprint deduplication so warm GPU pods reuse already-uploaded clips in 0ms!
    """
    global LAST_ACTIVITY_TS
    verify_secret(x_worker_secret)
    LAST_ACTIVITY_TS = time.time()
    sha_key = (request.headers.get("x-video-sha") or "").strip()[:80]
    check_only = (request.headers.get("x-check-only") or "").strip() == "1"

    if check_only:
        if sha_key and sha_key in STAGED_VIDEOS_BY_SHA:
            cached = STAGED_VIDEOS_BY_SHA[sha_key]
            _cache_staged_video(session_id, cached, sha_key)
            if session_id in ROOMS:
                r_ex = ROOMS[session_id]
                r_ex.custom_twin_video_bytes = cached
                r_ex.custom_twin_rev += 1
            return {"ok": True, "cached": True, "bytes": len(cached)}
        return {"ok": True, "cached": False, "bytes": 0}

    raw_bytes = await request.body()
    if not raw_bytes or len(raw_bytes) < 8_000:
        raise HTTPException(status_code=400, detail="Video payload empty or too small")
    _cache_staged_video(session_id, raw_bytes, sha_key)
    if session_id in ROOMS:
        r_ex = ROOMS[session_id]
        r_ex.custom_twin_video_bytes = raw_bytes
        r_ex.custom_twin_rev += 1
    return {"ok": True, "cached": False, "bytes": len(raw_bytes), "sha": sha_key}


@app.post("/session/{session_id}/config")
async def hot_update_session_config(
    session_id: str,
    request: Request,
    x_worker_secret: str | None = Header(default=None),
) -> dict[str, Any]:
    """Supports BOTH pre-staging heavy media (>1MB video uploads) before WS open AND live hot-updates!"""
    global LAST_ACTIVITY_TS
    verify_secret(x_worker_secret)
    LAST_ACTIVITY_TS = time.time()
    room = get_or_create_room(session_id)
    body = await request.json()
    await room.update_config(body)
    return {
        "ok": True,
        "engine": "autonomous_twin",
        "musetalk": MUSE_HUB.ready,
        "has_custom_video": room.custom_twin_video_bytes is not None,
        "rtmp_active": room.config.rtmp_active,
        "radar_status": room.director.radar.radar_status,
    }


@app.post("/session/{session_id}/chat")
async def inject_live_viewer_chat(
    session_id: str,
    request: Request,
    x_worker_secret: str | None = Header(default=None),
) -> dict[str, Any]:
    """Pushes a viewer comment into the Priority Buyer-Intent Queue & triggers 0.15s Nod Reflex immediately!"""
    verify_secret(x_worker_secret)
    room = ROOMS.get(session_id)
    if not room:
        raise HTTPException(status_code=404, detail="Session not active")
    body = await request.json()
    user = str(body.get("user") or "ลูกค้าหน้าไลฟ์")
    text = str(body.get("text") or "")
    item = room.director.radar.push_comment(user=user, text=text, source=str(body.get("source") or "live_chat"))
    if item is not None:
        await room.broadcast_json_event(
            {
                "type": "chat_received",
                "id": item.id,
                "priority": item.priority,
                "user": item.user,
                "text": item.text,
            }
        )
    return {"ok": item is not None, "radar_status": room.director.radar.radar_status}


@app.post("/session/{session_id}/whisper")
async def inject_director_whisper(
    session_id: str,
    request: Request,
    x_worker_secret: str | None = Header(default=None),
) -> dict[str, Any]:
    """Director Whisper: merchant sends an urgent live command/announcement to the AI Host mid-stream!"""
    verify_secret(x_worker_secret)
    room = ROOMS.get(session_id)
    if not room:
        raise HTTPException(status_code=404, detail="Session not active")
    body = await request.json()
    text = str(body.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Whisper text required")
    if body.get("interruptNow"):
        room.actor.clear_speech_queue()
    item = room.director.radar.push_comment(user="หลังบ้าน", text=text, source="whisper", force_priority=0)
    return {"ok": item is not None}


@app.post("/session/cleanup")
async def cleanup_all_sessions(
    request: Request,
    x_worker_secret: str | None = Header(default=None),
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


@app.post("/preview/render_mp4")
async def render_prelive_preview_mp4(
    request: Request,
    x_worker_secret: str | None = Header(default=None),
) -> dict[str, Any]:
    """
    Renders a real 30 FPS H.264 + AAC MP4 test video on Cloud GPU (MuseTalk 1.5 FP16 + U-NO Voice + PiP Card)
    so merchants can watch & hear the exact live output BEFORE going on air!
    """
    import tempfile

    global LAST_ACTIVITY_TS
    verify_secret(x_worker_secret)
    LAST_ACTIVITY_TS = time.time()
    body = await request.json()
    preview_sid = f"preview_{int(time.time() * 1000) % 10_000_000}"
    room = AutonomousLiveRoom(preview_sid)

    raw_vid_path = ""
    wav_path = ""
    out_mp4_path = ""
    try:
        room.director.enabled = False
        await room.update_config(body)

        custom_text = str(body.get("previewText") or "").strip()[:260]
        prod_id = room.actor.active_product_id
        if custom_text:
            test_text = custom_text
        else:
            # Start at pitch cycle 2 so default preview speaks the merchant's actual Product #1 name & promo!
            room.director._pitch_cycle_idx = 2
            test_text, auto_pid = room.director.craft_next_autopitch()
            if auto_pid:
                prod_id = auto_pid

        speak_info = await room.director.speak_now(
            test_text,
            product_id=prod_id,
            chat_banner=None,
            priority_front=True,
            prefer_cloud=True,
        )

        # Determine exact frame count from the enqueued speech segment
        # When DJ BGM is active, include 18 intro frames (0.6s full music) + speech (auto-ducked) + 27 outro frames (0.9s DJ swell up)!
        seg_frames = 180
        with room.actor._lock:
            if room.actor._speech_queue:
                seg_frames = room.actor._speech_queue[0].total_frames()
            elif room.actor._current_seg is not None:
                seg_frames = room.actor._current_seg.total_frames()
        has_bgm = room.actor.has_active_bgm()
        intro_ticks = 18 if has_bgm else 0
        outro_ticks = 27 if has_bgm else 10
        if intro_ticks > 0:
            room.actor.set_intro_idle_ticks(intro_ticks)
        total_ticks = max(75, min(510, intro_ticks + seg_frames + outro_ticks))

        w, h = room.canvas_size()
        w_even = w - (w % 2)
        h_even = h - (h % 2)
        bg = room.get_studio_bg(w, h)

        def _render_mp4_sync() -> bytes:
            nonlocal raw_vid_path, wav_path, out_mp4_path
            with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as fv:
                raw_vid_path = fv.name
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fa:
                wav_path = fa.name
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as fm:
                out_mp4_path = fm.name

            pcm_chunks: list[bytes] = []
            with open(raw_vid_path, "wb") as fv_out:
                for _ in range(total_ticks):
                    frm, pcm_b, room.rvm_rec, _ = room.actor.step_broadcast_tick(
                        studio_bg_bgr=bg,
                        rvm_rec=room.rvm_rec,
                        relight_fn=room.apply_fast_studio_relight,
                    )
                    if frm.shape[1] != w_even or frm.shape[0] != h_even:
                        frm = cv2.resize(frm, (w_even, h_even))
                    fv_out.write(frm.tobytes())
                    pcm_chunks.append(pcm_b)

            with wave.open(wav_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(24000)
                wf.writeframes(b"".join(pcm_chunks))

            vcodec = (
                ["-c:v", "h264_nvenc", "-preset", "p4", "-b:v", "4200k"]
                if check_ffmpeg_nvenc()
                else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]
            )
            cmd = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{w_even}x{h_even}",
                "-r",
                "30",
                "-i",
                raw_vid_path,
                "-i",
                wav_path,
                *vcodec,
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-b:a",
                "128k",
                "-shortest",
                "-movflags",
                "+faststart",
                out_mp4_path,
            ]
            proc = subprocess.run(cmd, capture_output=True, timeout=45)
            if proc.returncode != 0 and "-c:v" in vcodec and "h264_nvenc" in vcodec:
                # Fallback to libx264 if NVENC session limit reached
                cmd_sw = [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w_even}x{h_even}", "-r", "30", "-i", raw_vid_path,
                    "-i", wav_path,
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k", "-shortest", "-movflags", "+faststart",
                    out_mp4_path,
                ]
                proc = subprocess.run(cmd_sw, capture_output=True, timeout=45)
            if proc.returncode != 0 or not os.path.exists(out_mp4_path):
                err_txt = (proc.stderr or b"").decode("utf-8", errors="replace")[:300]
                raise RuntimeError(f"FFmpeg preview mux failed: {err_txt}")
            return Path(out_mp4_path).read_bytes()

        loop = asyncio.get_running_loop()
        mp4_bytes = await loop.run_in_executor(None, _render_mp4_sync)
        gpu_name = (
            torch.cuda.get_device_name(0)
            if (torch is not None and torch.cuda.is_available())
            else "Cloud GPU"
        )
        return {
            "ok": True,
            "videoDataUrl": "data:video/mp4;base64," + base64.b64encode(mp4_bytes).decode("ascii"),
            "spokenText": speak_info.get("text") or test_text,
            "durationSec": round(total_ticks / 30.0, 2),
            "framesRendered": total_ticks,
            "musetalkLoaded": MUSE_HUB.ready,
            "gpuName": gpu_name,
            "voiceEngineUsed": speak_info.get("voiceEngineUsed") or VOICE_SYNTH.last_engine_used,
            "roomAcousticPreset": room.config.room_acoustic_preset,
            "roomAcousticMix": room.config.room_acoustic_mix,
            "bgmTrackId": room.config.bgm_track_id,
            "bgmActive": has_bgm,
            "hasCustomVideo": room.custom_twin_video_bytes is not None,
            "enrolledLoopFrames": (room.actor.loops.get("talk").length() if room.actor.loops.get("talk") else 0),
            "enrolledLoopSec": round((room.actor.loops.get("talk").length() / 30.0), 2) if room.actor.loops.get("talk") else 0.0,
            "musetalkTuning": {
                "bboxShift": room.config.musetalk_bbox_shift,
                "feather": room.config.musetalk_feather,
                "colorMatch": room.config.musetalk_color_match,
            },
        }
    finally:
        await room.close()
        for fp in (raw_vid_path, wav_path, out_mp4_path):
            if fp:
                try:
                    os.remove(fp)
                except Exception:
                    pass


@app.post("/debug/render_autonomous_qa")
async def debug_render_autonomous_qa(
    request: Request,
    x_worker_secret: str | None = Header(default=None),
) -> dict[str, Any]:
    """End-to-end QA benchmark for all 5 Pillars of U-NO MuseTalk-TH Pro v5.0 on real GPU."""
    verify_secret(x_worker_secret)
    body = await request.json()
    room = AutonomousLiveRoom("qa_autonomous")
    room2 = AutonomousLiveRoom("qa_shared_room2")
    try:
        room.director.enabled = False
        room2.director.enabled = False
        await room.update_config(body)

        # Pillar 4B Benchmark: Measure Room #2 Shared GPU Latent Cache attach latency (`0 MB` extra VRAM!)
        t_sh = time.perf_counter()
        await room2.update_config({"characterId": room.config.character_id, "bgSceneId": room.config.bg_scene_id})
        shared_room2_attach_ms = round((time.perf_counter() - t_sh) * 1000.0, 2)

        # Pillar 4A Benchmark: Pure 48-frame GPU Pre-Baked Latent Cache + SDPA Channels-Last Throughput FPS!
        pure_48_ms = 0.0
        pure_musetalk_fps = 0.0
        talk_loop = room.actor.loops.get("talk") or room.actor.loops.get("idle")
        if MUSE_HUB.ready and talk_loop is not None and talk_loop.latent_stack_gpu is not None and torch is not None:
            idx48 = torch.tensor([i % talk_loop.length() for i in range(48)], device="cuda:0", dtype=torch.long)
            lat48 = talk_loop.latent_stack_gpu.index_select(0, idx48)
            aud48 = (
                MUSE_HUB.silent_whisper_token.repeat(48, 1, 1)
                if MUSE_HUB.silent_whisper_token is not None
                else torch.zeros((48, 50, 384), device="cuda:0", dtype=torch.float16)
            )
            # 1 warmup + 3 timed passes
            _ = MUSE_HUB.synthesize_mouth_batch(lat48, aud48)
            torch.cuda.synchronize()
            t_p0 = time.perf_counter()
            for _ in range(3):
                _ = MUSE_HUB.synthesize_mouth_batch(lat48, aud48)
            torch.cuda.synchronize()
            pure_48_ms = round(((time.perf_counter() - t_p0) * 1000.0) / 3.0, 2)
            pure_musetalk_fps = round((48.0 * 1000.0) / max(0.1, pure_48_ms), 1)

        # Pillar 5 Benchmark: `<0.5s` Real-Time Two-Stage Cloned Voice -> Lip First-Clause Latency!
        q_user = str(body.get("viewerUser") or "น้องเมย์")
        q_text = str(body.get("viewerQuestion") or "ผิวแพ้ง่ายใช้เซรั่มไฮยาได้ไหมคะ ราคาเท่าไหร่ครับ?")
        item = room.director.radar.push_comment(q_user, q_text, source="qa_test", force_priority=1)
        assert item is not None

        t_q0 = time.perf_counter()
        speak_info = await room.director.answer_chat_streaming_sub05s(item)
        first_clause_ms = round((time.perf_counter() - t_q0) * 1000.0, 1)

        # Allow parallel Stage B body clauses & micro-packet tail thread to finish queueing before tight offline tick loop
        if room.director._stream_bg_tasks:
            await asyncio.wait(list(room.director._stream_bg_tasks), timeout=6.0)
        await asyncio.sleep(0.15)

        w, h = room.canvas_size()
        bg = room.get_studio_bg(w, h)
        sample_frames_b64: list[str] = []
        before_gpen_b64: str = ""
        after_gpen_clean_b64: str = ""
        audio_peaks: list[int] = []
        t0 = time.perf_counter()
        n_ticks = int(body.get("numFrames") or 64)
        capture_indices = {0, 8, 18, 28, 40, min(n_ticks - 1, 54)}
        ab_frame_idx = 18
        for i in range(n_ticks):
            want_ab = i == ab_frame_idx
            if want_ab:
                setattr(room.actor, "_last_pre_gpen_bgr", None)
                setattr(room.actor, "_last_post_gpen_bgr", None)
            frm, pcm_b, room.rvm_rec, _ = room.actor.step_broadcast_tick(
                studio_bg_bgr=bg,
                rvm_rec=room.rvm_rec,
                relight_fn=room.apply_fast_studio_relight,
                capture_pre_gpen=want_ab,
            )
            if want_ab:
                pre_g = getattr(room.actor, "_last_pre_gpen_bgr", None)
                post_g = getattr(room.actor, "_last_post_gpen_bgr", None)
                if pre_g is not None:
                    ok_b, enc_b = cv2.imencode(".jpg", pre_g, [int(cv2.IMWRITE_JPEG_QUALITY), 97])
                    if ok_b:
                        before_gpen_b64 = base64.b64encode(enc_b.tobytes()).decode("ascii")
                if post_g is not None:
                    ok_a, enc_a = cv2.imencode(".jpg", post_g, [int(cv2.IMWRITE_JPEG_QUALITY), 97])
                    if ok_a:
                        after_gpen_clean_b64 = base64.b64encode(enc_a.tobytes()).decode("ascii")
            arr_p = np.frombuffer(pcm_b, dtype=np.int16)
            audio_peaks.append(int(np.max(np.abs(arr_p))) if arr_p.size else 0)
            if i in capture_indices:
                ok, enc = cv2.imencode(".jpg", frm, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
                if ok:
                    sample_frames_b64.append(base64.b64encode(enc.tobytes()).decode("ascii"))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "ok": True,
            "pro_version": "uno-musetalk-th-ultra-hd-v5.5",
            "musetalk_loaded": MUSE_HUB.ready,
            "musetalk_accel": MUSE_HUB.accel_backend,
            "gpen_512_loaded": MUSE_HUB.gpen_512_ready,
            "gpen_512_last_ms": MUSE_HUB.last_gpen_ms,
            "musetalk_pure_batch48_ms": pure_48_ms,
            "musetalk_pure_fps": pure_musetalk_fps,
            "musetalk_last_batch_ms": MUSE_HUB.last_batch_ms,
            "first_clause_latency_ms": first_clause_ms,
            "shared_room2_attach_ms": shared_room2_attach_ms,
            "shared_loops_cached": len(MUSE_HUB.shared_loop_cache),
            "voice_engine_used": speak_info.get("voiceEngineUsed"),
            "spoken_reply": speak_info.get("text"),
            "ticks_rendered": n_ticks,
            "compositor_loop_ms": elapsed_ms,
            "compositor_effective_fps": round((n_ticks * 1000.0) / max(1.0, elapsed_ms), 1),
            "non_silent_audio_ticks": sum(1 for p in audio_peaks if p > 100),
            "max_audio_peak": max(audio_peaks) if audio_peaks else 0,
            "beforeGpenFrameB64": before_gpen_b64,
            "afterGpenFrameB64": after_gpen_clean_b64,
            "sampleFramesB64": sample_frames_b64,
        }
    finally:
        await room2.close()
        await room.close()


# ============================================================================
# 4. Real-Time Synchronized Video (`0x01`) + Audio (`0x02`) WebSockets & Clean Feed
# ============================================================================
@app.websocket("/ws/live")
async def ws_autonomous_controller(ws: WebSocket) -> None:
    secret = (ws.query_params.get("secret") or ws.headers.get("x-worker-secret") or "").strip()
    if WORKER_SECRET and secret != WORKER_SECRET:
        await ws.close(code=1008)
        return

    session_id = str(ws.query_params.get("sessionId") or "cloud_studio")
    await ws.accept()

    existing = ROOMS.get(session_id)
    if existing is not None and not existing.ws_controllers:
        # Reuse pre-staged room (already enrolled with heavy uploaded twinVideoDataUrl via HTTPS POST!)
        room = existing
    else:
        old_room = ROOMS.pop(session_id, None)
        if old_room:
            await old_room.close()
        room = AutonomousLiveRoom(session_id)
        ROOMS[session_id] = room

    room.ws_controllers.add(ws)
    room.start_autonomous_broadcast()
    log.info(
        "Autonomous Live Room %s started (MuseTalk=%s, customVideo=%s)",
        session_id,
        MUSE_HUB.ready,
        room.custom_twin_video_bytes is not None,
    )

    try:
        await ws.send_text(
            json.dumps(
                {
                    "type": "autonomous_ready",
                    "sessionId": session_id,
                    "musetalk": MUSE_HUB.ready,
                    "localMode": IS_LOCAL_HOME_PC,
                }
            )
        )
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if "text" in msg and msg["text"]:
                data = json.loads(msg["text"])
                mtype = data.get("type")
                if mtype == "config":
                    await room.update_config(data.get("config") or {})
                    await ws.send_text(
                        json.dumps(
                            {
                                "type": "ack_config",
                                "character": room.config.character_id,
                                "voiceId": room.config.voice_id,
                                "musetalk": MUSE_HUB.ready,
                                "radarStatus": room.director.radar.radar_status,
                            }
                        )
                    )
                elif mtype == "chat":
                    it = room.director.radar.push_comment(
                        user=str(data.get("user") or "ลูกค้า"),
                        text=str(data.get("text") or ""),
                        source="live_chat",
                    )
                    if it:
                        await room.broadcast_json_event(
                            {
                                "type": "chat_received",
                                "id": it.id,
                                "priority": it.priority,
                                "user": it.user,
                                "text": it.text,
                            }
                        )
                elif mtype == "whisper":
                    if data.get("interruptNow"):
                        room.actor.clear_speech_queue()
                    room.director.radar.push_comment(
                        user="หลังบ้าน",
                        text=str(data.get("text") or ""),
                        source="whisper",
                        force_priority=0,
                    )
                elif mtype == "ping":
                    await ws.send_text(json.dumps({"type": "pong", "ts": int(time.time())}))
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        log.warning("Autonomous WS %s closed: %s", session_id, exc)
    finally:
        room.ws_controllers.discard(ws)
        if not room.ws_controllers:
            popped = ROOMS.pop(session_id, None)
            if popped:
                await popped.close()
        log.info("Autonomous Live Room %s cleaned up (remaining=%d)", session_id, len(ROOMS))


@app.websocket("/ws/viewer")
async def ws_clean_broadcast_viewer(ws: WebSocket) -> None:
    secret = (ws.query_params.get("secret") or ws.headers.get("x-worker-secret") or "").strip()
    if WORKER_SECRET and secret != WORKER_SECRET:
        await ws.close(code=1008)
        return
    session_id = str(ws.query_params.get("sessionId") or "local_studio")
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


@app.get("/clean", response_class=HTMLResponse)
async def local_clean_broadcast_window(sessionId: str = "local_studio") -> str:
    """Zero-latency Clean Broadcast Window (Video + Synced 24kHz Audio!) for OBS / TikTok Live Studio Capture."""
    return f"""<!DOCTYPE html>
<html lang="th">
<head>
<meta charset="UTF-8">
<title>U-NO AI Live — หน้าต่างออกอากาศคลีน (ภาพ + เสียง AI 30 FPS)</title>
<style>
  html,body {{ margin:0; padding:0; width:100vw; height:100vh; background:#000; overflow:hidden; font-family:system-ui,sans-serif; }}
  canvas {{ width:100vw; height:100vh; object-fit:contain; display:block; }}
  #unmuteBtn {{ position:fixed; bottom:18px; right:18px; background:#f43f5e; color:#fff; border:none; padding:10px 18px; border-radius:999px; font-weight:700; cursor:pointer; z-index:10; box-shadow:0 8px 24px rgba(0,0,0,0.45); }}
</style>
</head>
<body>
<canvas id="c"></canvas>
<button id="unmuteBtn" style="display:none;">🔊 คลิก 1 ครั้งเพื่อเปิดเสียงออกอากาศ</button>
<script>
const c = document.getElementById('c');
const ctx = c.getContext('2d');
const btn = document.getElementById('unmuteBtn');
let audioCtx = null, nextTime = 0;
function ensureAudio() {{
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)({{ sampleRate: 24000 }});
  if (audioCtx.state === 'suspended') {{
    audioCtx.resume().then(() => {{ btn.style.display = 'none'; }}).catch(() => {{ btn.style.display = 'block'; }});
  }}
}}
btn.onclick = () => {{ ensureAudio(); btn.style.display = 'none'; }};
window.addEventListener('click', ensureAudio);
function playPcm24k(u8) {{
  ensureAudio();
  if (!audioCtx || audioCtx.state !== 'running') {{ btn.style.display = 'block'; return; }}
  const i16 = new Int16Array(u8.buffer, u8.byteOffset, Math.floor(u8.byteLength / 2));
  const buf = audioCtx.createBuffer(1, i16.length, 24000);
  const ch = buf.getChannelData(0);
  for (let i = 0; i < i16.length; i++) ch[i] = i16[i] / 32768.0;
  const src = audioCtx.createBufferSource();
  src.buffer = buf;
  src.connect(audioCtx.destination);
  const now = audioCtx.currentTime;
  if (nextTime < now + 0.02) nextTime = now + 0.06;
  src.start(nextTime);
  nextTime += buf.duration;
}}
function connect() {{
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(`${{proto}}//${{location.host}}/ws/viewer?sessionId=${{encodeURIComponent({sessionId!r})}}`);
  ws.binaryType = 'arraybuffer';
  ws.onmessage = async (ev) => {{
    if (!(ev.data instanceof ArrayBuffer)) return;
    const u8 = new Uint8Array(ev.data);
    if (u8.length < 2) return;
    if (u8[0] === 2) {{ playPcm24k(u8.subarray(1)); return; }}
    const jpg = u8[0] === 1 ? u8.subarray(1) : u8;
    const bmp = await createImageBitmap(new Blob([jpg], {{ type: 'image/jpeg' }}));
    if (c.width !== bmp.width || c.height !== bmp.height) {{ c.width = bmp.width; c.height = bmp.height; }}
    ctx.drawImage(bmp, 0, 0);
    bmp.close();
  }};
  ws.onclose = () => setTimeout(connect, 2000);
}}
ensureAudio();
connect();
</script>
</body>
</html>"""
