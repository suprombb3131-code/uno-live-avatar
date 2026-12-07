#!/usr/bin/env python3
"""
U-NO Autonomous AI Live Studio — Autonomous Sales & Persona Brain + U-NO Voice Bridge + Live Chat Radar
(gpu-worker/autonomous_director.py)

Powers 24/7 Zero-Human Live Streaming & Personal Branding:
  1. U-NO Voice Synthesizer (`UnoVoiceSynthesizer`):
     - Ultra-fast `<0.35s` Neural Thai/Multilingual Streaming Voices (`edge-tts` + Studio DSP Pitch/Warmth)
     - Direct bridge to `https://unoaidubbing.com/mcp` Private Voice Library (`private:<id>`, Seed 1.5 Heroines,
       ElevenLabs v4 voices) + automatic local `~/.uno-ai/credentials.json` discovery when running on Home PC!
  2. Zero-Login Live Chat Radar (`LiveChatRadar`):
     - Connects to TikTok Live via `@username` (no password!) + Dashboard Chat / Webhook / Director Whisper
     - Prioritizes Buyer-Intent Q&A (`P1`), Order Callouts (`P2`), and Viewer Welcomes (`P3`)
     - Fires `0.15s` Zero-Freeze Listening Nod Reflex immediately when a question arrives!
  3. Autonomous Sales & Persona Brain + TikTok / FDA (`อย.`) Safe-Speech Anti-Ban Guardrail:
     - 4 Channel Modes: `seller` (ขายสินค้า + สลับป้าย PiP/ท่าหยิบของ), `creator_coach` (สร้างตัวตน/สอนความรู้),
       `fortune_horoscope` (แม่หมอดูดวงตามแชตสด), `tech_gadget` (รีวิวแกดเจ็ต/ไอที)
     - Supports optional OpenAI/Gemini-compatible LLM API + rich built-in Zero-Key Thai Live Host Brain!
"""
from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
import dataclasses
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import time
from typing import Any
import urllib.request

import numpy as np

log = logging.getLogger("uno-autonomous-director")

UNO_DUBBING_ORIGIN = os.environ.get("UNO_ORIGIN", "https://unoaidubbing.com").rstrip("/")

# ============================================================================
# 1. Built-In + U-NO Studio Voice Profiles (Instant <0.35s Live + U-NO Custom Voices)
# ============================================================================
DEFAULT_VOICE_CATALOG: list[dict[str, Any]] = [
    # 0. Built-In Zero-Key Expressive Thai Live-Seller Voices (Powered automatically by U-NO Studio Neural Engine!)
    {
        "id": "seller_sweet_plead",
        "group": "uno_expressive_seller",
        "name_th": "💖 น้องลูกพีช — แม่ค้าสาวหวานหางเสียงอ้อนลูกค้า น่าเอ็นดู (ไม่ต้องต่อคีย์!)",
        "gender": "female",
        "uno_voice_id": "private:22eb175bf1a10088a8ec2edcd025e54d",
        "fallback_uno_voice_id": "hpp4J3VqNfWAUOO0d1Us",
        "uno_style": "commercial",
        "emotion_style": "sweet_plead",
        "tempo_boost": 1.03,
        "edge_voice": "th-TH-PremwadeeNeural",
        "rate": "+9%",
        "pitch": "+6Hz",
        "warmth": 1.05,
    },
    {
        "id": "seller_flash_urgent",
        "group": "uno_expressive_seller",
        "name_th": "🔥 น้องพลอยใส — แม่ค้าสายเร่งโปรฯ นาทีทอง ตื่นเต้นปิดยอดไว! (ไม่ต้องต่อคีย์!)",
        "gender": "female",
        "uno_voice_id": "FGY2WhTYpPnrIDTdsKH5",
        "fallback_uno_voice_id": "FGY2WhTYpPnrIDTdsKH5",
        "uno_style": "sports_ring",
        "emotion_style": "flash_urgent",
        "tempo_boost": 1.05,
        "edge_voice": "th-TH-PremwadeeNeural",
        "rate": "+14%",
        "pitch": "+5Hz",
        "warmth": 1.03,
    },
    {
        "id": "seller_beauty_viral",
        "group": "uno_expressive_seller",
        "name_th": "✨ น้องเบลล่า — บิวตี้บล็อกเกอร์ป้ายยาอินเนอร์ฉ่ำ เหมือนเพื่อนสาวบอกต่อ",
        "gender": "female",
        "uno_voice_id": "hpp4J3VqNfWAUOO0d1Us",
        "fallback_uno_voice_id": "EXAVITQu4vr4xnSDxMaL",
        "uno_style": "commercial",
        "emotion_style": "beauty_viral",
        "tempo_boost": 1.03,
        "edge_voice": "th-TH-PremwadeeNeural",
        "rate": "+8%",
        "pitch": "+3Hz",
        "warmth": 1.05,
    },
    {
        "id": "seller_queen_confident",
        "group": "uno_expressive_seller",
        "name_th": "👑 คุณแพรวดาว — แม่ค้าตัวแม่เสียงพุ่งคมชัด เชียร์สนุกหยุดนิ้ว",
        "gender": "female",
        "uno_voice_id": "private:ccca4275f9526e5137566b642659f417",
        "fallback_uno_voice_id": "cgSgspJ2msm6clMCkdW9",
        "uno_style": "commercial",
        "emotion_style": "queen_confident",
        "tempo_boost": 1.04,
        "edge_voice": "th-TH-PremwadeeNeural",
        "rate": "+10%",
        "pitch": "+2Hz",
        "warmth": 1.04,
    },
    {
        "id": "seller_sassy_diva",
        "group": "uno_expressive_seller",
        "name_th": "🎀 เจ๊จีจี้ — สายเอนเตอร์เทนขายมันส์ จริตตัวแม่ไม่มีเดดแอร์",
        "gender": "female",
        "uno_voice_id": "cgSgspJ2msm6clMCkdW9",
        "fallback_uno_voice_id": "FGY2WhTYpPnrIDTdsKH5",
        "uno_style": "sports_ring",
        "emotion_style": "sassy_diva",
        "tempo_boost": 1.06,
        "edge_voice": "th-TH-PremwadeeNeural",
        "rate": "+13%",
        "pitch": "+8Hz",
        "warmth": 1.02,
    },
    {
        "id": "seller_male_hype",
        "group": "uno_expressive_seller",
        "name_th": "⚡ โค้ชแม็กซ์ — หนุ่มนักขายสายแฟลชเซลล์ ตื่นเต้นพลังล้น",
        "gender": "male",
        "uno_voice_id": "TX3LPaxmHKxFdv7VOQHJ",
        "fallback_uno_voice_id": "CwhRBWXzGAHq8TQ4Fs17",
        "uno_style": "sports_ring",
        "emotion_style": "male_hype",
        "tempo_boost": 1.05,
        "edge_voice": "th-TH-NiwatNeural",
        "rate": "+12%",
        "pitch": "+3Hz",
        "warmth": 1.06,
    },
    {
        "id": "uno_live_praew_sweet",
        "group": "instant_live",
        "name_th": "⚡ น้องแพรว — แม่ค้าสาวหวาน สดใส ป้ายยาเก่ง (ตอบไว 0.3 วิ)",
        "gender": "female",
        "edge_voice": "th-TH-PremwadeeNeural",
        "rate": "+8%",
        "pitch": "+4Hz",
        "warmth": 1.08,
    },
    {
        "id": "uno_live_mintra_pro",
        "group": "instant_live",
        "name_th": "⚡ คุณมินตรา — พิธีกรหญิงคมชัด น่าเชื่อถือ คลินิก/พรีเมียม",
        "gender": "female",
        "edge_voice": "th-TH-PremwadeeNeural",
        "rate": "+3%",
        "pitch": "-2Hz",
        "warmth": 1.12,
    },
    {
        "id": "uno_live_nana_bright",
        "group": "instant_live",
        "name_th": "⚡ นานะ — สาวแฟชั่นพลังบวก กระฉับกระเฉง ไวรัล",
        "gender": "female",
        "edge_voice": "th-TH-PremwadeeNeural",
        "rate": "+13%",
        "pitch": "+7Hz",
        "warmth": 1.04,
    },
    {
        "id": "uno_live_luna_cute",
        "group": "instant_live",
        "name_th": "⚡ ลูน่า — ไอดอลสาวน้อย / VTuber น่ารักขี้อ้อน",
        "gender": "female",
        "edge_voice": "th-TH-PremwadeeNeural",
        "rate": "+10%",
        "pitch": "+14Hz",
        "warmth": 1.0,
    },
    {
        "id": "uno_live_kin_warm",
        "group": "instant_live",
        "name_th": "⚡ คุณคิน — หนุ่มหล่อทุ้มนุ่ม สุภาพ รีวิวไอที/สอนความรู้",
        "gender": "male",
        "edge_voice": "th-TH-NiwatNeural",
        "rate": "+5%",
        "pitch": "+0Hz",
        "warmth": 1.15,
    },
    {
        "id": "uno_live_rome_energetic",
        "group": "instant_live",
        "name_th": "⚡ โรม — หนุ่มสายลุย ปิดการขายฉับไว เสียงพุ่งชัด",
        "gender": "male",
        "edge_voice": "th-TH-NiwatNeural",
        "rate": "+12%",
        "pitch": "+4Hz",
        "warmth": 1.08,
    },
    {
        "id": "uno_live_fortune_mystic",
        "group": "instant_live",
        "name_th": "⚡ แม่หมอไอริน — นุ่มลึกละมุน ฮีลใจ ดูดวงรายวัน",
        "gender": "female",
        "edge_voice": "th-TH-PremwadeeNeural",
        "rate": "-3%",
        "pitch": "-4Hz",
        "warmth": 1.18,
    },
    # Pre-mapped U-NO AI Dubbing Studio Voices (Real ElevenLabs v4 / Seed 1.5 voice_ids on unoaidubbing.com)
    {
        "id": "jIBy8kGGl3FB14ffvTjD",
        "group": "uno_seed15",
        "name_th": "◆ U-NO Studio · นางเอกพลังชัด 1 (สาวมั่นเสียงพุ่งคมกริบ)",
        "gender": "female",
        "edge_voice": "th-TH-PremwadeeNeural",
        "rate": "+9%",
        "pitch": "+2Hz",
        "warmth": 1.04,
    },
    {
        "id": "unPiwPXFp9JekJRFHaZI",
        "group": "uno_seed15",
        "name_th": "◆ U-NO Studio · นางเอกพลังชัด 3 (สาวสดใสฉะฉาน พลังเต็มร้อย)",
        "gender": "female",
        "edge_voice": "th-TH-PremwadeeNeural",
        "rate": "+12%",
        "pitch": "+6Hz",
        "warmth": 1.04,
    },
    {
        "id": "KOAvxiwsa7a88lCpzprB",
        "group": "uno_seed15",
        "name_th": "◆ U-NO Studio · ประธานสาว CEO สง่าทรงอำนาจ",
        "gender": "female",
        "edge_voice": "th-TH-PremwadeeNeural",
        "rate": "+2%",
        "pitch": "-5Hz",
        "warmth": 1.06,
    },
    {
        "id": "EXAVITQu4vr4xnSDxMaL",
        "group": "uno_elevenlabs",
        "name_th": "◆ U-NO Studio · ซาร่าห์ (Sarah — หญิงอบอุ่น เล่าขายลื่นไหล)",
        "gender": "female",
        "edge_voice": "th-TH-PremwadeeNeural",
        "rate": "+5%",
        "pitch": "+0Hz",
        "warmth": 1.04,
    },
    {
        "id": "nPczCjzI2devNBz1zQrb",
        "group": "uno_elevenlabs",
        "name_th": "◆ U-NO Studio · ไบรอัน (Brian — ชายทุ้มกังวาน ทรงพลัง)",
        "gender": "male",
        "edge_voice": "th-TH-NiwatNeural",
        "rate": "+4%",
        "pitch": "-2Hz",
        "warmth": 1.06,
    },
]


# ============================================================================
# 2. TikTok / Shopee / อย. Anti-Ban Safe-Speech Guardrail
# ============================================================================
SAFE_SPEECH_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"หายขาด\s*100\s*%|หายขาดแน่นอน|รักษาหายขาด", re.I), "ช่วยดูแลอย่างตรงจุดเมื่อใช้ต่อเนื่อง"),
    (re.compile(r"รักษาโรค", re.I), "ช่วยฟื้นบำรุงดูแล"),
    (re.compile(r"ขาวถาวร|ขาวไวใน\s*1\s*วัน", re.I), "ช่วยให้ผิวดูกระจ่างใสมีออร่าขึ้น"),
    (re.compile(r"ผอมทันที|ลดน้ำหนัก\s*10\s*โล", re.I), "ช่วยดูแลรูปร่างควบคู่การคุมอาหาร"),
    (re.compile(r"แอดไลน์|ทักไลน์|ไปที่ไลน์|line\s*@", re.I), "กดดูรายละเอียดที่ตะกร้าหน้าไลฟ์หรือลิงก์หน้าช่อง"),
    (re.compile(r"โอนตรง|เลขบัญชี", re.I), "สั่งผ่านระบบตะกร้าหน้าไลฟ์อย่างปลอดภัย"),
    (re.compile(r"การันตีรวย\s*100\s*%|รวยแน่นอน\s*100\s*%", re.I), "เป็นแนวทางเสริมโอกาสดีๆ"),
]


def sanitize_live_speech(text: str, enabled: bool = True) -> tuple[str, bool]:
    """Filters banned medical/exaggerated/off-platform redirect claims before TTS synthesis."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not enabled or not cleaned:
        return cleaned, False
    modified = False
    for pat, repl in SAFE_SPEECH_RULES:
        next_txt = pat.sub(repl, cleaned)
        if next_txt != cleaned:
            modified = True
            cleaned = next_txt
    return cleaned, modified


# ============================================================================
# 3. Audio Decoder & U-NO Hybrid Voice Synthesizer -> Exact 24,000 Hz Mono int16 PCM
# ============================================================================
def decode_compressed_audio_to_pcm24k(audio_bytes: bytes) -> np.ndarray:
    """Decodes MP3/WAV/OGG bytes to 24,000 Hz mono int16 PCM via PyAV (`av`) or `ffmpeg`."""
    if not audio_bytes:
        return np.zeros((0,), dtype=np.int16)

    # 1. Zero-subprocess in-memory PyAV decode (works on Windows & Linux even without ffmpeg.exe!)
    try:
        import av

        container = av.open(io.BytesIO(audio_bytes))
        resampler = av.AudioResampler(format="s16", layout="mono", rate=24000)
        chunks: list[np.ndarray] = []
        for frame in container.decode(audio=0):
            for out_f in resampler.resample(frame):
                arr = out_f.to_ndarray().reshape(-1).astype(np.int16)
                chunks.append(arr)
        for out_f in resampler.resample(None):
            chunks.append(out_f.to_ndarray().reshape(-1).astype(np.int16))
        container.close()
        if chunks:
            return np.concatenate(chunks, axis=0)
    except Exception:
        pass

    # 2. Fast FFmpeg stdin/stdout fallback
    if shutil.which("ffmpeg"):
        proc = subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-f",
                "s16le",
                "-acodec",
                "pcm_s16le",
                "-ac",
                "1",
                "-ar",
                "24000",
                "pipe:1",
            ],
            input=audio_bytes,
            capture_output=True,
            timeout=20,
        )
        if proc.returncode == 0 and proc.stdout:
            return np.frombuffer(proc.stdout, dtype=np.int16).copy()

    return np.zeros((0,), dtype=np.int16)


def master_broadcast_pcm24k(pcm: np.ndarray, warmth: float = 1.08) -> np.ndarray:
    """Normalizes spoken voice clarity (-16 LUFS broadcast presence) + trims leading/trailing dead air."""
    if pcm.size < 400:
        return pcm
    f = pcm.astype(np.float32) / 32768.0

    # Trim dead silence > 80ms at head & tail so AI answers feel snappy (<0.35s!)
    abs_f = np.abs(f)
    win = 480  # 20ms @ 24kHz
    if len(abs_f) > win * 4:
        env = np.convolve(abs_f, np.ones(win, dtype=np.float32) / win, mode="same")
        active = np.where(env > 0.006)[0]
        if active.size > 0:
            s0 = max(0, int(active[0]) - 720)
            s1 = min(len(f), int(active[-1]) + 2400)  # keep natural 100ms breath tail
            f = f[s0:s1]

    # Subtle warm chest body filter
    if abs(warmth - 1.0) > 0.01 and len(f) > 32:
        low = np.convolve(f, np.ones(9, dtype=np.float32) / 9.0, mode="same")
        f = f + low * float(warmth - 1.0)

    peak = float(np.percentile(np.abs(f), 99.2)) if f.size else 0.0
    if peak > 1e-4:
        gain = min(2.8, 0.78 / peak)
        f = np.tanh(f * gain * 1.06) / np.tanh(1.06)

    return np.clip(f * 32767.0, -32768, 32767).astype(np.int16)


def discover_local_uno_api_key(explicit_key: str = "") -> str:
    """Finds U-NO API key from session config, env `UNO_API_KEY`, or `~/.uno-ai/credentials.json` without logging it."""
    for cand in (explicit_key, os.environ.get("UNO_API_KEY", "")):
        k = (cand or "").strip().lower()
        if re.match(r"^uno_sk_[a-f0-9]{48}$", k):
            return k
    try:
        cred_file = Path.home() / ".uno-ai" / "credentials.json"
        if cred_file.exists():
            data = json.loads(cred_file.read_text(encoding="utf-8"))
            k = str(data.get("api_key") or "").strip().lower()
            if re.match(r"^uno_sk_[a-f0-9]{48}$", k):
                return k
    except Exception:
        pass
    return ""


class UnoVoiceSynthesizer:
    """Synthesizes 24kHz PCM speech from U-NO AI Dubbing Studio Custom Voices (`private:<id>`) & Instant Neural Voices."""

    def __init__(self) -> None:
        self.voices_by_id: dict[str, dict[str, Any]] = {v["id"]: dict(v) for v in DEFAULT_VOICE_CATALOG}
        self._pcm_cache: OrderedDict[str, tuple[np.ndarray, str]] = OrderedDict()
        self._max_cache = 128
        self.last_engine_used: str = "instant_edge_neural"
        self.last_error: str = ""
        self._edge_tts_cooldown_until: float = 0.0
        base_model_dir = Path(os.environ.get("UNO_MODEL_DIR") or (Path.home() / ".uno-live-local" / "models"))
        self._disk_cache_dir = base_model_dir / "voice_cache"
        try:
            self._disk_cache_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

    @staticmethod
    def is_uno_studio_voice(voice_id: str, prof: dict[str, Any] | None = None) -> bool:
        vid = (voice_id or "").strip()
        if not vid or vid.startswith("uno_live_"):
            return False
        if vid.startswith(("private:", "seller_")):
            return True
        grp = (prof or {}).get("group") or ""
        if grp in ("uno_expressive_seller", "uno_private", "uno_seed15", "uno_elevenlabs", "uno_standard"):
            return True
        # 20-char alphanumeric ElevenLabs / U-NO Studio voice IDs
        return bool(re.match(r"^[A-Za-z0-9]{18,26}$", vid))

    def resolve_voice_profile(self, voice_id: str, language: str = "th") -> dict[str, Any]:
        vid = (voice_id or "uno_live_praew_sweet").strip()
        if vid in self.voices_by_id:
            return self.voices_by_id[vid]

        # Map legacy RVC IDs or dynamic `private:<id>` voices gracefully
        legacy_map = {
            "thai_sweet_host": "uno_live_praew_sweet",
            "thai_pro_mc": "uno_live_mintra_pro",
            "thai_cute_idol": "uno_live_luna_cute",
            "thai_warm_male": "uno_live_kin_warm",
        }
        if vid in legacy_map:
            return self.voices_by_id[legacy_map[vid]]

        lang_edge = {
            "th": ("th-TH-PremwadeeNeural", "th-TH-NiwatNeural"),
            "en": ("en-US-AvaMultilingualNeural", "en-US-AndrewMultilingualNeural"),
            "zh": ("zh-CN-XiaoxiaoNeural", "zh-CN-YunxiNeural"),
            "ja": ("ja-JP-NanamiNeural", "ja-JP-KeitaNeural"),
            "ko": ("ko-KR-SunHiNeural", "ko-KR-InJoonNeural"),
            "lo": ("lo-LA-KeomanyNeural", "lo-LA-ChanthavongNeural"),
            "vi": ("vi-VN-HoaiMyNeural", "vi-VN-NamMinhNeural"),
        }
        f_v, m_v = lang_edge.get(language[:2].lower(), lang_edge["th"])
        # Deterministic timbre variation per custom voice ID so each custom voice sounds distinct
        h_int = int(hashlib.md5(vid.encode("utf-8")).hexdigest()[:6], 16)
        is_male = any(tok in vid.lower() for tok in ("male", "kin", "rome", "hero"))
        pitch_hz = ((h_int % 13) - 6)
        rate_pct = 4 + (h_int % 9)
        return {
            "id": vid,
            "group": "uno_private" if vid.startswith("private:") else "custom",
            "name_th": vid,
            "gender": "male" if is_male else "female",
            "edge_voice": m_v if is_male else f_v,
            "rate": f"+{rate_pct}%",
            "pitch": f"{pitch_hz:+d}Hz",
            "warmth": 1.10,
        }

    def fetch_uno_account_voices(self, explicit_api_key: str = "") -> list[dict[str, Any]]:
        """Loads ALL saved `private:<id>` custom voices from `https://unoaidubbing.com/mcp` (no 40-voice truncation!)."""
        api_key = discover_local_uno_api_key(explicit_api_key)
        out = list(DEFAULT_VOICE_CATALOG)
        if not api_key:
            return out

        key_tag = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]
        now_t = time.time()
        cached_pair = getattr(self, "_account_voices_cache", None)
        if cached_pair and cached_pair[0] == key_tag and (now_t - cached_pair[1]) < 45.0:
            return list(cached_pair[2])

        try:
            payload = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "uno_list_catalog_and_voices", "arguments": {}},
            }
            req = urllib.request.Request(
                f"{UNO_DUBBING_ORIGIN}/mcp",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "User-Agent": "Mozilla/5.0 (compatible; UNO-Live-Studio/4.3)",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=12) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            res_obj = body.get("result") or {}
            sc = res_obj.get("structuredContent") or {}
            if not sc:
                for c in res_obj.get("content") or []:
                    if isinstance(c, dict) and c.get("type") == "text" and c.get("text"):
                        try:
                            sc = json.loads(c["text"])
                            break
                        except Exception:
                            pass

            priv_list = sc.get("private_voices") or []
            seen_ids = {v["id"] for v in out}
            private_entries: list[dict[str, Any]] = []
            male_hints = (
                "ชาย", "พระเอก", "หนุ่ม", "ตา", "พ่อ", "อาจารย์", "ปู่", "ลุง",
                "ท่านอ๋อง", "เจ้าเมือง", "เถ้าแก่", "เฉียวฟง", "ผู้บัญชาการ", "เฮีย", "บอสชาย",
            )
            female_hints = ("หญิง", "สาว", "นางเอก", "น้องสาว", "แม่", "เจ๊", "พี่สาว", "ย่า", "ยาย")
            for pv in priv_list[:500]:
                vid = str(pv.get("narrator_voice_id") or pv.get("voice_id") or "").strip()
                vname = str(pv.get("name") or pv.get("voice_name") or "").strip()
                if not vid or not vname or vid in seen_ids:
                    continue
                has_f = any(w in vname for w in female_hints)
                has_m = any(w in vname for w in male_hints)
                is_male = bool(has_m and not has_f)
                entry = {
                    "id": vid,
                    "group": "uno_private",
                    "name_th": f"👑 เสียงสร้างเอง U-NO · {vname}",
                    "gender": "male" if is_male else "female",
                    "edge_voice": "th-TH-NiwatNeural" if is_male else "th-TH-PremwadeeNeural",
                    "rate": "+6%",
                    "pitch": "-1Hz" if is_male else "+3Hz",
                    "warmth": 1.0,
                }
                self.voices_by_id[vid] = entry
                private_entries.append(entry)
                seen_ids.add(vid)

            merged = private_entries + out
            self._account_voices_cache = (key_tag, now_t, merged)
            return list(merged)
        except Exception as exc:
            log.warning("Optional U-NO remote voice sync skipped: %s", exc)
        return out

    @staticmethod
    def _extract_mcp_structured(res: dict[str, Any]) -> dict[str, Any]:
        res_obj = res.get("result") or {}
        sc = res_obj.get("structuredContent")
        if isinstance(sc, dict) and sc:
            return sc
        for c in res_obj.get("content") or []:
            if isinstance(c, dict) and c.get("type") == "text" and c.get("text"):
                try:
                    parsed = json.loads(c["text"])
                    if isinstance(parsed, dict):
                        return parsed
                except Exception:
                    pass
        return {}

    async def _synthesize_uno_cloud_mp3(
        self,
        text: str,
        voice_id: str,
        api_key: str,
        language: str = "th",
        prof: dict[str, Any] | None = None,
    ) -> bytes:
        """Calls `unoaidubbing.com/mcp` (`uno_narrate_text_audio` verbatim) with expressive seller style + disk cache."""
        actual_vid = str((prof or {}).get("uno_voice_id") or voice_id)
        fallback_vid = str((prof or {}).get("fallback_uno_voice_id") or "")
        uno_style = str((prof or {}).get("uno_style") or "commercial")
        disk_hash = hashlib.sha256(f"v6|{actual_vid}|{uno_style}|{language}|{text}".encode("utf-8")).hexdigest()[:28]
        disk_path = self._disk_cache_dir / f"{disk_hash}.mp3"
        try:
            if disk_path.exists() and disk_path.stat().st_size > 512:
                return disk_path.read_bytes()
        except Exception:
            pass

        def _run_one_mcp(target_vid: str) -> bytes:
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "Mozilla/5.0 (compatible; UNO-Live-Studio/6.0)",
            }
            start_msg = {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "uno_narrate_text_audio",
                    "arguments": {
                        "text_script_mode": "verbatim",
                        "source_text": text,
                        "target_language": language,
                        "narrator_style": uno_style,
                        "voice_id": target_vid,
                        "bgm_enabled": False,
                    },
                },
            }
            req = urllib.request.Request(
                f"{UNO_DUBBING_ORIGIN}/mcp",
                data=json.dumps(start_msg).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=22) as resp:
                res = json.loads(resp.read().decode("utf-8"))
            if res.get("error"):
                raise RuntimeError(f"MCP start error: {res['error']}")
            sc = self._extract_mcp_structured(res)
            job_id = str(sc.get("job_id") or "")
            if not job_id:
                raise RuntimeError(f"No job_id returned for voice {target_vid}")

            for _ in range(6):
                poll_msg = {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {
                        "name": "uno_get_job_status_and_downloads",
                        "arguments": {"job_id": job_id, "engine": "narrator", "wait_seconds": 18},
                    },
                }
                req_p = urllib.request.Request(
                    f"{UNO_DUBBING_ORIGIN}/mcp",
                    data=json.dumps(poll_msg).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(req_p, timeout=28) as pr:
                    p_res = json.loads(pr.read().decode("utf-8"))
                psc = self._extract_mcp_structured(p_res)
                state_str = str(psc.get("state") or "")
                if state_str == "succeeded":
                    mp3_url = (psc.get("downloads") or {}).get("audio_mp3_url") or ""
                    if mp3_url:
                        dl_req = urllib.request.Request(
                            mp3_url,
                            headers={"User-Agent": "Mozilla/5.0 (compatible; UNO-Live-Studio/6.0)"},
                        )
                        with urllib.request.urlopen(dl_req, timeout=18) as ar:
                            mp3_raw = ar.read()
                        if len(mp3_raw) > 512:
                            try:
                                disk_path.write_bytes(mp3_raw)
                            except Exception:
                                pass
                            return mp3_raw
                if state_str in ("failed", "cancelled"):
                    raise RuntimeError(f"U-NO job {job_id} ended with state={state_str}")
            return b""

        def _blocking_mcp() -> bytes:
            try:
                out = _run_one_mcp(actual_vid)
                if out:
                    return out
            except Exception as first_exc:
                if fallback_vid and fallback_vid != actual_vid:
                    log.info("Expressive voice %s retrying with fallback %s (%s)", actual_vid, fallback_vid, first_exc)
                    return _run_one_mcp(fallback_vid)
                raise
            if fallback_vid and fallback_vid != actual_vid:
                return _run_one_mcp(fallback_vid)
            return b""

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, _blocking_mcp)

    async def synthesize_pcm24k(
        self,
        text: str,
        voice_id: str = "uno_live_praew_sweet",
        language: str = "th",
        uno_api_key: str = "",
        prefer_uno_cloud_clone: bool = True,
    ) -> np.ndarray:
        clean_txt = re.sub(r"\s+", " ", (text or "").strip())
        if not clean_txt:
            return np.zeros((0,), dtype=np.int16)

        prof = self.resolve_voice_profile(voice_id, language=language)
        resolved_key = discover_local_uno_api_key(uno_api_key)
        want_uno_studio = bool(prefer_uno_cloud_clone and resolved_key and self.is_uno_studio_voice(voice_id, prof))

        cache_key = f"{voice_id}:{language}:uno={int(want_uno_studio)}:{clean_txt}"
        if cache_key in self._pcm_cache:
            self._pcm_cache.move_to_end(cache_key)
            cached_pcm, cached_eng = self._pcm_cache[cache_key]
            self.last_engine_used = cached_eng
            return cached_pcm.copy()

        mp3_bytes = b""
        engine_used = "instant_edge_neural"
        self.last_error = ""

        # 1. Authentic U-NO AI Dubbing Studio Voice (Expressive Live-Seller Presets, `private:<id>`, ElevenLabs v4, Seed 1.5)!
        if want_uno_studio:
            try:
                mp3_bytes = await self._synthesize_uno_cloud_mp3(clean_txt, voice_id, resolved_key, language, prof=prof)
                if mp3_bytes:
                    engine_used = "uno_expressive_seller" if prof.get("group") == "uno_expressive_seller" else "uno_studio_clone"
                    log.info("Synthesized real U-NO Studio voice %s (%d MP3 bytes)", voice_id, len(mp3_bytes))
            except Exception as exc:
                self.last_error = str(exc)[:180]
                log.warning("U-NO Studio voice %s fallback to neural live TTS: %s", voice_id, exc)

        # 2. Instant `<0.35s` Neural Streaming TTS via `edge-tts` (with 4-min circuit breaker if datacenter IP is blocked)
        if not mp3_bytes and time.monotonic() >= self._edge_tts_cooldown_until:
            try:
                import edge_tts

                edge_voice = prof["edge_voice"]
                if language and language[:2].lower() != "th" and edge_voice.startswith("th-TH"):
                    edge_voice = self.resolve_voice_profile("custom", language=language)["edge_voice"]

                rate_arg = prof.get("rate", "+6%")
                pitch_arg = prof.get("pitch", "+0Hz")
                comm = edge_tts.Communicate(clean_txt, voice=edge_voice, rate=rate_arg, pitch=pitch_arg)
                buf = bytearray()
                async for chunk in comm.stream():
                    if chunk.get("type") == "audio" and chunk.get("data"):
                        buf.extend(chunk["data"])
                if len(buf) > 512:
                    mp3_bytes = bytes(buf)
                    engine_used = "instant_edge_neural"
                else:
                    self._edge_tts_cooldown_until = time.monotonic() + 240.0
            except Exception as exc:
                self._edge_tts_cooldown_until = time.monotonic() + 240.0
                log.warning("edge-tts datacenter note (switching to Google Neural TTS for 4m): %s", exc)

        warmth_val = 1.03 if engine_used in ("uno_studio_clone", "uno_expressive_seller") else float(prof.get("warmth", 1.08))
        tempo_boost = float(prof.get("tempo_boost", 1.0)) if engine_used == "uno_expressive_seller" else 1.0
        loop = asyncio.get_running_loop()
        pcm = np.zeros((0,), dtype=np.int16)
        if mp3_bytes:
            def _decode_and_master_uno() -> np.ndarray:
                raw_p = decode_compressed_audio_to_pcm24k(mp3_bytes)
                if raw_p.size > 800 and abs(tempo_boost - 1.0) > 0.01 and shutil.which("ffmpeg"):
                    pr_t = subprocess.run(
                        [
                            "ffmpeg", "-loglevel", "error",
                            "-f", "s16le", "-ar", "24000", "-ac", "1", "-i", "pipe:0",
                            "-af", f"atempo={float(np.clip(tempo_boost, 0.85, 1.25)):.3f}",
                            "-f", "s16le", "-ar", "24000", "-ac", "1", "pipe:1",
                        ],
                        input=raw_p.tobytes(),
                        capture_output=True,
                        timeout=12,
                    )
                    if pr_t.returncode == 0 and len(pr_t.stdout) > 800:
                        raw_p = np.frombuffer(pr_t.stdout, dtype=np.int16).copy()
                return master_broadcast_pcm24k(raw_p, warmth=warmth_val)

            pcm = await loop.run_in_executor(None, _decode_and_master_uno)

        # 3. 100% Datacenter-Proof Google Neural Thai/Multilingual Speech (`translate.googleapis.com` — never blocked on RunPod!)
        if pcm.size < 800:
            def _synth_google_gtx_pcm() -> np.ndarray:
                import urllib.parse

                tl = (language or "th").split("-")[0].lower() or "th"
                # Split cleanly into <=160-char clauses so long product pitches synthesize completely
                words = re.split(r"(\s+|[,.;!?।]+)", clean_txt)
                clauses: list[str] = []
                cur = ""
                for tok in words:
                    if not tok:
                        continue
                    if len(cur) + len(tok) <= 160:
                        cur += tok
                    else:
                        if cur.strip():
                            clauses.append(cur.strip())
                        while len(tok) > 160:
                            clauses.append(tok[:160])
                            tok = tok[160:]
                        cur = tok
                if cur.strip():
                    clauses.append(cur.strip())

                pcm_parts: list[np.ndarray] = []
                for cl in clauses:
                    q = urllib.parse.quote(cl)
                    g_url = f"https://translate.googleapis.com/translate_tts?ie=UTF-8&client=gtx&tl={tl}&q={q}"
                    req_g = urllib.request.Request(
                        g_url,
                        headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Chrome/131.0.0.0 Safari/537.36"},
                    )
                    with urllib.request.urlopen(req_g, timeout=12) as gr:
                        g_mp3 = gr.read()
                    if len(g_mp3) > 256:
                        part = decode_compressed_audio_to_pcm24k(g_mp3)
                        if part.size > 200:
                            pcm_parts.append(part)
                            pcm_parts.append(np.zeros((720,), dtype=np.int16))  # 30ms natural clause breath

                if not pcm_parts:
                    return np.zeros((0,), dtype=np.int16)

                joined = np.concatenate(pcm_parts, axis=0)
                # Sculpt persona pitch & live seller cadence via FFmpeg asetrate + atempo
                vid_id = str(prof.get("id") or "")
                is_male = prof.get("gender") == "male"
                pitch_mul = 0.82 if is_male else 1.035
                tempo_mul = 1.08
                if "mintra" in vid_id:
                    pitch_mul, tempo_mul = 0.985, 1.05
                elif "nana" in vid_id:
                    pitch_mul, tempo_mul = 1.06, 1.13
                elif "luna" in vid_id:
                    pitch_mul, tempo_mul = 1.11, 1.09
                elif "fortune" in vid_id or "airin" in vid_id:
                    pitch_mul, tempo_mul = 0.965, 0.99
                elif "rome" in vid_id:
                    pitch_mul, tempo_mul = 0.84, 1.12

                if shutil.which("ffmpeg") and (abs(pitch_mul - 1.0) > 0.01 or abs(tempo_mul - 1.0) > 0.01):
                    comp_tempo = float(np.clip(tempo_mul / pitch_mul, 0.55, 1.95))
                    af_chain = f"asetrate=24000*{pitch_mul:.4f},aresample=24000,atempo={comp_tempo:.4f}"
                    pr = subprocess.run(
                        [
                            "ffmpeg", "-loglevel", "error",
                            "-f", "s16le", "-ar", "24000", "-ac", "1", "-i", "pipe:0",
                            "-af", af_chain,
                            "-f", "s16le", "-ar", "24000", "-ac", "1", "pipe:1",
                        ],
                        input=joined.tobytes(),
                        capture_output=True,
                        timeout=15,
                    )
                    if pr.returncode == 0 and len(pr.stdout) > 800:
                        joined = np.frombuffer(pr.stdout, dtype=np.int16).copy()

                return master_broadcast_pcm24k(joined, warmth=warmth_val)

            try:
                pcm = await loop.run_in_executor(None, _synth_google_gtx_pcm)
                if pcm.size >= 800:
                    engine_used = "google_neural_cloud_tts"
                    log.info("Synthesized datacenter-proof Thai Neural TTS (%s, %d samples)", voice_id, pcm.size)
            except Exception as exc:
                self.last_error = str(exc)[:180]
                log.error("Google GTX Neural TTS fallback error: %s", exc)

        if pcm.size < 800:
            raise RuntimeError(f"ไม่สามารถสังเคราะห์เสียงพูดได้ในขณะนี้ ({self.last_error or 'TTS empty'})")

        self.last_engine_used = engine_used
        if len(self._pcm_cache) >= self._max_cache:
            self._pcm_cache.popitem(last=False)
        self._pcm_cache[cache_key] = (pcm, engine_used)
        return pcm.copy()


# ============================================================================
# 4. Zero-Login Live Chat Radar (`@username` TikTok Live + Priority Buyer-Intent Queue)
# ============================================================================
@dataclasses.dataclass
class ChatEventItem:
    id: str
    priority: int  # 0 = Director Whisper, 1 = Buyer/Viewer Question, 2 = Order/Gift, 3 = Welcome
    user: str
    text: str
    source: str = "live_chat"
    created_at: float = dataclasses.field(default_factory=time.time)


def classify_chat_priority(text: str) -> int:
    t = (text or "").strip().lower()
    if not t:
        return 3
    order_kw = ("สั่งแล้ว", "กดแล้ว", "โอนแล้ว", "จัดแล้ว", "cf", "รับ 1", "รับ 2", "ปักแล้ว")
    if any(k in t for k in order_kw):
        return 2
    qa_kw = (
        "?",
        "ไหม",
        "มั้ย",
        "เท่าไหร่",
        "ราคา",
        "กี่บาท",
        "ส่งฟรี",
        "ค่าส่ง",
        "กี่วัน",
        "ปลายทาง",
        "แพ้ง่าย",
        "คนท้อง",
        "วิธีใช้",
        "กินยังไง",
        "ไซส์",
        "ขนาด",
        "โปร",
        "ลด",
        "แถม",
        "ของแท้",
        "อย",
        "เกิดวัน",
        "ราศี",
        "ดวง",
        "การเงิน",
        "ความรัก",
        "แนะนำ",
        "ยังไง",
        "อะไร",
        "ตัวไหน",
        "สีไหน",
    )
    if any(k in t for k in qa_kw) or len(t) >= 8:
        return 1
    return 3


class LiveChatRadar:
    """Manages priority viewer comments + optional zero-login TikTok `@username` Webcast listener."""

    def __init__(self, on_urgent_question: Any = None) -> None:
        self.tiktok_handle: str = ""
        self.radar_status: str = "idle"
        self.radar_error: str = ""
        self._queue: list[ChatEventItem] = []
        self._recent_log: deque[dict[str, Any]] = deque(maxlen=40)
        self._seen_sigs: deque[str] = deque(maxlen=80)
        self._tiktok_task: asyncio.Task[Any] | None = None
        self._tiktok_client: Any = None
        self._on_urgent_question = on_urgent_question

    def push_comment(self, user: str, text: str, source: str = "manual", force_priority: int | None = None) -> ChatEventItem | None:
        clean_user = re.sub(r"[^\wก-๙\s._-]", "", (user or "ลูกค้า").strip())[:22] or "ลูกค้า"
        clean_text = re.sub(r"\s+", " ", (text or "").strip())[:200]
        if not clean_text:
            return None

        sig = f"{clean_user.lower()}::{clean_text.lower()}"
        if source != "whisper" and sig in self._seen_sigs:
            return None
        self._seen_sigs.append(sig)

        prio = force_priority if force_priority is not None else classify_chat_priority(clean_text)
        item = ChatEventItem(
            id=f"msg_{int(time.time() * 1000) % 10_000_000}_{random.randint(10, 99)}",
            priority=prio,
            user=clean_user,
            text=clean_text,
            source=source,
        )
        self._queue.append(item)
        self._queue.sort(key=lambda x: (x.priority, x.created_at))
        if len(self._queue) > 30:
            self._queue = self._queue[:30]

        entry = {
            "id": item.id,
            "priority": item.priority,
            "user": item.user,
            "text": item.text,
            "source": item.source,
            "ts": int(item.created_at),
        }
        self._recent_log.append(entry)

        if prio in (0, 1) and self._on_urgent_question is not None:
            try:
                self._on_urgent_question(item)
            except Exception:
                pass
        return item

    def pop_next(self) -> ChatEventItem | None:
        if not self._queue:
            return None
        return self._queue.pop(0)

    def recent_messages(self) -> list[dict[str, Any]]:
        return list(self._recent_log)

    async def configure_tiktok_handle(self, handle: str) -> None:
        clean = (handle or "").strip().lstrip("@").split("/")[0].split("?")[0].strip()
        if clean == self.tiktok_handle:
            return
        await self.stop_tiktok()
        self.tiktok_handle = clean
        if not clean:
            self.radar_status = "idle"
            self.radar_error = ""
            return
        self._tiktok_task = asyncio.create_task(self._run_tiktok_listener(clean))

    async def _run_tiktok_listener(self, unique_id: str) -> None:
        self.radar_status = f"connecting:@{unique_id}"
        self.radar_error = ""
        try:
            from TikTokLive import TikTokLiveClient
            from TikTokLive.events import CommentEvent, ConnectEvent, DisconnectEvent, GiftEvent
        except Exception:
            self.radar_status = f"standby:@{unique_id} (โหมดรับแชตจำลอง/Webhook พร้อมทำงาน)"
            return

        try:
            client = TikTokLiveClient(unique_id=f"@{unique_id}")
            self._tiktok_client = client

            @client.on(ConnectEvent)
            async def _on_connect(_ev: Any) -> None:
                self.radar_status = f"connected:@{unique_id}"
                log.info("TikTok Live Radar connected to @%s", unique_id)

            @client.on(CommentEvent)
            async def _on_comment(ev: Any) -> None:
                nick = getattr(getattr(ev, "user", None), "nickname", None) or "ผู้ชม TikTok"
                comment = getattr(ev, "comment", "") or ""
                self.push_comment(str(nick), str(comment), source="tiktok_live")

            @client.on(GiftEvent)
            async def _on_gift(ev: Any) -> None:
                nick = getattr(getattr(ev, "user", None), "nickname", None) or "ผู้ชม TikTok"
                gname = getattr(getattr(ev, "gift", None), "name", "ของขวัญ")
                self.push_comment(str(nick), f"ส่งของขวัญ {gname} ให้กำลังใจ!", source="tiktok_gift", force_priority=2)

            @client.on(DisconnectEvent)
            async def _on_disc(_ev: Any) -> None:
                self.radar_status = f"offline:@{unique_id}"

            await client.start()
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            self.radar_status = f"waiting_live:@{unique_id}"
            self.radar_error = str(exc)[:120]
            log.info("TikTok @%s not currently live or rate-limited (%s)", unique_id, self.radar_error)

    async def stop_tiktok(self) -> None:
        if self._tiktok_client is not None:
            try:
                await self._tiktok_client.disconnect()
            except Exception:
                pass
            self._tiktok_client = None
        if self._tiktok_task is not None:
            self._tiktok_task.cancel()
            try:
                await self._tiktok_task
            except Exception:
                pass
            self._tiktok_task = None


# ============================================================================
# 5. Autonomous Sales & Persona Brain (LLM + Built-In Combinatorial Thai Live Host)
# ============================================================================
class AutonomousDirector:
    """
    Continuously directs the AI Live Host:
      - Speaks dynamic, non-repeating pitches / channel topics when chat is quiet
      - Immediately answers customer questions by name (`0.15s` nod reflex + spoken answer + PiP switch)
      - Enforces TikTok / อย. Safe-Speech Anti-Ban Guardrail on every spoken line!
    """

    def __init__(
        self,
        actor: Any,
        voice_synth: UnoVoiceSynthesizer,
        on_telemetry: Any = None,
    ) -> None:
        self.actor = actor
        self.voice_synth = voice_synth
        self.on_telemetry = on_telemetry
        self.radar = LiveChatRadar(on_urgent_question=lambda _it: self.actor.trigger_listening_nod(1.8))

        self.enabled: bool = True
        self.persona_mode: str = "seller"  # "seller" | "creator_coach" | "fortune_horoscope" | "tech_gadget"
        self.host_name: str = "น้องแพรว"
        self.channel_topic: str = "สกินแคร์ผิวกระจ่างใส สำหรับผิวแพ้ง่าย โปรส่งฟรีเฉพาะไลฟ์นี้"
        self.voice_id: str = "seller_sweet_plead"
        self.language: str = "th"
        self.safe_speech_enabled: bool = True
        self.uno_api_key: str = ""
        self.gemini_api_key: str = ""
        self.prefer_uno_cloud_clone: bool = True
        self.last_llm_engine: str = ""

        self.voice_epoch: int = 0
        self._config_ready: asyncio.Event = asyncio.Event()
        self._pitch_cycle_idx: int = 0
        self._last_time_callout_ts: float = 0.0
        self._task: asyncio.Task[Any] | None = None
        self._running: bool = False
        self.transcript_history: deque[dict[str, Any]] = deque(maxlen=30)

    def notify_config_ready(self) -> None:
        self._config_ready.set()

    def _voice_emotion_style(self) -> str:
        prof = self.voice_synth.resolve_voice_profile(self.voice_id, self.language)
        if prof.get("emotion_style"):
            return str(prof["emotion_style"])
        vid = self.voice_id.lower()
        if "nana" in vid or "rome" in vid:
            return "flash_urgent"
        if "luna" in vid or "praew" in vid:
            return "sweet_plead"
        if "mintra" in vid:
            return "beauty_viral"
        return "sweet_plead" if prof.get("gender") != "male" else "male_hype"

    def _particles(self) -> tuple[str, str]:
        prof = self.voice_synth.resolve_voice_profile(self.voice_id, self.language)
        emo = self._voice_emotion_style()
        if prof.get("gender") == "male":
            return ("ครับ", random.choice(["นะครับทุกคน!", "ด่วนเลยครับ!", "คุ้มมากครับผม"]))
        if emo == "sweet_plead":
            return ("ค่า", random.choice(["นะคะทุกคนขา~", "เลยน้า~", "อ้อนเลยนะคะ", "นะคะคนดี"]))
        if emo == "flash_urgent":
            return ("ค่า!", random.choice(["ด่วนเลยนะคะ!", "รีบกดรับสิทธิ์เลยค่า!", "นาทีทองจริงๆ ค่า!"]))
        if emo == "sassy_diva":
            return ("ค่าา!", random.choice(["บอกเลยว่าจึ้งมากแม่!", "รีบตำด่วนเลยค่าซิส!", "ของมันต้องมีนะคะ!"]))
        return ("ค่ะ", random.choice(["นะคะ", "เลยค่า", "น้า", "นะคะทุกคน"]))

    def _match_product_for_text(self, text: str) -> Any:
        prods = list(self.actor.products.values())
        if not prods:
            return None
        t = (text or "").lower()
        for p in prods:
            if p.name and any(tok and tok in t for tok in p.name.lower().split() if len(tok) >= 2):
                return p
            if f"#{p.slot_num}" in t or f"ตะกร้า {p.slot_num}" in t or f"เบอร์ {p.slot_num}" in t:
                return p
        active_id = self.actor.active_product_id
        if active_id and active_id in self.actor.products:
            return self.actor.products[active_id]
        return prods[0]

    def _generate_smart_live_line(
        self,
        task: str,
        prod: Any = None,
        viewer_user: str = "",
        viewer_question: str = "",
        angle_idx: int = 0,
        time_prefix: str = "",
    ) -> str:
        """
        24/7 Non-Repeating Live-Commerce Brain:
          1. Direct Google Gemini 2.5 Flash API when `GEMINI_API_KEY` is configured.
          2. Zero-Key Cloud Edge LLM Gateway (`POST {UNO_LIVE_ORIGIN}/api/internal/llm-script` -> Gemini Flash / Google Gemma 3 12B!).
          3. Optional OpenAI-compatible endpoint if `UNO_LLM_API_KEY` is set.
        """
        prof = self.voice_synth.resolve_voice_profile(self.voice_id, self.language)
        gender = str(prof.get("gender") or "female")
        emo_style = self._voice_emotion_style()
        pip_visible = self.actor.pip_layout != "hidden"
        recent_lines = [str(r.get("text") or "")[:120] for r in list(self.transcript_history)[-12:] if r.get("text")]

        prod_dict = None
        if prod is not None:
            prod_dict = {
                "slotNum": prod.slot_num,
                "name": prod.name,
                "salePrice": prod.sale_price,
                "normalPrice": prod.normal_price,
                "promoBadge": prod.promo_badge,
                "sellingPoints": list(prod.selling_points[:5]),
            }

        # 1. Direct Google Gemini Flash REST call if GEMINI_API_KEY is available locally/in pod env
        gem_key = (self.gemini_api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
        if gem_key:
            try:
                emo_map = {
                    "sweet_plead": "น้ำเสียงแม่ค้าสาวหวาน ออดอ้อนน่าเอ็นดู มีคำลงท้าย นะคะทุกคนขา / เลยน้า / อ้อนเลยนะคะ",
                    "flash_urgent": "น้ำเสียงแม่ค้าไลฟ์สดเร่งโปรโมชันนาทีทอง ตื่นเต้น กระฉับกระเฉง กระตุ้นให้รีบคว้าสิทธิ์ทันที",
                    "beauty_viral": "น้ำเสียงบิวตี้บล็อกเกอร์ป้ายยาอินเนอร์ฉ่ำ เล่าความประทับใจเหมือนเพื่อนสาวแนะนำของดี",
                    "queen_confident": "น้ำเสียงแม่ค้าตัวแม่มั่นใจ คมชัด น่าเชื่อถือ ปิดการขายเฉียบขาด",
                    "sassy_diva": "น้ำเสียงสายเอนเตอร์เทนจริตตัวแม่ สนุกสนาน ขี้เล่น มีมุกไวรัลหยุดนิ้วคนดู",
                    "male_hype": "น้ำเสียงหนุ่มนักขายพลังล้น ตื่นเต้น จริงใจ ชัดถ้อยชัดคำ ลงท้าย ครับ/นะครับ",
                }
                cta_rule = (
                    f"ชวนกดดูสินค้าตะกร้าเบอร์ {prod.slot_num}" if (pip_visible and prod)
                    else "ห้ามพูดคำว่า 'ป้ายตะกร้าซ้ายมือ' เด็ดขาด ให้ชวนลูกค้าพิมพ์คอมเมนต์ CF หรือกดสั่งรับโปรหน้าไลฟ์ได้เลย"
                )
                angles = [
                    "เปิดหัว 3 วิแรกดึงคนหยุดดูด้วยคำถามโดนใจ",
                    "ขยี้ปัญหาที่ลูกค้าเจอบ่อยแล้วเชื่อมเข้าจุดเด่นสินค้าแบบเห็นภาพ",
                    "บรรยายสัมผัสและความฟินตอนใช้จริงแบบมีอินเนอร์",
                    "เร่งโปรโมชันนาทีทอง คุ้มค่าเหมือนได้ฟรี",
                    "อ้อนขอกดหัวใจ กดติดตาม และชวนพิมพ์ทักทายในแชต",
                    "เล่าฟีดแบ็กลูกค้าเก่าที่กลับมาซื้อซ้ำด้วยความตื่นเต้น",
                    "เทียบความคุ้มค่า หารเฉลี่ยต่อวันแค่หลักสิบบาท",
                    "คลายข้อกังวลเรื่องความอ่อนโยนและความมั่นใจในการใช้งาน",
                    "ปล่อยมุกขายของน่ารักๆ เป็นกันเองไม่จำเจ",
                    "สรุปโปรเด็ดมัดใจสำหรับคนที่เพิ่งเลื่อนผ่านเข้ามา",
                ]
                chosen_angle = angles[angle_idx % len(angles)]
                hist_block = "\n".join(f"- {h}" for h in recent_lines[-8:]) if recent_lines else "(ยังไม่มี)"
                sys_inst = (
                    f"คุณคือ '{self.host_name}' นักไลฟ์สดขายของมืออาชีพ ({'ผู้ชาย' if gender == 'male' else 'ผู้หญิง'}) "
                    f"โหมด: {self.persona_mode} | หัวข้อช่อง: {self.channel_topic}\n"
                    f"สไตล์อินเนอร์เสียงพูด: {emo_map.get(emo_style, emo_map['sweet_plead'])}\n"
                    f"กติกาเหล็ก: พูดภาษาไทยธรรมชาติสำหรับออกเสียงจริง ความยาว 2 ประโยคกระชับ (ประมาณ 160-240 ตัวอักษร) "
                    f"ห้ามใช้หัวข้อย่อย ห้ามใส่อีโมจิ ห้ามใส่วงเล็บกำกับเสียง {cta_rule} "
                    f"ห้ามเคลมรักษาโรค/ขาวถาวร/เห็นผล100%/แอดไลน์ และห้ามพูดซ้ำประโยคหรือมุกเดิมในประวัติต่อไปนี้:\n{hist_block}"
                )
                if task == "chat_reply":
                    usr_msg = (
                        f"ผู้ชมในไลฟ์ชื่อ '@{viewer_user}' พิมพ์คอมเมนต์สดว่า: \"{viewer_question}\"\n"
                        f"ข้อมูลสินค้า: {json.dumps(prod_dict, ensure_ascii=False) if prod_dict else self.channel_topic}\n"
                        f"จงเรียกชื่อคุณ{viewer_user} แล้วตอบคำถามเฉพาะเจาะจงอย่างฉลาด อบอุ่น มีอินเนอร์แม่ค้า และปิดการขายเนียนๆ!"
                    )
                else:
                    usr_msg = (
                        f"{'เกริ่นเวลาสด: ' + time_prefix if time_prefix else ''}"
                        f"มุมการนำเสนอรอบนี้: {chosen_angle}\n"
                        f"ข้อมูลสินค้า: {json.dumps(prod_dict, ensure_ascii=False) if prod_dict else self.channel_topic}\n"
                        f"แต่งบทพูดไลฟ์สดรอบถัดไปให้สดใหม่ มีเสน่ห์ มีอินเนอร์แม่ค้าตัวจริง ไม่ซ้ำเดิม!"
                    )
                g_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={gem_key}"
                g_body = {
                    "systemInstruction": {"parts": [{"text": sys_inst}]},
                    "contents": [{"role": "user", "parts": [{"text": usr_msg}]}],
                    "generationConfig": {"temperature": 0.94, "maxOutputTokens": 180},
                }
                g_req = urllib.request.Request(
                    g_url,
                    data=json.dumps(g_body).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(g_req, timeout=6.0) as gr:
                    gj = json.loads(gr.read().decode("utf-8"))
                cand_txt = (
                    (((gj.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [{}])[0].get("text") or ""
                ).strip()
                cand_txt = re.sub(r"[\*\"#`]+", "", cand_txt).strip()
                if len(cand_txt) >= 24:
                    self.last_llm_engine = "gemini-2.5-flash"
                    return cand_txt
            except Exception as exc:
                log.warning("Direct Gemini Flash note: %s", exc)

        # 2. Zero-Key Cloud Edge LLM Gateway (`POST {UNO_LIVE_ORIGIN}/api/internal/llm-script` -> Gemini Flash / Google Gemma 3!)
        live_origin = (os.environ.get("UNO_LIVE_ORIGIN") or "https://live.unoaistudio.com").rstrip("/")
        worker_sec = (os.environ.get("UNO_WORKER_SECRET") or "").strip()
        if live_origin.startswith("http"):
            try:
                gw_payload = {
                    "task": task,
                    "personaMode": self.persona_mode,
                    "hostName": self.host_name,
                    "channelTopic": self.channel_topic,
                    "gender": gender,
                    "voiceEmotionStyle": emo_style,
                    "pipVisible": pip_visible,
                    "angleIndex": angle_idx,
                    "timePrefix": time_prefix,
                    "product": prod_dict,
                    "viewerUser": viewer_user,
                    "viewerQuestion": viewer_question,
                    "recentHistory": recent_lines[-10:],
                }
                gw_headers = {
                    "Content-Type": "application/json",
                    "User-Agent": "Mozilla/5.0 (compatible; UNO-Live-Director/6.0)",
                }
                if worker_sec:
                    gw_headers["X-Worker-Secret"] = worker_sec
                gw_req = urllib.request.Request(
                    f"{live_origin}/api/internal/llm-script",
                    data=json.dumps(gw_payload, ensure_ascii=False).encode("utf-8"),
                    headers=gw_headers,
                    method="POST",
                )
                with urllib.request.urlopen(gw_req, timeout=7.5) as gwr:
                    gw_res = json.loads(gwr.read().decode("utf-8"))
                if gw_res.get("ok") and gw_res.get("script"):
                    self.last_llm_engine = str(gw_res.get("engine") or "cloud_gemini_gemma")
                    return str(gw_res["script"]).strip()
            except Exception as exc:
                log.debug("Cloud LLM gateway fallback note: %s", exc)

        return ""

    def craft_chat_answer(self, item: ChatEventItem) -> tuple[str, str]:
        """Generates a crisp, personalized 1-2 sentence spoken Thai response + matched `product_id`."""
        p_end, p_soft = self._particles()
        prod = self._match_product_for_text(item.text)
        prod_id = prod.id if prod else ""

        if item.priority == 0 or item.source == "whisper":
            return f"ทุกคนขา ข่าวด่วนพิเศษจากหลังบ้านมาแล้ว{p_soft} {item.text} รีบคว้าสิทธิ์กันด่วนเลย{p_soft}", prod_id

        llm_out = self._generate_smart_live_line(
            task="chat_reply",
            prod=prod,
            viewer_user=item.user,
            viewer_question=item.text,
            angle_idx=self._pitch_cycle_idx,
        )
        if llm_out:
            return llm_out, prod_id

        q = item.text.lower()
        u_call = f"คุณ{item.user}"
        cta_phrase = (
            f"กดที่ตะกร้าเบอร์ {prod.slot_num} ได้เลย{p_soft}"
            if (self.actor.pip_layout != "hidden" and prod)
            else f"กดรับโปรหน้าไลฟ์หรือพิมพ์ CF ในแชตได้เลย{p_soft}"
        )

        if item.priority == 2:
            thanks_pool = [
                f"กรี๊ดด ขอบคุณมากเลย{p_end} {u_call}! รับออเดอร์เรียบร้อย เดี๋ยวทีมงานรีบแพ็กส่งด่วนให้ไวที่สุดเลย{p_soft}",
                f"ว้าว ขอบคุณ {u_call} มากๆ เลย{p_soft} น่ารักที่สุดเลย ใครยังไม่ได้รับโปรนี้รีบตามมาด่วนเลยน้า",
            ]
            return random.choice(thanks_pool), prod_id

        if self.persona_mode == "fortune_horoscope":
            horo_pool = [
                f"{u_call} ขา จากคำถามเรื่อง {item.text[:28]} ช่วงนี้เกณฑ์ผู้ใหญ่และโอกาสใหม่กำลังเปิดทางเลย{p_soft} ตั้งสติใจเย็นๆ แล้วข่าวดีเรื่องงานและการเงินจะขยับดีขึ้นชัดเจน{p_end}",
                f"เช็กพลังงานให้ {u_call} แล้ว{p_soft} สัปดาห์นี้ดวงการเจรจาโดดเด่นมาก อะไรที่ติดขัดกำลังจะมีคนยื่นมือมาช่วยคลี่คลาย สบายใจได้เลย{p_soft}",
            ]
            return random.choice(horo_pool), ""

        if self.persona_mode == "creator_coach":
            coach_pool = [
                f"คำถามของ {u_call} ดีมากเลย{p_soft} เรื่อง {item.text[:30]} หัวใจสำคัญคือเริ่มจากจุดเล็กๆ ที่ทำสม่ำเสมอได้ทุกวัน แล้วใช้ AI ช่วยทุ่นแรง จะโตไวและไม่เหนื่อยเลย{p_end}",
                f"ตอบ {u_call} เลย{p_soft} แนะนำโฟกัสที่ความชัดเจนของกลุ่มเป้าหมายก่อน พอคนดูรู้ว่าเราช่วยแก้ปัญหาอะไร ยอดติดตามจะพุ่งแบบยั่งยืนเลย{p_end}",
            ]
            return random.choice(coach_pool), ""

        if prod:
            pts_txt = prod.selling_points[0] if prod.selling_points else "คัดเกรดพรีเมียมใช้งานคุ้มค่ามากๆ"
            sale_txt = f"เหลือเพียง {prod.sale_price} บาท" if prod.sale_price else "ราคาโปรพิเศษหน้าไลฟ์"
            norm_txt = f"จากปกติ {prod.normal_price} บาท " if prod.normal_price else ""

            if any(k in q for k in ("ราคา", "เท่าไหร่", "กี่บาท", "โปร", "ลด")):
                return f"{u_call} ขา สำหรับ {prod.name} วันนี้จัดโปรนาทีทอง {norm_txt}{sale_txt} พร้อม {prod.promo_badge} {cta_phrase}", prod_id
            if any(k in q for k in ("แพ้ง่าย", "อ่อนโยน", "ปลอดภัย", "คนท้อง", "อย")):
                return f"ตอบ {u_call} เลย{p_soft} ตัว {prod.name} เน้นดูแลแบบอ่อนโยน {pts_txt} ลองเทสต์ท้องแขนก่อนใช้จริงเพื่อความมั่นใจได้เลย{p_soft}", prod_id
            if any(k in q for k in ("ส่ง", "กี่วัน", "ปลายทาง", "โอน")):
                return f"{u_call} ขา รายการ {prod.name} รอบนี้มีสิทธิ์ {prod.promo_badge} จัดส่งไวทุกวัน {cta_phrase}", prod_id
            return f"สวัสดี{p_end} {u_call}! ตัว {prod.name} จุดเด่นคือ {pts_txt} วันนี้ {sale_txt} {cta_phrase}", prod_id

        return f"สวัสดี{p_end} {u_call} ดีใจที่แวะมาคุยกัน{p_soft} อยากรู้รายละเอียดตรงไหนของ {self.channel_topic[:36]} พิมพ์ถามมาได้ตลอดเลย{p_soft}", ""

    def craft_next_autopitch(self) -> tuple[str, str]:
        """Generates a fresh, non-repeating 24/7 Live-Seller pitch via Gemini Flash / Gemma 3 LLM + Anti-Ban clock."""
        p_end, p_soft = self._particles()
        idx = self._pitch_cycle_idx
        self._pitch_cycle_idx += 1

        prods = [self.actor.products[pid] for pid in self.actor.product_order if pid in self.actor.products]
        active_prod = prods[(idx // 2) % len(prods)] if (prods and self.persona_mode in ("seller", "tech_gadget")) else None
        prod_id = active_prod.id if active_prod else ""

        now_ts = time.time()
        time_prefix = ""
        if idx > 0 and (now_ts - self._last_time_callout_ts > 165.0):
            self._last_time_callout_ts = now_ts
            bkk = time.gmtime(now_ts + 7 * 3600)
            time_prefix = f"ต้อนรับทุกคนที่เพิ่งเลื่อนมาเจอกันตอน {bkk.tm_hour} นาฬิกา {bkk.tm_min} นาที{p_soft} "

        # Always try the 24/7 Smart LLM Brain first for infinite non-repeating live-seller energy!
        llm_pitch = self._generate_smart_live_line(
            task="autopitch",
            prod=active_prod,
            angle_idx=idx,
            time_prefix=time_prefix,
        )
        if llm_pitch:
            return llm_pitch, prod_id

        if idx == 0:
            return (
                f"สวัสดี{p_end}ทุกคนขา! มาเจอกันสดๆ กับ {self.host_name} วันนี้มีโปรเด็ดเฉพาะในไลฟ์นี้มาฝาก ใครเข้ามาแล้วพิมพ์ทักทายกันได้เลย{p_soft}",
                prod_id,
            )

        if active_prod:
            pts = active_prod.selling_points or ["เนื้อสัมผัสบางเบาซึมไว ใช้แล้วประทับใจตั้งแต่ครั้งแรก", "คัดเกรดพรีเมียมคุ้มค่าเกินราคามากๆ"]
            pt_pick = pts[idx % len(pts)]
            sale_str = f"เหลือเพียง {active_prod.sale_price} บาท" if active_prod.sale_price else "ราคาโปรพิเศษเฉพาะไลฟ์นี้"
            norm_str = f"จากปกติ {active_prod.normal_price} บาท " if active_prod.normal_price else ""
            cta_str = (
                f"กดดูที่ตะกร้าเบอร์ {active_prod.slot_num} ได้เลย{p_end}"
                if self.actor.pip_layout != "hidden"
                else f"รีบกดรับสิทธิ์หน้าไลฟ์หรือพิมพ์ CF มาในแชตด่วนเลย{p_soft}"
            )
            return (
                f"{time_prefix}ทุกคนขา ใครเลื่อนมาเจอไลฟ์นี้ห้ามพลาด {active_prod.name} เด็ดขาดเลย{p_soft} "
                f"ตัวนี้เด็ดตรงที่ {pt_pick} วันนี้จัดโปรไฟลุก {norm_str}{sale_str} พร้อม {active_prod.promo_badge} {cta_str}",
                prod_id,
            )

        return (
            f"{time_prefix}อยู่เป็นเพื่อนกันสดๆ กับ {self.host_name} {p_soft} วันนี้จัดเต็มเรื่อง {self.channel_topic} ใครสงสัยตรงไหนพิมพ์คอมเมนต์ถามขึ้นมาได้เลย เดี๋ยวตอบสดให้ทุกคำถามเลย{p_end}",
            "",
        )

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._director_loop())

    async def stop(self) -> None:
        self._running = False
        await self.radar.stop_tiktok()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except Exception:
                pass
            self._task = None

    async def speak_now(
        self,
        raw_text: str,
        product_id: str = "",
        chat_banner: dict[str, str] | None = None,
        priority_front: bool = False,
        prefer_cloud: bool = True,
    ) -> dict[str, Any]:
        safe_txt, was_filtered = sanitize_live_speech(raw_text, enabled=self.safe_speech_enabled)
        if not safe_txt:
            return {"ok": False}

        epoch_snap = self.voice_epoch
        vid_snap = self.voice_id
        prof = self.voice_synth.resolve_voice_profile(vid_snap, language=self.language)
        will_use_uno = bool(
            prefer_cloud
            and self.prefer_uno_cloud_clone
            and discover_local_uno_api_key(self.uno_api_key)
            and self.voice_synth.is_uno_studio_voice(vid_snap, prof)
        )
        if self.on_telemetry is not None and will_use_uno:
            try:
                await self.on_telemetry(
                    {
                        "type": "voice_synthesizing",
                        "voiceId": vid_snap,
                        "voiceName": prof.get("name_th") or vid_snap,
                        "isUnoClone": True,
                        "text": safe_txt,
                    }
                )
            except Exception:
                pass

        pcm = await self.voice_synth.synthesize_pcm24k(
            safe_txt,
            voice_id=vid_snap,
            language=self.language,
            uno_api_key=self.uno_api_key,
            prefer_uno_cloud_clone=prefer_cloud and self.prefer_uno_cloud_clone,
        )
        engine_used = self.voice_synth.last_engine_used

        # If user changed voice mid-synthesis, discard stale audio from old voice!
        if epoch_snap != self.voice_epoch and not priority_front:
            return {"ok": False, "staleVoice": True}

        utt_id = f"utt_{int(time.time() * 1000) % 10_000_000}"
        self.actor.prepare_and_enqueue_speech(
            utterance_id=utt_id,
            spoken_text=safe_txt,
            pcm_24k_i16=pcm,
            product_id=product_id,
            chat_banner=chat_banner,
            priority_front=priority_front,
        )
        rec = {
            "id": utt_id,
            "text": safe_txt,
            "filtered": was_filtered,
            "productId": product_id,
            "chatBanner": chat_banner,
            "voiceId": vid_snap,
            "voiceEngineUsed": engine_used,
            "ts": int(time.time()),
        }
        self.transcript_history.append(rec)
        if self.on_telemetry is not None:
            try:
                await self.on_telemetry({"type": "director_queued", **rec})
            except Exception:
                pass
        return {"ok": True, **rec}

    async def _director_loop(self) -> None:
        # Wait for the browser's initial config message (so user's chosen U-NO voiceId is set before Utterance #0!)
        try:
            await asyncio.wait_for(self._config_ready.wait(), timeout=2.5)
        except asyncio.TimeoutError:
            pass
        await asyncio.sleep(0.15)
        while self._running:
            try:
                if not self.enabled:
                    await asyncio.sleep(0.35)
                    continue

                # 1. Check Priority Live Chat / Director Whisper Queue IMMEDIATELY!
                chat_item = self.radar.pop_next()
                if chat_item is not None and chat_item.priority <= 2:
                    self.actor.trigger_listening_nod(3.8)
                    reply_txt, prod_id = self.craft_chat_answer(chat_item)
                    banner = (
                        {"user": "สั่งการหลังบ้าน", "question": chat_item.text}
                        if chat_item.priority == 0
                        else {"user": chat_item.user, "question": chat_item.text}
                    )
                    await self.speak_now(
                        reply_txt,
                        product_id=prod_id,
                        chat_banner=banner,
                        priority_front=True,
                        prefer_cloud=True,
                    )
                    await asyncio.sleep(0.2)
                    continue

                # 2. Keep Auto-Pitch lookahead buffer at 3 utterances so next U-NO Studio line synthesizes seamlessly while current line plays!
                if self.actor.queued_utterance_count() < 3:
                    if chat_item is not None:
                        reply_txt, prod_id = self.craft_chat_answer(chat_item)
                        banner = {"user": chat_item.user, "question": chat_item.text}
                    else:
                        reply_txt, prod_id = self.craft_next_autopitch()
                        banner = None
                    await self.speak_now(
                        reply_txt,
                        product_id=prod_id,
                        chat_banner=banner,
                        priority_front=False,
                        prefer_cloud=True,
                    )
                    await asyncio.sleep(0.35)
                else:
                    await asyncio.sleep(0.25)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                log.warning("AutonomousDirector loop error: %s", exc)
                await asyncio.sleep(1.0)
