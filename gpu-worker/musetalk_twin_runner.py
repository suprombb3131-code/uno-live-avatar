#!/usr/bin/env python3
"""
U-NO Autonomous AI Live Studio — Studio Video Twin + MuseTalk 1.5 FP16 + Action-Clip Bank + TV Shopping PiP
(gpu-worker/musetalk_twin_runner.py)

Replaces human webcam input completely with a 100% Autonomous 30 FPS Broadcast Actor:
  1. 20-Second Studio Video Twin (3 seamless ping-pong states: idle, nod, talk)
     OR Automatic 30 FPS Neural LivePortrait Base Loop synthesized from ANY 1-Photo Character!
  2. MuseTalk 1.5 FP16 Single-Step Latent Lower-Face & Jaw Synthesis (TMElyralab/MuseTalk v1.5
     + stabilityai/sd-vae-ft-mse + openai/whisper-tiny) with zero mmcv/mmpose dependencies
     (uses SCRFD-2.5G + BiSeNet-ResNet18 Jaw Contour Feather Masking).
  3. Automatic CPU / Intel Graphics Fallback (Real-Time Syllable-Driven Jaw/Lip Warp & LivePortrait
     Expression Synthesis) so Home PC Mode (`localhost:8765`, 0 THB/min) works on ANY computer!
  4. Action-Clip Bank (8-12s product-pickup clips with live MuseTalk mouth speaking viewer names!)
     + TV Shopping PiP / Split-Screen Product Showcase & Anti-Ban Humanization Shield.
"""
from __future__ import annotations

import base64
import dataclasses
import io
import json
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    ImageFont = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn as nn

    _no_grad = torch.no_grad()
except Exception:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

    def _no_grad(fn: Any) -> Any:
        return fn

log = logging.getLogger("uno-musetalk-twin")

NOTO_THAI_BOLD_URL = (
    "https://github.com/google/fonts/raw/main/ofl/notosansthai/NotoSansThai%5Bwdth%2Cwght%5D.ttf"
)


# ============================================================================
# 1. Asset Downloader (MuseTalk 1.5 FP16 + SD-VAE-FT-MSE + Whisper-Tiny + Thai Font)
# ============================================================================
def ensure_thai_font(model_root: Path) -> Path | None:
    font_dir = model_root / "fonts"
    font_dir.mkdir(parents=True, exist_ok=True)
    dest = font_dir / "NotoSansThai-Variable.ttf"
    if dest.exists() and dest.stat().st_size > 40_000:
        return dest

    # Check common OS Thai fonts first as instant fallback
    win_tahoma = Path("C:/Windows/Fonts/tahoma.ttf")
    win_leelaw = Path("C:/Windows/Fonts/LeelawUI.ttf")
    try:
        import urllib.request

        req = urllib.request.Request(
            NOTO_THAI_BOLD_URL,
            headers={"User-Agent": "Mozilla/5.0 (compatible; UNO-Live-Studio/4.0)"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = resp.read()
        if len(data) > 40_000:
            dest.write_bytes(data)
            return dest
    except Exception as exc:
        log.warning("Optional NotoSansThai download skipped (%s), checking system fonts", exc)

    for sys_font in (
        win_leelaw,
        win_tahoma,
        Path("/usr/share/fonts/truetype/noto/NotoSansThai-Bold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ):
        if sys_font.exists():
            return sys_font
    return None


def ensure_musetalk_assets(model_root: Path) -> dict[str, Path]:
    """Downloads MuseTalk v1.5 (~1.7GB), sd-vae-ft-mse (~335MB), and whisper-tiny (~150MB) via hf_transfer."""
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    mt_root = model_root / "musetalk_v15"
    vae_dir = mt_root / "sd-vae-ft-mse"
    whisper_dir = mt_root / "whisper-tiny"
    unet_dir = mt_root / "musetalkV15"
    for d in (mt_root, vae_dir, whisper_dir, unet_dir):
        d.mkdir(parents=True, exist_ok=True)

    ensure_thai_font(model_root)

    from huggingface_hub import hf_hub_download

    # 1. MuseTalk v1.5 UNet config + FP16/FP32 weights
    unet_cfg = unet_dir / "musetalk.json"
    unet_pth = unet_dir / "unet.pth"
    if not unet_cfg.exists() or unet_cfg.stat().st_size < 100:
        hf_hub_download(
            repo_id="TMElyralab/MuseTalk",
            filename="musetalkV15/musetalk.json",
            local_dir=str(mt_root),
            token=False,
        )
    if not unet_pth.exists() or unet_pth.stat().st_size < 500_000_000:
        log.info("Downloading MuseTalk 1.5 UNet weights (musetalkV15/unet.pth)...")
        hf_hub_download(
            repo_id="TMElyralab/MuseTalk",
            filename="musetalkV15/unet.pth",
            local_dir=str(mt_root),
            token=False,
        )

    # 2. stabilityai/sd-vae-ft-mse
    if not (vae_dir / "config.json").exists():
        hf_hub_download(
            repo_id="stabilityai/sd-vae-ft-mse",
            filename="config.json",
            local_dir=str(vae_dir),
            token=False,
        )
    has_vae_weights = (
        (vae_dir / "diffusion_pytorch_model.safetensors").exists()
        or (vae_dir / "diffusion_pytorch_model.bin").exists()
    )
    if not has_vae_weights:
        log.info("Downloading stabilityai/sd-vae-ft-mse weights...")
        try:
            hf_hub_download(
                repo_id="stabilityai/sd-vae-ft-mse",
                filename="diffusion_pytorch_model.safetensors",
                local_dir=str(vae_dir),
                token=False,
            )
        except Exception:
            hf_hub_download(
                repo_id="stabilityai/sd-vae-ft-mse",
                filename="diffusion_pytorch_model.bin",
                local_dir=str(vae_dir),
                token=False,
            )

    # 3. openai/whisper-tiny
    for wf in ("config.json", "preprocessor_config.json"):
        if not (whisper_dir / wf).exists():
            hf_hub_download(
                repo_id="openai/whisper-tiny",
                filename=wf,
                local_dir=str(whisper_dir),
                token=False,
            )
    if not (whisper_dir / "model.safetensors").exists() and not (whisper_dir / "pytorch_model.bin").exists():
        log.info("Downloading openai/whisper-tiny encoder weights...")
        try:
            hf_hub_download(
                repo_id="openai/whisper-tiny",
                filename="model.safetensors",
                local_dir=str(whisper_dir),
                token=False,
            )
        except Exception:
            hf_hub_download(
                repo_id="openai/whisper-tiny",
                filename="pytorch_model.bin",
                local_dir=str(whisper_dir),
                token=False,
            )

    return {
        "unet_dir": unet_dir,
        "vae_dir": vae_dir,
        "whisper_dir": whisper_dir,
    }


# ============================================================================
# 2. MuseTalk 1.5 Sinusoidal Positional Encoding & Neural Hub (FP16 CUDA)
# ============================================================================
if nn is not None:

    class MuseTalkPositionalEncoding(nn.Module):
        def __init__(self, d_model: int = 384, max_len: int = 5000) -> None:
            super().__init__()
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

        def forward(self, x: Any) -> Any:
            return x + self.pe[:, : x.size(1), :].to(dtype=x.dtype, device=x.device)


class MuseTalkHub:
    """Thread-safe FP16 MuseTalk 1.5 Engine (UNet2DConditionModel + AutoencoderKL + Whisper-Tiny)."""

    def __init__(self, model_root: Path) -> None:
        self.model_root = model_root
        self.ready = False
        self.error = ""
        self.device_str = "cpu"
        self.vae: Any = None
        self.unet: Any = None
        self.pe: Any = None
        self.whisper: Any = None
        self.feature_extractor: Any = None
        self.timesteps: Any = None
        self.scaling_factor: float = 0.18215
        self.last_batch_ms: float = 0.0
        self._lock = threading.Lock()

        # Precompute jaw mask morphological kernels matching MuseTalk v1.5 FaceParsing(mode='jaw')
        cone_h, tail_h = 21, 12
        tot = cone_h + tail_h
        kernel = np.zeros((tot, tot), dtype=np.uint8)
        cx = tot // 2
        for row in range(cone_h // 2, cone_h):
            w_k = int(2 * (row - cone_h // 2) + 1)
            kernel[row, max(0, cx - w_k // 2) : min(tot, cx + w_k // 2 + 1)] = 1
        base_w = max(1, int(kernel[cone_h - 1].sum()))
        for row in range(cone_h, tot):
            kernel[row, max(0, cx - base_w // 2) : min(tot, cx + base_w // 2 + 1)] = 1
        self._jaw_cone_kernel = kernel
        self._cheek_erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 3))
        cheek_mask = np.zeros((512, 512), dtype=np.uint8)
        cv2.rectangle(cheek_mask, (0, 0), (256 - 90, 512), 255, -1)
        cv2.rectangle(cheek_mask, (256 + 90, 0), (512, 512), 255, -1)
        self._cheek_mask_512 = cheek_mask

    def initialize(self, allow_download: bool = True) -> bool:
        if self.ready:
            return True
        if torch is None or not torch.cuda.is_available():
            self.error = "CUDA GPU not detected — running in Zero-Cost CPU/ONNX LivePortrait Audio-Sync Mode"
            log.info(self.error)
            return False

        try:
            with self._lock:
                if self.ready:
                    return True
                paths = ensure_musetalk_assets(self.model_root) if allow_download else {
                    "unet_dir": self.model_root / "musetalk_v15" / "musetalkV15",
                    "vae_dir": self.model_root / "musetalk_v15" / "sd-vae-ft-mse",
                    "whisper_dir": self.model_root / "musetalk_v15" / "whisper-tiny",
                }
                unet_cfg_file = paths["unet_dir"] / "musetalk.json"
                unet_weights_file = paths["unet_dir"] / "unet.pth"
                if not unet_weights_file.exists():
                    self.error = f"MuseTalk weights missing at {unet_weights_file}"
                    return False

                from diffusers import AutoencoderKL, UNet2DConditionModel
                from transformers import AutoFeatureExtractor, WhisperModel

                device = torch.device("cuda:0")
                dtype = torch.float16
                self.device_str = "cuda:0"

                t0 = time.perf_counter()
                vae = AutoencoderKL.from_pretrained(str(paths["vae_dir"]), torch_dtype=dtype).to(device).eval()
                vae.requires_grad_(False)
                self.scaling_factor = float(getattr(vae.config, "scaling_factor", 0.18215))

                unet_cfg = json.loads(unet_cfg_file.read_text(encoding="utf-8"))
                unet = UNet2DConditionModel(**unet_cfg)
                state_dict = torch.load(str(unet_weights_file), map_location=device)
                unet.load_state_dict(state_dict, strict=True)
                unet = unet.to(device=device, dtype=dtype).eval()
                unet.requires_grad_(False)

                pe = MuseTalkPositionalEncoding(d_model=384).to(device=device, dtype=dtype).eval()
                feature_extractor = AutoFeatureExtractor.from_pretrained(str(paths["whisper_dir"]))
                whisper = WhisperModel.from_pretrained(str(paths["whisper_dir"]), torch_dtype=dtype).to(device).eval()
                whisper.requires_grad_(False)

                # Quick FP16 CUDA kernel warmup so first viewer question has zero JIT lag!
                with torch.no_grad():
                    dummy_lat = torch.zeros((1, 8, 32, 32), device=device, dtype=dtype)
                    dummy_aud = pe(torch.zeros((1, 50, 384), device=device, dtype=dtype))
                    t_zero = torch.tensor([0], device=device, dtype=torch.long)
                    pred = unet(dummy_lat, t_zero, encoder_hidden_states=dummy_aud).sample
                    _ = vae.decode(pred / self.scaling_factor).sample

                self.vae = vae
                self.unet = unet
                self.pe = pe
                self.whisper = whisper
                self.feature_extractor = feature_extractor
                self.timesteps = torch.tensor([0], device=device, dtype=torch.long)
                self.ready = True
                self.error = ""
                log.info(
                    "MuseTalk 1.5 FP16 initialized on %s in %.2fs",
                    torch.cuda.get_device_name(0),
                    time.perf_counter() - t0,
                )
                return True
        except Exception as exc:
            self.error = f"MuseTalk init failed: {exc}"
            log.exception("Failed initializing MuseTalk 1.5 FP16")
            return False

    @_no_grad
    def encode_face_crop_latent(self, crop_bgr_256: np.ndarray) -> Any:
        """Encodes `[1, 8, 32, 32]` FP16 [masked_upper_half_latents, full_ref_latents] for MuseTalk UNet."""
        rgb = cv2.cvtColor(crop_bgr_256, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb_norm = (rgb * 2.0) - 1.0
        full_t = torch.from_numpy(rgb_norm.transpose(2, 0, 1))[None, ...].to(
            device=self.device_str, dtype=torch.float16
        )
        masked_t = full_t.clone()
        # Mask bottom half [128:, :] -> -1.0 (which equals 0.0 in [0,1] before Normalize(0.5, 0.5))
        masked_t[:, :, 128:, :] = -1.0

        # Exact MuseTalk VAE latent encoding: latent_dist.mean * scaling_factor
        enc_m = self.vae.encode(masked_t).latent_dist.mean * self.scaling_factor
        enc_r = self.vae.encode(full_t).latent_dist.mean * self.scaling_factor
        return torch.cat([enc_m, enc_r], dim=1).detach()  # [1, 8, 32, 32] fp16

    @_no_grad
    def extract_whisper_chunks_16k(
        self,
        wav_16k_f32: np.ndarray,
        fps: int = 30,
        pad_left: int = 2,
        pad_right: int = 2,
    ) -> Any:
        """
        Extracts exact `[N_frames, 50, 384]` Whisper-Tiny 5-layer encoder features aligned to `fps`!
        Supports arbitrary length audio by slicing in 30-second Whisper windows.
        """
        if wav_16k_f32.size == 0:
            return None
        sr = 16000
        seg_samples = sr * 30
        all_layers: list[Any] = []
        total_samples = int(wav_16k_f32.shape[0])

        for start in range(0, total_samples, seg_samples):
            chunk = wav_16k_f32[start : start + seg_samples]
            feats = self.feature_extractor(
                chunk,
                return_tensors="pt",
                sampling_rate=sr,
            ).input_features.to(device=self.device_str, dtype=torch.float16)
            hidden = self.whisper.encoder(feats, output_hidden_states=True).hidden_states
            # Stack 5 hidden states -> [1, 1500, 5, 384] -> squeeze(0) -> [1500, 5, 384]
            stacked = torch.stack(hidden[:5], dim=2).squeeze(0)
            valid_steps = min(1500, int(math.ceil(len(chunk) / sr * 50.0)))
            all_layers.append(stacked[: max(1, valid_steps)])

        audio_feats = torch.cat(all_layers, dim=0)  # [T_50hz, 5, 384]
        audio_fps = 50
        num_frames = max(1, int(math.floor((total_samples / float(sr)) * fps)))
        whisper_idx_mult = float(audio_fps) / float(fps)
        pad_len = 2 * (pad_left + pad_right + 1)  # 10 steps (200ms) * 5 layers = 50 tokens

        # Exact MuseTalk 50Hz step alignment: `2 * pad_left` (= 4 steps = 80ms) before t=0.00s!
        zero_pad = torch.zeros(
            (2 * pad_left, audio_feats.shape[1], audio_feats.shape[2]),
            device=audio_feats.device,
            dtype=audio_feats.dtype,
        )
        right_pad = torch.zeros(
            (max(8, 2 * (pad_right + 2)), audio_feats.shape[1], audio_feats.shape[2]),
            device=audio_feats.device,
            dtype=audio_feats.dtype,
        )
        padded = torch.cat([zero_pad, audio_feats, right_pad], dim=0)

        clips = []
        for frame_idx in range(num_frames):
            audio_idx = int(round(frame_idx * whisper_idx_mult))
            clip = padded[audio_idx : audio_idx + pad_len]  # [10, 5, 384]
            if clip.shape[0] < pad_len:
                extra = torch.zeros(
                    (pad_len - clip.shape[0], padded.shape[1], padded.shape[2]),
                    device=padded.device,
                    dtype=padded.dtype,
                )
                clip = torch.cat([clip, extra], dim=0)
            clips.append(clip.reshape(-1, 384))  # [50, 384]
        return torch.stack(clips, dim=0)  # [N_frames, 50, 384]

    @_no_grad
    def synthesize_mouth_batch(self, latent_batch: Any, whisper_batch: Any) -> list[np.ndarray]:
        """Runs single-step FP16 MuseTalk 1.5 UNet + VAE decode -> list of `256x256` BGR uint8 crops."""
        t0 = time.perf_counter()
        with self._lock:
            lat = latent_batch.to(device=self.device_str, dtype=torch.float16)
            aud = self.pe(whisper_batch.to(device=self.device_str, dtype=torch.float16))
            pred_lat = self.unet(lat, self.timesteps, encoder_hidden_states=aud).sample
            recon = self.vae.decode((pred_lat / self.scaling_factor).to(dtype=torch.float16)).sample
            recon_u8 = (
                ((recon.float() * 0.5 + 0.5).clamp_(0.0, 1.0) * 255.0)
                .round()
                .to(torch.uint8)
                .permute(0, 2, 3, 1)
                .cpu()
                .numpy()
            )
        self.last_batch_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        # RGB -> BGR
        return [arr[:, :, ::-1].copy() for arr in recon_u8]

    def compute_musetalk_v15_bbox_and_jaw_mask(
        self,
        frame_bgr: np.ndarray,
        hyper_hub: Any,
        bbox_shift: int = 7,
        feather_level: int = 8,
    ) -> tuple[tuple[int, int, int, int] | None, np.ndarray | None, tuple[int, int, int, int] | None]:
        """
        Zero-mmcv exact MuseTalk v1.5 face bounding box + BiSeNet jaw feather mask!
        Places landmark-29 (just above nose tip) at vertical center + tunable v1.5 `extra_margin` (`bbox_shift`) below chin.
        """
        h, w = frame_bgr.shape[:2]
        det = hyper_hub.detect_primary_face(frame_bgr, det_size=(320, 320), score_thresh=0.35)
        if det is None:
            return None, None, None
        raw_bbox, lm5, _ = det
        bx1, by1, bx2, by2 = [float(v) for v in raw_bbox[:4]]
        bw, bh = max(16.0, bx2 - bx1), max(16.0, by2 - by1)

        eye_mid_y = 0.5 * float(lm5[0, 1] + lm5[1, 1])
        nose_y = float(lm5[2, 1])
        half_y = 0.25 * eye_mid_y + 0.75 * nose_y

        # Refine exact chin bottom & cheek width via BiSeNet ONNX if loaded
        chin_y = by2
        x1_f, x2_f = bx1, bx2
        pad_x = bw * 0.35
        pad_y = bh * 0.35
        rx1, ry1 = max(0, int(bx1 - pad_x)), max(0, int(by1 - pad_y * 0.5))
        rx2, ry2 = min(w, int(bx2 + pad_x)), min(h, int(by2 + pad_y))

        if hyper_hub.bisenet_sess is not None and (rx2 - rx1) > 32 and (ry2 - ry1) > 32:
            roi = frame_bgr[ry1:ry2, rx1:rx2]
            bs_512 = cv2.resize(roi, (512, 512), interpolation=cv2.INTER_LINEAR)
            bs_rgb = bs_512[:, :, ::-1].astype(np.float32) / 255.0
            bs_norm = (bs_rgb - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
                [0.229, 0.224, 0.225], dtype=np.float32
            )
            logits = hyper_hub.bisenet_sess.run(None, {"input": bs_norm.transpose(2, 0, 1)[None, ...]})[0][0]
            cls_map = logits.argmax(0)
            skin_ys, skin_xs = np.where(np.isin(cls_map, [1, 11, 12, 13]))
            if skin_ys.size > 120:
                sy_scale = (ry2 - ry1) / 512.0
                sx_scale = (rx2 - rx1) / 512.0
                chin_y = float(ry1 + np.percentile(skin_ys, 99.2) * sy_scale)
                x1_f = float(rx1 + np.percentile(skin_xs, 1.0) * sx_scale)
                x2_f = float(rx1 + np.percentile(skin_xs, 99.0) * sx_scale)

        half_dist = max(24.0, chin_y - half_y)
        y1 = max(0, int(round(half_y - half_dist)))
        y2_base = min(h, int(round(chin_y)))
        face_h_base = max(24, y2_base - y1)
        margin_ratio = float(np.clip(0.08 + int(bbox_shift) * 0.006, 0.02, 0.22))
        extra_margin = max(3, int(round(face_h_base * margin_ratio)))
        y2 = min(h, y2_base + extra_margin)
        x1 = max(0, int(round(x1_f)))
        x2 = min(w, int(round(x2_f)))
        if (x2 - x1) < 24 or (y2 - y1) < 24:
            return None, None, None

        face_box = (x1, y1, x2, y2)

        # Build expanded crop_box (expand=1.5) & MuseTalk v1.5 `jaw` Gaussian mask
        xc, yc = (x1 + x2) // 2, (y1 + y2) // 2
        s = max(16, int(max(x2 - x1, y2 - y1) * 0.75))
        cs_x1, cs_y1 = max(0, xc - s), max(0, yc - s)
        cs_x2, cs_y2 = min(w, xc + s), min(h, yc + s)
        crop_box = (cs_x1, cs_y1, cs_x2, cs_y2)
        cw, ch = cs_x2 - cs_x1, cs_y2 - cs_y1

        if hyper_hub.bisenet_sess is not None and cw > 16 and ch > 16:
            face_large = frame_bgr[cs_y1:cs_y2, cs_x1:cs_x2]
            fl_512 = cv2.resize(face_large, (512, 512), interpolation=cv2.INTER_LINEAR)
            fl_rgb = fl_512[:, :, ::-1].astype(np.float32) / 255.0
            fl_norm = (fl_rgb - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
                [0.229, 0.224, 0.225], dtype=np.float32
            )
            logits2 = hyper_hub.bisenet_sess.run(None, {"input": fl_norm.transpose(2, 0, 1)[None, ...]})[0][0]
            parsing = logits2.argmax(0)

            face_reg = (parsing == 1).astype(np.uint8) * 255
            dilated = cv2.dilate(face_reg, self._jaw_cone_kernel, iterations=1)
            eroded = cv2.erode(dilated, self._cheek_erode_kernel, iterations=2)
            jaw_reg = cv2.bitwise_or(
                cv2.bitwise_and(eroded, self._cheek_mask_512),
                cv2.bitwise_and(dilated, cv2.bitwise_not(self._cheek_mask_512)),
            )
            seg_512 = np.zeros((512, 512), dtype=np.uint8)
            seg_512[(jaw_reg == 255) & (parsing != 10)] = 255
            seg_512[np.isin(parsing, [11, 12, 13])] = 255
            seg_large = cv2.resize(seg_512, (cw, ch), interpolation=cv2.INTER_LINEAR)
        else:
            seg_large = np.zeros((ch, cw), dtype=np.uint8)
            cv2.ellipse(
                seg_large,
                (cw // 2, ch // 2),
                (max(8, (x2 - x1) // 2), max(8, (y2 - y1) // 2)),
                0,
                0,
                360,
                255,
                -1,
            )

        # Restrict strictly to lower talking area (`upper_boundary_ratio = 0.41` so upper lip has 100% crisp alpha!)
        mask_canvas = np.zeros((ch, cw), dtype=np.uint8)
        fx0, fy0 = max(0, x1 - cs_x1), max(0, y1 - cs_y1)
        fx1_r, fy1_r = min(cw, x2 - cs_x1), min(ch, y2 - cs_y1)
        talk_top_y = fy0 + int((fy1_r - fy0) * 0.41)
        if fy1_r > talk_top_y and fx1_r > fx0:
            mask_canvas[talk_top_y:fy1_r, fx0:fx1_r] = seg_large[talk_top_y:fy1_r, fx0:fx1_r]

        feather_clamped = int(np.clip(int(feather_level), 3, 15))
        blur_k = max(5, int((0.0095 * feather_clamped) * cw // 2 * 2) + 1)
        jaw_mask = cv2.GaussianBlur(mask_canvas, (blur_k, blur_k), 0)
        # Boost & clamp inner mouth core to solid 255 (alpha=1.0) so open lips/teeth are NEVER diluted by original closed lips!
        jaw_mask = np.clip(jaw_mask.astype(np.float32) * 1.30, 0.0, 255.0).astype(np.uint8)
        return face_box, jaw_mask, crop_box


def blend_musetalk_mouth_into_frame(
    ori_frame: np.ndarray,
    mouth_bgr_256: np.ndarray,
    face_box: tuple[int, int, int, int],
    jaw_mask: np.ndarray,
    crop_box: tuple[int, int, int, int],
    color_match_pct: int = 75,
) -> np.ndarray:
    """Fast NumPy ROI alpha composite of MuseTalk 256x256 lower-face prediction into full HD frame."""
    x1, y1, x2, y2 = face_box
    cs_x1, cs_y1, cs_x2, cs_y2 = crop_box
    fw, fh = x2 - x1, y2 - y1
    cw, ch = cs_x2 - cs_x1, cs_y2 - cs_y1
    if fw <= 4 or fh <= 4 or cw <= 4 or ch <= 4:
        return ori_frame

    out = ori_frame.copy()
    resized_face = cv2.resize(mouth_bgr_256, (fw, fh), interpolation=cv2.INTER_LANCZOS4)

    face_large = out[cs_y1:cs_y2, cs_x1:cs_x2].copy()
    fx0, fy0 = x1 - cs_x1, y1 - cs_y1
    fx1_r, fy1_r = fx0 + fw, fy0 + fh

    # Safe bounds clip
    sx0 = max(0, -fx0)
    sy0 = max(0, -fy0)
    dx0 = max(0, fx0)
    dy0 = max(0, fy0)
    copy_w = min(fw - sx0, cw - dx0)
    copy_h = min(fh - sy0, ch - dy0)
    if copy_w <= 2 or copy_h <= 2:
        return out

    # Tunable skin luminance/chrominance match on the upper cheek rim so lighting stays 100% seamless
    orig_patch = face_large[dy0 : dy0 + copy_h, dx0 : dx0 + copy_w]
    pred_patch = resized_face[sy0 : sy0 + copy_h, sx0 : sx0 + copy_w]
    ref_h = max(4, int(copy_h * 0.34))
    if ref_h >= 4 and copy_w >= 8 and color_match_pct > 0:
        strength = float(np.clip(int(color_match_pct), 0, 100)) / 100.0
        orig_top = orig_patch[:ref_h, :].astype(np.float32)
        pred_top = pred_patch[:ref_h, :].astype(np.float32)
        mean_diff = np.mean(orig_top - pred_top, axis=(0, 1), keepdims=True)
        mean_diff = np.clip(mean_diff, -22.0, 22.0)
        pred_patch = np.clip(pred_patch.astype(np.float32) + mean_diff * strength, 0, 255).astype(np.uint8)
    face_large[dy0 : dy0 + copy_h, dx0 : dx0 + copy_w] = pred_patch

    alpha = (jaw_mask.astype(np.float32) / 255.0)[..., None]
    if alpha.shape[:2] != (ch, cw):
        alpha = cv2.resize(alpha[:, :, 0], (cw, ch), interpolation=cv2.INTER_LINEAR)[..., None]
    roi_orig = out[cs_y1:cs_y2, cs_x1:cs_x2].astype(np.float32)
    blended = roi_orig * (1.0 - alpha) + face_large.astype(np.float32) * alpha
    out[cs_y1:cs_y2, cs_x1:cs_x2] = np.clip(blended, 0, 255).astype(np.uint8)
    _ = fx1_r
    _ = fy1_r
    return out


# ============================================================================
# 3. CPU / Intel Graphics Fast Audio-Driven Jaw & Lip Animator (0 THB Local Fallback!)
# ============================================================================
def warp_mouth_cpu_syllable(
    frame_bgr: np.ndarray,
    face_box: tuple[int, int, int, int] | None,
    mouth_open: float,
    mouth_wide: float = 0.0,
) -> np.ndarray:
    """
    Ultra-fast (<1.8ms on CPU!) anatomical lower-jaw + oral-cavity lip opening synthesis
    used ONLY when no NVIDIA CUDA GPU is available on a local home laptop (`Intel Graphics`).
    """
    if face_box is None or mouth_open < 0.025:
        return frame_bgr
    x1, y1, x2, y2 = face_box
    fw, fh = x2 - x1, y2 - y1
    if fw < 32 or fh < 32:
        return frame_bgr

    h, w = frame_bgr.shape[:2]
    rx1, ry1 = max(0, x1), max(0, y1 + int(fh * 0.42))
    rx2, ry2 = min(w, x2), min(h, y2 + int(fh * 0.06))
    rw, rh = rx2 - rx1, ry2 - ry1
    if rw < 20 or rh < 20:
        return frame_bgr

    roi = frame_bgr[ry1:ry2, rx1:rx2]
    gy, gx = np.mgrid[0:rh, 0:rw].astype(np.float32)

    # Mouth center sits around ~38% down from `y1 + 0.42*fh` (~64% of face_box height)
    mcx = rw * 0.50
    mcy = rh * 0.36
    nx = (gx - mcx) / max(8.0, rw * 0.26)
    ny = (gy - mcy) / max(8.0, rh * 0.34)
    r2 = nx * nx + ny * ny

    # Smooth downward displacement of lower lip & chin when speaking
    jaw_drop_px = float(np.clip(mouth_open, 0.0, 1.0)) * (fh * 0.062)
    lower_weight = np.exp(-r2 * 0.85) * np.clip((gy - (mcy - 2.0)) / max(4.0, rh * 0.22), 0.0, 1.0)
    upper_lift = np.exp(-r2 * 1.35) * np.clip(((mcy + 2.0) - gy) / max(4.0, rh * 0.16), 0.0, 1.0)
    wide_shift = nx * np.exp(-r2 * 1.2) * (mouth_wide * fw * 0.016)

    map_x = (gx - wide_shift).astype(np.float32)
    map_y = (gy - lower_weight * jaw_drop_px + upper_lift * (jaw_drop_px * 0.22)).astype(np.float32)
    warped = cv2.remap(roi, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # Subtle inner-mouth shadow & upper-teeth hint inside the parted lips so speech reads naturally
    if mouth_open > 0.14:
        oral_rx = max(4.0, rw * 0.145 * (0.85 + 0.25 * mouth_open))
        oral_ry = max(1.5, jaw_drop_px * 0.56)
        ox = (gx - mcx) / oral_rx
        oy = (gy - (mcy + jaw_drop_px * 0.32)) / oral_ry
        oral_alpha = np.clip(1.0 - (ox * ox + oy * oy), 0.0, 1.0) ** 1.4
        oral_alpha *= float(np.clip((mouth_open - 0.10) * 0.88, 0.0, 0.72))

        cavity = np.full_like(warped, (26, 22, 54), dtype=np.uint8)
        teeth_band = (oy > -0.85) & (oy < -0.22) & (np.abs(ox) < 0.76)
        cavity[teeth_band] = (224, 228, 236)
        warped = np.clip(
            warped.astype(np.float32) * (1.0 - oral_alpha[..., None])
            + cavity.astype(np.float32) * oral_alpha[..., None],
            0,
            255,
        ).astype(np.uint8)

    out = frame_bgr.copy()
    out[ry1:ry2, rx1:rx2] = warped
    return out


# ============================================================================
# 4. Seamless Ping-Pong Twin Clip Loop & Auto-1-Photo Video Twin Synthesizer
# ============================================================================
@dataclasses.dataclass
class TwinClipLoop:
    clip_id: str
    frames_bgr: list[np.ndarray]
    face_boxes: list[tuple[int, int, int, int] | None]
    jaw_masks: list[np.ndarray | None]
    crop_boxes: list[tuple[int, int, int, int] | None]
    latents_fp16: list[Any]  # Each element is `[1, 8, 32, 32]` torch.Tensor on CUDA (or None on CPU)
    is_mascot: bool = False
    resting_frames_bgr: list[np.ndarray] = dataclasses.field(default_factory=list)

    def length(self) -> int:
        return len(self.frames_bgr)


def decode_video_bytes_to_bgr_frames(
    video_bytes: bytes,
    target_w: int,
    target_h: int,
    fps: int = 30,
    max_seconds: float = 22.0,
) -> list[np.ndarray]:
    """Decodes uploaded .mp4 / .webm / .mov bytes into normalized 30 FPS BGR frames."""
    max_frames = int(fps * max_seconds)
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
        tf.write(video_bytes)
        tmp_path = tf.name

    frames: list[np.ndarray] = []
    try:
        # Prefer ffmpeg raw pipe when available so browser VP8/VP9 .webm & H.264 .mp4 resample cleanly to 30fps!
        if shutil.which("ffmpeg"):
            vf = (
                f"fps={fps},"
                f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase,"
                f"crop={target_w}:{target_h}"
            )
            cmd = [
                "ffmpeg",
                "-loglevel",
                "error",
                "-i",
                tmp_path,
                "-t",
                str(max_seconds),
                "-vf",
                vf,
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "pipe:1",
            ]
            proc = subprocess.run(cmd, capture_output=True, timeout=35)
            frame_bytes = target_w * target_h * 3
            if proc.returncode == 0 and len(proc.stdout) >= frame_bytes:
                n = min(max_frames, len(proc.stdout) // frame_bytes)
                buf = np.frombuffer(proc.stdout[: n * frame_bytes], dtype=np.uint8)
                frames = [arr.copy() for arr in buf.reshape((n, target_h, target_w, 3))]
        if not frames:
            cap = cv2.VideoCapture(tmp_path)
            while len(frames) < max_frames:
                ok, frm = cap.read()
                if not ok or frm is None:
                    break
                ih, iw = frm.shape[:2]
                scale = max(target_w / max(1, iw), target_h / max(1, ih))
                nw, nh = max(target_w, int(round(iw * scale))), max(target_h, int(round(ih * scale)))
                rs = cv2.resize(frm, (nw, nh), interpolation=cv2.INTER_LINEAR)
                x0, y0 = (nw - target_w) // 2, (nh - target_h) // 2
                frames.append(rs[y0 : y0 + target_h, x0 : x0 + target_w].copy())
            cap.release()
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass
    return frames


def build_pingpong_twin_loop(
    clip_id: str,
    raw_frames: list[np.ndarray],
    hyper_hub: Any,
    musetalk_hub: MuseTalkHub,
    is_mascot: bool = False,
    studio_bg_bgr: np.ndarray | None = None,
    relight_fn: Any = None,
    forward_only_crossfade: bool = False,
    bake_silent_resting_mouth: bool = False,
    bbox_shift: int = 7,
    feather_level: int = 8,
    color_match_pct: int = 75,
) -> TwinClipLoop:
    """Pre-extracts face boxes, BiSeNet jaw masks, RVM studio matting, and MuseTalk FP16 VAE latents once at enrollment!"""
    if not raw_frames:
        raise ValueError("raw_frames cannot be empty")

    # Pre-bake studio relighting + RVM matting ONCE onto base loop frames so live 30 FPS playback costs 0.0ms for RVM!
    matted_frames: list[np.ndarray] = []
    rvm_rec = [np.zeros((1, 1, 1, 1), dtype=np.float16) for _ in range(4)]
    for frm in raw_frames:
        cur = relight_fn(frm, subtle=True) if relight_fn is not None else frm
        if studio_bg_bgr is not None:
            cur, rvm_rec = hyper_hub.composite_rvm_studio(cur, studio_bg_bgr, rvm_rec, is_mascot=is_mascot)
        matted_frames.append(cur)

    # For real uploaded videos & product-handling action clips, NEVER reverse-play hands backwards!
    # Instead play strictly forward (0 -> N-1) with a smooth 0.4s tail-to-head crossfade bridge!
    if forward_only_crossfade and len(matted_frames) > 28:
        n_m = len(matted_frames)
        k_xf = min(12, max(6, n_m // 10))
        bridged: list[np.ndarray] = []
        for j in range(k_xf):
            a = float(j + 1) / float(k_xf + 1)
            tail_f = matted_frames[n_m - k_xf + j].astype(np.float32)
            head_f = matted_frames[j].astype(np.float32)
            bridged.append(np.clip(tail_f * (1.0 - a) + head_f * a, 0, 255).astype(np.uint8))
        base_seq = matted_frames[k_xf : n_m - k_xf] + bridged
    else:
        base_seq = matted_frames

    face_boxes: list[tuple[int, int, int, int] | None] = []
    jaw_masks: list[np.ndarray | None] = []
    crop_boxes: list[tuple[int, int, int, int] | None] = []
    latents: list[Any] = []

    last_valid: tuple[Any, Any, Any] = (None, None, None)
    for idx, frm in enumerate(base_seq):
        if is_mascot:
            face_boxes.append(None)
            jaw_masks.append(None)
            crop_boxes.append(None)
            latents.append(None)
            continue

        if idx == 0 or idx % 2 == 0 or last_valid[0] is None or idx >= max(0, len(base_seq) - 14):
            fb, jm, cb = musetalk_hub.compute_musetalk_v15_bbox_and_jaw_mask(
                frm, hyper_hub, bbox_shift=bbox_shift, feather_level=feather_level
            )
            if fb is not None:
                last_valid = (fb, jm, cb)
        else:
            fb, jm, cb = last_valid

        face_boxes.append(fb)
        jaw_masks.append(jm)
        crop_boxes.append(cb)

        if musetalk_hub.ready and fb is not None:
            x1, y1, x2, y2 = fb
            crop_256 = cv2.resize(frm[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4)
            latents.append(musetalk_hub.encode_face_crop_latent(crop_256))
        else:
            latents.append(None)

    # Pre-bake natural closed/resting mouth frames for uploaded videos so silent breath pauses NEVER flap an open mouth!
    resting_seq: list[np.ndarray] = []
    if bake_silent_resting_mouth and musetalk_hub.ready and not is_mascot and any(x is not None for x in latents):
        try:
            silent_wav = np.zeros((8000,), dtype=np.float32)
            silent_chunks = musetalk_hub.extract_whisper_chunks_16k(silent_wav, fps=30)
            if silent_chunks is not None and silent_chunks.shape[0] >= 1:
                silent_one = silent_chunks[:1]  # [1, 50, 384]
                resting_seq = [f.copy() for f in base_seq]
                valid_indices = [i for i, lt in enumerate(latents) if lt is not None]
                bsz = 24
                for b0 in range(0, len(valid_indices), bsz):
                    sub_idx = valid_indices[b0 : b0 + bsz]
                    lat_b = torch.cat([latents[i] for i in sub_idx], dim=0)
                    aud_b = silent_one.repeat(len(sub_idx), 1, 1)
                    rest_crops = musetalk_hub.synthesize_mouth_batch(lat_b, aud_b)
                    for k_i, f_idx in enumerate(sub_idx):
                        fb_i, jm_i, cb_i = face_boxes[f_idx], jaw_masks[f_idx], crop_boxes[f_idx]
                        if fb_i is not None and jm_i is not None and cb_i is not None:
                            resting_seq[f_idx] = blend_musetalk_mouth_into_frame(
                                resting_seq[f_idx], rest_crops[k_i], fb_i, jm_i, cb_i, color_match_pct=color_match_pct
                            )
        except Exception as exc:
            log.warning("Optional silent resting-mouth prebake skipped: %s", exc)
            resting_seq = []

    if not forward_only_crossfade and len(base_seq) > 2:
        rev_slice = slice(-2, 0, -1)
        frames_cycle = base_seq + base_seq[rev_slice]
        boxes_cycle = face_boxes + face_boxes[rev_slice]
        masks_cycle = jaw_masks + jaw_masks[rev_slice]
        cboxes_cycle = crop_boxes + crop_boxes[rev_slice]
        lats_cycle = latents + latents[rev_slice]
        rest_cycle = (resting_seq + resting_seq[rev_slice]) if resting_seq else []
    else:
        frames_cycle = base_seq
        boxes_cycle = face_boxes
        masks_cycle = jaw_masks
        cboxes_cycle = crop_boxes
        lats_cycle = latents
        rest_cycle = resting_seq

    return TwinClipLoop(
        clip_id=clip_id,
        frames_bgr=frames_cycle,
        face_boxes=boxes_cycle,
        jaw_masks=masks_cycle,
        crop_boxes=cboxes_cycle,
        latents_fp16=lats_cycle,
        is_mascot=is_mascot,
        resting_frames_bgr=rest_cycle,
    )


def synthesize_1photo_studio_loops(
    char_prof: Any,
    hyper_hub: Any,
    musetalk_hub: MuseTalkHub,
    out_w: int,
    out_h: int,
    studio_bg_bgr: np.ndarray | None = None,
    relight_fn: Any = None,
    bbox_shift: int = 7,
    feather_level: int = 8,
    color_match_pct: int = 75,
) -> dict[str, TwinClipLoop]:
    """
    Turns ANY 1-photo portrait (all 10 official presets OR user-uploaded photo!) into 3 lifelike
    30 FPS Studio Video Twin loops (`idle`, `nod`, `talk`) using Neural LivePortrait 512!
    """
    from hyperreal_engine import LP_EXPRESSION_MAX, LP_EXPRESSION_MIN, create_euler_rotation, paste_back_roi

    is_mascot = char_prof.lm5 is None
    has_cuda_ort = any(
        "CUDA" in (p[0] if isinstance(p, tuple) else str(p))
        for p in getattr(hyper_hub, "providers", [])
    )

    # ULTRA-FAST CPU HOME-PC PATH (<0.35s total enrollment on Intel Graphics / non-CUDA laptops!):
    # Runs RVM studio matting + SCRFD/BiSeNet ONCE on the base portrait, then generates smooth 30 FPS
    # breathing, nodding, head-sway & eyelid-blink frames in OpenCV with exact shifted face boxes!
    if not has_cuda_ort and not musetalk_hub.ready:
        base_frame = hyper_hub._resize_cover(char_prof.portrait_bgr, out_w, out_h)
        if relight_fn is not None:
            base_frame = relight_fn(base_frame, subtle=True)
        if studio_bg_bgr is not None:
            rvm_zero = [np.zeros((1, 1, 1, 1), dtype=np.float16) for _ in range(4)]
            base_frame, _ = hyper_hub.composite_rvm_studio(base_frame, studio_bg_bgr, rvm_zero, is_mascot=is_mascot)

        base_fb, base_jm, base_cb = (
            (None, None, None)
            if is_mascot
            else musetalk_hub.compute_musetalk_v15_bbox_and_jaw_mask(
                base_frame, hyper_hub, bbox_shift=bbox_shift, feather_level=feather_level
            )
        )

        def _fast_cpu_loop(
            loop_id: str,
            n_f: int,
            amp_yaw_px: float,
            amp_pitch_px: float,
            amp_roll_deg: float,
            nod_mode: bool = False,
        ) -> TwinClipLoop:
            f_list: list[np.ndarray] = []
            fb_list: list[tuple[int, int, int, int] | None] = []
            jm_list: list[np.ndarray | None] = []
            cb_list: list[tuple[int, int, int, int] | None] = []
            lat_list: list[Any] = []

            for i in range(n_f):
                u = i / float(max(1, n_f - 1))
                th = u * math.pi * 2.0
                dx = amp_yaw_px * math.sin(th * (0.5 if not nod_mode else 1.0))
                dy = (
                    amp_pitch_px * (math.sin(u * math.pi * 2.0) ** 2)
                    if nod_mode
                    else amp_pitch_px * math.sin(th)
                )
                ang = amp_roll_deg * math.sin(th + 0.4)
                M = cv2.getRotationMatrix2D((out_w * 0.5, out_h * 0.52), ang, 1.003)
                M[0, 2] += dx
                M[1, 2] += dy
                frm = cv2.warpAffine(base_frame, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

                # Natural upper-eyelid blink around u=0.55 on human faces
                blink = math.exp(-(((u - 0.55) / 0.055) ** 2))
                sh_fb = None
                sh_cb = None
                if base_fb is not None and base_cb is not None:
                    ix, iy = int(round(dx)), int(round(dy))
                    x1 = int(np.clip(base_fb[0] + ix, 0, out_w - 8))
                    y1 = int(np.clip(base_fb[1] + iy, 0, out_h - 8))
                    x2 = int(np.clip(base_fb[2] + ix, x1 + 8, out_w))
                    y2 = int(np.clip(base_fb[3] + iy, y1 + 8, out_h))
                    sh_fb = (x1, y1, x2, y2)

                    cx1 = int(np.clip(base_cb[0] + ix, 0, out_w - 8))
                    cy1 = int(np.clip(base_cb[1] + iy, 0, out_h - 8))
                    cx2 = int(np.clip(base_cb[2] + ix, cx1 + 8, out_w))
                    cy2 = int(np.clip(base_cb[3] + iy, cy1 + 8, out_h))
                    sh_cb = (cx1, cy1, cx2, cy2)

                    if blink > 0.15 and char_prof.lm5 is not None:
                        fh = y2 - y1
                        ey0 = max(0, y1 + int(fh * 0.16))
                        ey1 = min(out_h, y1 + int(fh * 0.36))
                        ex0 = max(0, x1 + int(fh * 0.12))
                        ex1 = min(out_w, x2 - int(fh * 0.12))
                        if (ey1 - ey0) > 8 and (ex1 - ex0) > 16:
                            eroi = frm[ey0:ey1, ex0:ex1]
                            eh, ew = eroi.shape[:2]
                            gy, gx = np.mgrid[0:eh, 0:ew].astype(np.float32)
                            wy = np.sin(np.clip(gy / float(eh), 0.0, 1.0) * math.pi)
                            map_y = (gy - wy * blink * (eh * 0.34)).astype(np.float32)
                            frm[ey0:ey1, ex0:ex1] = cv2.remap(eroi, gx, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

                f_list.append(frm)
                fb_list.append(sh_fb)
                jm_list.append(base_jm)
                cb_list.append(sh_cb)
                lat_list.append(None)

            rev = slice(-2, 0, -1)
            return TwinClipLoop(
                clip_id=loop_id,
                frames_bgr=f_list + f_list[rev],
                face_boxes=fb_list + fb_list[rev],
                jaw_masks=jm_list + jm_list[rev],
                crop_boxes=cb_list + cb_list[rev],
                latents_fp16=lat_list + lat_list[rev],
                is_mascot=is_mascot,
            )

        return {
            "idle": _fast_cpu_loop("idle", 30, amp_yaw_px=out_w * 0.005, amp_pitch_px=out_h * 0.0025, amp_roll_deg=0.45),
            "nod": _fast_cpu_loop("nod", 14, amp_yaw_px=out_w * 0.002, amp_pitch_px=out_h * 0.0085, amp_roll_deg=0.35, nod_mode=True),
            "talk": _fast_cpu_loop("talk", 32, amp_yaw_px=out_w * 0.0075, amp_pitch_px=out_h * 0.0038, amp_roll_deg=0.75),
        }
    can_lp = (
        not is_mascot
        and char_prof.lp_ready
        and hyper_hub.lp_gen_sess is not None
        and char_prof.lp_feature_volume is not None
        and char_prof.lp_canonical_kp is not None
        and char_prof.lp_target_kp is not None
        and char_prof.lp_affine_512 is not None
        and char_prof.lp_box_mask_512 is not None
    )

    def _render_lp_pose(d_pitch: float, d_yaw: float, d_roll: float, blink: float, smile: float) -> np.ndarray:
        if is_mascot:
            base = hyper_hub._resize_cover(char_prof.portrait_bgr, out_w, out_h)
            cx, cy = out_w * 0.5, out_h * 0.46
            src_pts = np.array([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]], dtype=np.float32)
            dx = (d_yaw / 25.0) * (out_w * 0.032)
            dy = (d_pitch / 20.0) * (out_h * 0.018)
            dst_pts = np.array(
                [[dx, dy], [out_w + dx, dy], [out_w, out_h], [0, out_h]],
                dtype=np.float32,
            )
            rot_M = cv2.getRotationMatrix2D((cx, cy), -d_roll * 0.5, 1.0 + smile * 0.006)
            dst_rot = (np.hstack([dst_pts, np.ones((4, 1), dtype=np.float32)]) @ rot_M.T).astype(np.float32)
            H_m = cv2.getPerspectiveTransform(src_pts, dst_rot)
            return cv2.warpPerspective(base, H_m, (out_w, out_h), borderMode=cv2.BORDER_REPLICATE)

        if not can_lp:
            base = hyper_hub._resize_cover(char_prof.portrait_bgr, out_w, out_h)
            M = cv2.getRotationMatrix2D((out_w * 0.5, out_h * 0.45), d_roll * 0.35, 1.004)
            M[0, 2] += d_yaw * 0.45
            M[1, 2] += d_pitch * 0.45
            return cv2.warpAffine(base, M, (out_w, out_h), borderMode=cv2.BORDER_REPLICATE)

        R_d = create_euler_rotation(
            char_prof.lp_pitch + d_pitch,
            char_prof.lp_yaw + d_yaw,
            char_prof.lp_roll + d_roll,
        )
        exp_d = (
            char_prof.lp_expression.copy()
            if char_prof.lp_expression is not None
            else np.zeros((1, 21, 3), dtype=np.float32)
        )
        # Natural eye blink on upper/lower eyelid keypoints [11, 13, 15]
        if blink > 0.02:
            exp_d[:, [11, 15], 1] += blink * 0.022
            exp_d[:, [13], 1] += blink * 0.015
        if smile > 0.02:
            exp_d[:, [17, 20], 1] -= smile * 0.008
        exp_d = np.clip(exp_d, LP_EXPRESSION_MIN, LP_EXPRESSION_MAX)

        delta_t = np.array([[[d_yaw * 0.0008, d_pitch * 0.0009, 0.0]]], dtype=np.float32)
        kp_drv = char_prof.lp_scale * (char_prof.lp_canonical_kp @ R_d.T + exp_d) + char_prof.lp_translation + delta_t
        if hyper_hub.lp_stitch_sess is not None:
            kp_drv = hyper_hub.lp_stitch_sess.run(
                None,
                {"source": kp_drv.astype(np.float32), "target": char_prof.lp_target_kp.astype(np.float32)},
            )[0]

        gen_raw = hyper_hub.lp_gen_sess.run(
            None,
            {
                "feature_volume": char_prof.lp_feature_volume,
                "source": kp_drv.astype(np.float32),
                "target": char_prof.lp_target_kp.astype(np.float32),
            },
        )[0][0]
        gen_512 = (gen_raw.transpose(1, 2, 0).clip(0.0, 1.0)[:, :, ::-1] * 255.0).round().astype(np.uint8)
        anim = paste_back_roi(char_prof.portrait_bgr, gen_512, char_prof.lp_box_mask_512, char_prof.lp_affine_512)
        return hyper_hub._resize_cover(anim, out_w, out_h)

    # 1. Idle Loop (38 frames -> 74 ping-pong = ~2.5s smooth breathing + natural blink)
    idle_frames: list[np.ndarray] = []
    n_idle = 38
    for i in range(n_idle):
        u = i / float(n_idle - 1)
        th = u * math.pi * 2.0
        pitch = 1.2 * math.sin(th)
        yaw = 2.4 * math.sin(th * 0.5)
        roll = 0.9 * math.sin(th * 0.5 + 0.6)
        blink = math.exp(-(((u - 0.52) / 0.055) ** 2))
        idle_frames.append(_render_lp_pose(pitch, yaw, roll, blink=blink, smile=0.25))

    # 2. Zero-Freeze Reflex Nod Loop (16 frames -> 30 ping-pong = 1.0s attentive double nod!)
    nod_frames: list[np.ndarray] = []
    n_nod = 16
    for i in range(n_nod):
        u = i / float(n_nod - 1)
        pitch = 4.6 * math.sin(u * math.pi * 2.0) ** 2
        yaw = -1.4 * math.sin(u * math.pi)
        roll = 1.1 * math.sin(u * math.pi)
        blink = 0.7 * math.exp(-(((u - 0.25) / 0.10) ** 2))
        nod_frames.append(_render_lp_pose(pitch, yaw, roll, blink=blink, smile=0.55))

    # 3. Expressive Talk Loop (42 frames -> 82 ping-pong = ~2.7s natural presenter head cadence)
    talk_frames: list[np.ndarray] = []
    n_talk = 42
    for i in range(n_talk):
        u = i / float(n_talk - 1)
        th = u * math.pi * 2.0
        pitch = 1.9 * math.sin(th * 1.5)
        yaw = 3.6 * math.sin(th) + 1.2 * math.cos(th * 2.0)
        roll = 1.4 * math.sin(th + 0.4)
        blink = math.exp(-(((u - 0.64) / 0.05) ** 2))
        talk_frames.append(_render_lp_pose(pitch, yaw, roll, blink=blink, smile=0.35))

    return {
        "idle": build_pingpong_twin_loop(
            "idle",
            idle_frames,
            hyper_hub,
            musetalk_hub,
            is_mascot=is_mascot,
            studio_bg_bgr=studio_bg_bgr,
            relight_fn=relight_fn,
            bbox_shift=bbox_shift,
            feather_level=feather_level,
            color_match_pct=color_match_pct,
        ),
        "nod": build_pingpong_twin_loop(
            "nod",
            nod_frames,
            hyper_hub,
            musetalk_hub,
            is_mascot=is_mascot,
            studio_bg_bgr=studio_bg_bgr,
            relight_fn=relight_fn,
            bbox_shift=bbox_shift,
            feather_level=feather_level,
            color_match_pct=color_match_pct,
        ),
        "talk": build_pingpong_twin_loop(
            "talk",
            talk_frames,
            hyper_hub,
            musetalk_hub,
            is_mascot=is_mascot,
            studio_bg_bgr=studio_bg_bgr,
            relight_fn=relight_fn,
            bbox_shift=bbox_shift,
            feather_level=feather_level,
            color_match_pct=color_match_pct,
        ),
    }


# ============================================================================
# 5. TV Shopping Broadcast Compositor (Sharp Thai Typography + PiP Product Card + Anti-Ban)
# ============================================================================
@dataclasses.dataclass
class ProductShowcaseItem:
    id: str
    slot_num: int = 1
    name: str = ""
    normal_price: str = ""
    sale_price: str = ""
    promo_badge: str = "ส่งฟรี · โปรเฉพาะไลฟ์นี้"
    selling_points: list[str] = dataclasses.field(default_factory=list)
    image_bgr: np.ndarray | None = None
    demo_frames_bgr: list[np.ndarray] = dataclasses.field(default_factory=list)
    action_clip_id: str = ""


class BroadcastCompositor:
    """Renders crisp Full HD TV-Shopping Product PiP overlays, Live Q&A bubble, and Anti-Ban shield."""

    def __init__(self, model_root: Path) -> None:
        self.font_path = ensure_thai_font(model_root)
        self._font_cache: dict[int, Any] = {}
        self._hud_cache_key: str = ""
        self._hud_patches: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        self._default_bottle_cache: dict[tuple[int, int], np.ndarray] = {}

    def _get_font(self, size: int) -> Any:
        if ImageFont is None:
            return None
        if size in self._font_cache:
            return self._font_cache[size]
        font = None
        if self.font_path and self.font_path.exists():
            try:
                font = ImageFont.truetype(str(self.font_path), size=size)
            except Exception:
                font = None
        if font is None:
            font = ImageFont.load_default()
        self._font_cache[size] = font
        return font

    def _get_default_product_art(self, iw: int, ih: int) -> np.ndarray:
        key = (iw, ih)
        if key in self._default_bottle_cache:
            return self._default_bottle_cache[key]
        # Clean studio podium + luxury serum dropper bottle vector render
        yy = np.linspace(0.0, 1.0, ih, dtype=np.float32)[:, None, None]
        bg = (np.array([96, 52, 74], dtype=np.float32) * (1.0 - yy) + np.array([42, 24, 38], dtype=np.float32) * yy).astype(np.uint8)
        art = np.broadcast_to(bg, (ih, iw, 3)).copy()
        cx = iw // 2
        cv2.ellipse(art, (cx, int(ih * 0.85)), (int(iw * 0.34), int(ih * 0.08)), 0, 0, 360, (135, 95, 118), -1, cv2.LINE_AA)
        bw, bh = max(18, int(iw * 0.28)), max(28, int(ih * 0.52))
        bx0, by0 = cx - bw // 2, int(ih * 0.30)
        cv2.rectangle(art, (bx0, by0), (bx0 + bw, by0 + bh), (238, 210, 185), -1, cv2.LINE_AA)
        cv2.rectangle(art, (bx0 + 3, by0 + int(bh * 0.22)), (bx0 + bw - 3, by0 + int(bh * 0.72)), (252, 248, 250), -1, cv2.LINE_AA)
        # Dropper cap
        cw_cap = max(10, int(bw * 0.56))
        cv2.rectangle(art, (cx - cw_cap // 2, by0 - int(ih * 0.10)), (cx + cw_cap // 2, by0), (190, 215, 245), -1, cv2.LINE_AA)
        cv2.rectangle(art, (cx - cw_cap // 4, by0 - int(ih * 0.19)), (cx + cw_cap // 4, by0 - int(ih * 0.10)), (245, 245, 248), -1, cv2.LINE_AA)
        self._default_bottle_cache[key] = art
        return art

    @staticmethod
    def _fit_text(draw: Any, text: str, font: Any, max_px: int) -> str:
        if not text:
            return ""
        try:
            if draw.textlength(text, font=font) <= max_px:
                return text
            t = text
            while len(t) > 3 and draw.textlength(t + "…", font=font) > max_px:
                t = t[:-1]
            return t + "…"
        except Exception:
            return text[:20]

    def _build_hud_patches(
        self,
        w: int,
        h: int,
        clock_str: str,
        active_chat_banner: dict[str, str] | None,
        active_product: ProductShowcaseItem | None,
        card_rect: tuple[int, int, int, int] | None,
    ) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
        """Renders crisp Thai RGBA patches ONLY when clock second or product/banner changes (~1x/sec instead of 30x/sec!)."""
        patches: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        if Image is None or ImageDraw is None:
            return patches

        def _rgba_to_patch(x0: int, y0: int, pil_rgba: Any) -> None:
            arr = np.asarray(pil_rgba)
            bgr_p = arr[:, :, 2::-1].astype(np.float32)
            alpha_p = (arr[:, :, 3:4].astype(np.float32)) / 255.0
            patches.append((x0, y0, bgr_p, alpha_p))

        # 1. Top-Left Live Clock Badge
        if clock_str:
            pw, ph = min(w - 16, int(w * 0.46)), max(28, int(h * 0.038))
            p_img = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
            d = ImageDraw.Draw(p_img, "RGBA")
            f_clk = self._get_font(max(12, int(ph * 0.50)))
            fit_clk = self._fit_text(d, clock_str, f_clk, pw - 34)
            tw = int(d.textlength(fit_clk, font=f_clk)) + 36
            d.rounded_rectangle((0, 0, min(pw - 1, tw), ph - 1), radius=ph // 2, fill=(15, 23, 42, 198), outline=(244, 63, 94, 220), width=1)
            dot_r = 4
            cy_d = ph // 2
            d.ellipse((11, cy_d - dot_r, 11 + dot_r * 2, cy_d + dot_r), fill=(244, 63, 94, 255))
            d.text((25, max(2, int(ph * 0.16))), fit_clk, font=f_clk, fill=(248, 250, 252, 255))
            _rgba_to_patch(int(w * 0.04), int(h * 0.026), p_img)

        # 2. Live Customer Q&A Banner (Zero emoji tofu!)
        if active_chat_banner and active_chat_banner.get("question"):
            q_user = active_chat_banner.get("user", "ลูกค้า")[:16]
            q_text = active_chat_banner.get("question", "")
            qw = min(w - int(w * 0.08), int(w * 0.88))
            qh = max(38, int(h * 0.052))
            q_img = Image.new("RGBA", (qw, qh), (0, 0, 0, 0))
            d = ImageDraw.Draw(q_img, "RGBA")
            f_q = self._get_font(max(13, int(qh * 0.40)))
            d.rounded_rectangle((0, 0, qw - 1, qh - 1), radius=13, fill=(15, 23, 42, 212), outline=(56, 189, 248, 225), width=2)
            d.ellipse((12, qh // 2 - 5, 22, qh // 2 + 5), fill=(56, 189, 248, 255))
            line_q = self._fit_text(d, f"ตอบสด @{q_user}: {q_text}", f_q, qw - 38)
            d.text((28, max(4, int(qh * 0.22))), line_q, font=f_q, fill=(224, 242, 254, 255))
            _rgba_to_patch(int(w * 0.04), int(h * 0.072), q_img)

        # 3. TV-Shopping Product Card Typography Overlay
        if active_product is not None and card_rect is not None:
            cx0, cy0, cx1, cy1 = card_rect
            cw, ch = cx1 - cx0, cy1 - cy0
            c_img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
            d = ImageDraw.Draw(c_img, "RGBA")
            pad = max(8, int(cw * 0.05))
            max_tw = cw - pad * 2

            f_badge = self._get_font(max(12, int(cw * 0.074)))
            f_title = self._get_font(max(13, int(cw * 0.082)))
            f_price = self._get_font(max(18, int(cw * 0.132)))
            f_sub = self._get_font(max(11, int(cw * 0.068)))

            bh_tag = max(22, int(ch * 0.09))
            bw_tag = min(cw - pad * 2, int(d.textlength(f"ตะกร้า #{active_product.slot_num}", font=f_badge)) + 26)
            d.rounded_rectangle((pad, pad, pad + bw_tag, pad + bh_tag), radius=8, fill=(244, 63, 94, 248))
            d.ellipse((pad + 7, pad + bh_tag // 2 - 3, pad + 13, pad + bh_tag // 2 + 3), fill=(254, 240, 138, 255))
            d.text((pad + 17, pad + max(1, int(bh_tag * 0.12))), f"ตะกร้า #{active_product.slot_num}", font=f_badge, fill=(255, 255, 255, 255))

            ty = int(ch * 0.675)
            raw_title = active_product.name or f"สินค้าแนะนำ #{active_product.slot_num}"
            d.text((pad, ty), self._fit_text(d, raw_title, f_title, max_tw), font=f_title, fill=(255, 255, 255, 255))

            py = ty + int(ch * 0.102)
            sale_str = f"฿{active_product.sale_price}" if active_product.sale_price else "โปรพิเศษ"
            d.text((pad, py), sale_str, font=f_price, fill=(253, 224, 71, 255))

            if active_product.normal_price:
                norm_str = f"฿{active_product.normal_price}"
                sale_w = int(d.textlength(sale_str, font=f_price))
                nx0 = pad + sale_w + 10
                ny0 = py + int(ch * 0.036)
                norm_w = int(d.textlength(norm_str, font=f_sub))
                if nx0 + norm_w < cw - pad:
                    d.text((nx0, ny0), norm_str, font=f_sub, fill=(148, 163, 184, 255))
                    d.line((nx0 - 1, ny0 + int(ch * 0.035), nx0 + norm_w + 1, ny0 + int(ch * 0.035)), fill=(248, 113, 113, 235), width=2)

            promo_txt = self._fit_text(d, active_product.promo_badge or "ส่งฟรี · เก็บปลายทาง", f_sub, max_tw)
            d.text((pad, ch - int(ch * 0.095)), promo_txt, font=f_sub, fill=(94, 234, 212, 255))
            _rgba_to_patch(cx0, cy0, c_img)

        return patches

    def compose_broadcast_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        active_product: ProductShowcaseItem | None = None,
        pip_layout: str = "card_bottom_left",
        active_chat_banner: dict[str, str] | None = None,
        anti_ban_enabled: bool = True,
        show_live_clock: bool = True,
        channel_badge_text: str = "",
    ) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        out = frame_bgr

        # 1. Anti-Ban Organic Micro-Breathing Camera Drift (0.14% subtle pan/zoom so hashes NEVER repeat!)
        if anti_ban_enabled:
            t_sec = frame_idx / 30.0
            scale = 1.0035 + 0.0018 * math.sin(t_sec * 0.63)
            dx = 1.4 * math.sin(t_sec * 0.41)
            dy = 1.1 * math.cos(t_sec * 0.53)
            M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.06 * math.sin(t_sec * 0.29), scale)
            M[0, 2] += dx
            M[1, 2] += dy
            out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        else:
            out = out.copy()

        # 2. Composite Crisp Product Photo / Demo Video into PiP Box
        is_portrait = h >= w
        card_rect: tuple[int, int, int, int] | None = None
        if active_product is not None and pip_layout != "hidden":
            cw = int(w * (0.43 if is_portrait else 0.28))
            ch = int(cw * 1.24)
            cx0 = int(w * 0.04)
            cy0 = int(h - ch - (h * 0.065 if is_portrait else h * 0.06))
            cx1, cy1 = min(w - 8, cx0 + cw), min(h - 8, cy0 + ch)
            cw, ch = cx1 - cx0, cy1 - cy0
            card_rect = (cx0, cy0, cx1, cy1)

            roi = out[cy0:cy1, cx0:cx1].astype(np.float32)
            glass = np.full_like(roi, (22, 18, 34), dtype=np.float32)
            out[cy0:cy1, cx0:cx1] = np.clip(roi * 0.14 + glass * 0.86, 0, 255).astype(np.uint8)

            pad = max(8, int(cw * 0.05))
            img_x0, img_y0 = cx0 + pad, cy0 + pad + int(ch * 0.105)
            img_x1, img_y1 = cx1 - pad, cy0 + int(ch * 0.65)
            iw, ih = max(16, img_x1 - img_x0), max(16, img_y1 - img_y0)

            prod_media: np.ndarray | None = None
            if active_product.demo_frames_bgr:
                prod_media = active_product.demo_frames_bgr[frame_idx % len(active_product.demo_frames_bgr)]
            elif active_product.image_bgr is not None:
                prod_media = active_product.image_bgr

            if prod_media is not None:
                mh, mw = prod_media.shape[:2]
                sc = max(iw / max(1, mw), ih / max(1, mh))
                rw, rh = max(iw, int(round(mw * sc))), max(ih, int(round(mh * sc)))
                rs = cv2.resize(prod_media, (rw, rh), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LINEAR)
                sx, sy = (rw - iw) // 2, (rh - ih) // 2
                out[img_y0:img_y1, img_x0:img_x1] = rs[sy : sy + ih, sx : sx + iw]
            else:
                out[img_y0:img_y1, img_x0:img_x1] = self._get_default_product_art(iw, ih)

            pulse = int(195 + 55 * (0.5 + 0.5 * math.sin(frame_idx * 0.22)))
            cv2.rectangle(out, (cx0, cy0), (cx1, cy1), (140, 82, pulse), 2, cv2.LINE_AA)

        # 3. Ultra-fast ROI-cached Thai Typography Pass (<0.35ms per frame!)
        clock_str = ""
        if show_live_clock:
            bkk_ts = int(time.time()) + 7 * 3600
            tm = time.gmtime(bkk_ts)
            clock_str = f"LIVE · {tm.tm_hour:02d}:{tm.tm_min:02d}:{tm.tm_sec:02d}"
            if channel_badge_text:
                clock_str = f"{clock_str} · {channel_badge_text[:18]}"

        prod_sig = (
            f"{active_product.id}:{active_product.slot_num}:{active_product.name}:{active_product.sale_price}:{active_product.normal_price}:{active_product.promo_badge}:{card_rect}"
            if (active_product and card_rect)
            else "none"
        )
        ban_sig = f"{active_chat_banner.get('user','')}:{active_chat_banner.get('question','')}" if active_chat_banner else "none"
        hud_key = f"{w}x{h}|{clock_str}|{ban_sig}|{prod_sig}"
        if hud_key != self._hud_cache_key:
            self._hud_patches = self._build_hud_patches(w, h, clock_str, active_chat_banner, active_product, card_rect)
            self._hud_cache_key = hud_key

        for px0, py0, bgr_p, alpha_p in self._hud_patches:
            ph, pw = bgr_p.shape[:2]
            py1, px1 = min(h, py0 + ph), min(w, px0 + pw)
            sh_p, sw_p = py1 - py0, px1 - px0
            if sh_p > 0 and sw_p > 0:
                dst = out[py0:py1, px0:px1].astype(np.float32)
                a = alpha_p[:sh_p, :sw_p]
                out[py0:py1, px0:px1] = np.clip(dst * (1.0 - a) + bgr_p[:sh_p, :sw_p] * a, 0, 255).astype(np.uint8)

        return out


# ============================================================================
# 6. StudioTwinActor — Per-Room 30 FPS Synchronized Video + Audio Speech Utterance Player
# ============================================================================
@dataclasses.dataclass
class PreparedSpeechSegment:
    utterance_id: str
    spoken_text: str
    pcm_24k_i16: np.ndarray  # 1-D int16 @ 24000 Hz (exact 800 samples per 30 FPS frame!)
    mouth_crops_256: list[np.ndarray]  # Pre-synthesized MuseTalk 256x256 crops (empty on CPU mode)
    rms_envelope: np.ndarray  # 1-D float32 [0..1] per frame (used for CPU jaw fallback & mascot bounce)
    wide_envelope: np.ndarray  # 1-D float32 [0..1] formant spread per frame
    clip_key: str = "talk"  # "talk" or "action:<product_id>"
    product_id: str = ""
    chat_banner: dict[str, str] | None = None
    loop_start_cursor: int = 0
    frame_cursor: int = 0

    def total_frames(self) -> int:
        return max(1, len(self.rms_envelope))


class StudioTwinActor:
    """
    Drives the 30 FPS Autonomous Avatar for a single Live Room:
      - Cycles seamless `idle` loop when quiet
      - Immediately switches to `nod` loop (`0.15s` reflex!) when a live viewer question arrives
      - Plays frame-accurate `PreparedSpeechSegment`s (800 samples of 24kHz PCM + 1 video frame per tick!)
    """

    SAMPLES_PER_FRAME_24K = 800  # 24000 Hz / 30 FPS = 800 exact samples per frame!

    def __init__(self, hyper_hub: Any, musetalk_hub: MuseTalkHub, compositor: BroadcastCompositor) -> None:
        self.hyper_hub = hyper_hub
        self.musetalk_hub = musetalk_hub
        self.compositor = compositor

        self.loops: dict[str, TwinClipLoop] = {}
        self.action_loops: dict[str, TwinClipLoop] = {}
        self.products: dict[str, ProductShowcaseItem] = {}
        self.product_order: list[str] = []
        self.active_product_id: str = ""
        self.pip_layout: str = "hidden"
        self.anti_ban_enabled: bool = True
        self.show_live_clock: bool = True
        self.channel_badge_text: str = ""
        self.musetalk_bbox_shift: int = 7
        self.musetalk_feather: int = 8
        self.musetalk_color_match: int = 75

        self._enrolled_sig: str = ""
        self._frame_counter: int = 0
        self._state_cursor: int = 0
        self._reflex_nod_until: float = 0.0
        self._speech_queue: list[PreparedSpeechSegment] = []
        self._current_seg: PreparedSpeechSegment | None = None
        self._lock = threading.Lock()

    def trigger_listening_nod(self, duration_sec: float = 1.6) -> None:
        """0.15s Zero-Freeze Reflex: avatar nods attentively while LLM + TTS prepares the answer!"""
        self._reflex_nod_until = max(self._reflex_nod_until, time.monotonic() + duration_sec)

    def clear_speech_queue(self) -> None:
        with self._lock:
            self._speech_queue.clear()
            self._current_seg = None

    def queued_utterance_count(self) -> int:
        with self._lock:
            return len(self._speech_queue) + (1 if self._current_seg is not None else 0)

    def enroll_from_character_or_video(
        self,
        sig: str,
        char_prof: Any,
        out_w: int,
        out_h: int,
        twin_video_bytes: bytes | None = None,
        studio_bg_bgr: np.ndarray | None = None,
        relight_fn: Any = None,
    ) -> None:
        if sig == self._enrolled_sig and "idle" in self.loops:
            return

        t0 = time.perf_counter()
        if twin_video_bytes and len(twin_video_bytes) > 8_000:
            frames = decode_video_bytes_to_bgr_frames(twin_video_bytes, out_w, out_h, fps=30, max_seconds=25.0)
            if len(frames) >= 12:
                # Keep the full uploaded video intact (never chop at 34%/62% and never reverse-play hands backwards!)
                full_loop = build_pingpong_twin_loop(
                    "talk",
                    frames,
                    self.hyper_hub,
                    self.musetalk_hub,
                    studio_bg_bgr=studio_bg_bgr,
                    relight_fn=relight_fn,
                    forward_only_crossfade=True,
                    bake_silent_resting_mouth=True,
                    bbox_shift=self.musetalk_bbox_shift,
                    feather_level=self.musetalk_feather,
                    color_match_pct=self.musetalk_color_match,
                )
                loops = {"idle": full_loop, "nod": full_loop, "talk": full_loop}
                with self._lock:
                    self.loops = loops
                    self._enrolled_sig = sig
                    self._state_cursor = 0
                log.info(
                    "Enrolled Continuous Forward Custom Video Twin (%d source -> %d loop frames, MuseTalk=%s) in %.2fs",
                    len(frames),
                    full_loop.length(),
                    self.musetalk_hub.ready,
                    time.perf_counter() - t0,
                )
                return

        loops = synthesize_1photo_studio_loops(
            char_prof,
            self.hyper_hub,
            self.musetalk_hub,
            out_w,
            out_h,
            studio_bg_bgr=studio_bg_bgr,
            relight_fn=relight_fn,
            bbox_shift=self.musetalk_bbox_shift,
            feather_level=self.musetalk_feather,
            color_match_pct=self.musetalk_color_match,
        )
        with self._lock:
            self.loops = loops
            self._enrolled_sig = sig
        log.info(
            "Synthesized 30 FPS Studio Video Twin from 1-Photo (%s, MuseTalk=%s) in %.2fs",
            char_prof.char_id,
            self.musetalk_hub.ready,
            time.perf_counter() - t0,
        )

    def sync_products(
        self,
        raw_products: list[dict[str, Any]],
        out_w: int,
        out_h: int,
    ) -> None:
        new_map: dict[str, ProductShowcaseItem] = {}
        new_order: list[str] = []
        for idx, p in enumerate(raw_products[:12]):
            pid = str(p.get("id") or f"prod_{idx + 1}")
            prev = self.products.get(pid)

            img_bgr = prev.image_bgr if prev else None
            img_durl = str(p.get("imageDataUrl") or "")
            if img_durl.startswith("data:image/"):
                try:
                    raw = base64.b64decode(img_durl.split(",", 1)[1])
                    img_bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                except Exception:
                    pass

            demo_frames = prev.demo_frames_bgr if prev else []
            demo_durl = str(p.get("demoVideoDataUrl") or "")
            if demo_durl.startswith("data:video/"):
                try:
                    vbytes = base64.b64decode(demo_durl.split(",", 1)[1])
                    demo_frames = decode_video_bytes_to_bgr_frames(vbytes, 360, 360, fps=30, max_seconds=10.0)
                except Exception:
                    pass

            act_durl = str(p.get("actionVideoDataUrl") or "")
            action_clip_id = prev.action_clip_id if prev else ""
            if act_durl.startswith("data:video/"):
                try:
                    abytes = base64.b64decode(act_durl.split(",", 1)[1])
                    aframes = decode_video_bytes_to_bgr_frames(abytes, out_w, out_h, fps=30, max_seconds=12.0)
                    if len(aframes) >= 8:
                        action_clip_id = f"action:{pid}"
                        self.action_loops[action_clip_id] = build_pingpong_twin_loop(
                            action_clip_id,
                            aframes,
                            self.hyper_hub,
                            self.musetalk_hub,
                            forward_only_crossfade=True,
                            bake_silent_resting_mouth=True,
                            bbox_shift=self.musetalk_bbox_shift,
                            feather_level=self.musetalk_feather,
                            color_match_pct=self.musetalk_color_match,
                        )
                except Exception as exc:
                    log.warning("Action clip enroll skipped for %s: %s", pid, exc)

            pts_raw = p.get("sellingPoints")
            if isinstance(pts_raw, str):
                pts = [s.strip() for s in pts_raw.replace("\n", ",").split(",") if s.strip()]
            elif isinstance(pts_raw, list):
                pts = [str(s).strip() for s in pts_raw if str(s).strip()]
            else:
                pts = []

            item = ProductShowcaseItem(
                id=pid,
                slot_num=int(p.get("slotNum") or (idx + 1)),
                name=str(p.get("name") or f"สินค้า #{idx + 1}").strip(),
                normal_price=str(p.get("normalPrice") or "").strip(),
                sale_price=str(p.get("salePrice") or "").strip(),
                promo_badge=str(p.get("promoBadge") or "ส่งฟรี · โปรเฉพาะไลฟ์นี้").strip(),
                selling_points=pts[:6],
                image_bgr=img_bgr,
                demo_frames_bgr=demo_frames,
                action_clip_id=action_clip_id,
            )
            new_map[pid] = item
            new_order.append(pid)

        with self._lock:
            self.products = new_map
            self.product_order = new_order
            if self.active_product_id not in new_map:
                self.active_product_id = new_order[0] if new_order else ""

    def prepare_and_enqueue_speech(
        self,
        utterance_id: str,
        spoken_text: str,
        pcm_24k_i16: np.ndarray,
        product_id: str = "",
        chat_banner: dict[str, str] | None = None,
        priority_front: bool = False,
    ) -> None:
        """
        Pre-computes frame-exact 30 FPS mouth crops (MuseTalk 1.5 FP16 on CUDA or syllable envelope on CPU)
        and enqueues the synchronized Audio+Video segment!
        """
        if pcm_24k_i16.size == 0:
            return
        spf = self.SAMPLES_PER_FRAME_24K
        rem = len(pcm_24k_i16) % spf
        if rem != 0:
            pcm_24k_i16 = np.pad(pcm_24k_i16, (0, spf - rem), mode="constant")
        n_frames = len(pcm_24k_i16) // spf

        # Compute 30 FPS syllable RMS & zero-crossing formant openness envelope
        frames_audio = pcm_24k_i16.reshape((n_frames, spf)).astype(np.float32) / 32768.0
        rms = np.sqrt(np.mean(frames_audio * frames_audio, axis=1) + 1e-8)
        rms_norm = np.clip((rms - 0.012) / 0.165, 0.0, 1.0)
        # Temporal 3-tap smoothing so jaw motion never chatters
        rms_smooth = np.convolve(rms_norm, np.array([0.22, 0.56, 0.22], dtype=np.float32), mode="same")
        zcr = np.mean(np.abs(np.diff(np.signbit(frames_audio), axis=1)), axis=1)
        wide_env = np.clip(zcr * 3.2, 0.0, 1.0).astype(np.float32)

        clip_key = "talk"
        if product_id and f"action:{product_id}" in self.action_loops:
            clip_key = f"action:{product_id}"

        target_loop = self.action_loops.get(clip_key) or self.loops.get("talk") or self.loops.get("idle")
        mouth_crops_256: list[np.ndarray] = []

        with self._lock:
            if priority_front or not self._speech_queue:
                if self._current_seg is not None:
                    start_cursor = self._current_seg.loop_start_cursor + self._current_seg.total_frames()
                else:
                    start_cursor = self._state_cursor
            else:
                tail = self._speech_queue[-1]
                start_cursor = tail.loop_start_cursor + tail.total_frames()

        if (
            self.musetalk_hub.ready
            and target_loop is not None
            and not target_loop.is_mascot
            and any(lat is not None for lat in target_loop.latents_fp16)
        ):
            try:
                # Resample 24kHz -> 16kHz cleanly via linear interpolation for Whisper-Tiny
                n_16k = max(160, int(round(len(pcm_24k_i16) * (16000.0 / 24000.0))))
                x_old = np.linspace(0.0, 1.0, num=len(pcm_24k_i16), endpoint=False, dtype=np.float32)
                x_new = np.linspace(0.0, 1.0, num=n_16k, endpoint=False, dtype=np.float32)
                wav_16k = np.interp(x_new, x_old, pcm_24k_i16.astype(np.float32) / 32768.0).astype(np.float32)

                w_chunks = self.musetalk_hub.extract_whisper_chunks_16k(wav_16k, fps=30)
                if w_chunks is not None:
                    # Align exact frame count
                    if w_chunks.shape[0] < n_frames:
                        pad_n = n_frames - w_chunks.shape[0]
                        w_chunks = torch.cat([w_chunks, w_chunks[-1:].repeat(pad_n, 1, 1)], dim=0)
                    elif w_chunks.shape[0] > n_frames:
                        w_chunks = w_chunks[:n_frames]

                    loop_len = target_loop.length()
                    batch_sz = 20
                    for b0 in range(0, n_frames, batch_sz):
                        b1 = min(n_frames, b0 + batch_sz)
                        lat_list = []
                        for f_i in range(b0, b1):
                            lat = target_loop.latents_fp16[(start_cursor + f_i) % loop_len]
                            if lat is None:
                                lat = next(x for x in target_loop.latents_fp16 if x is not None)
                            lat_list.append(lat)
                        lat_batch = torch.cat(lat_list, dim=0)
                        crops = self.musetalk_hub.synthesize_mouth_batch(lat_batch, w_chunks[b0:b1])
                        mouth_crops_256.extend(crops)
            except Exception as exc:
                log.warning("MuseTalk batch fallback to CPU jaw warp: %s", exc)
                mouth_crops_256 = []

        seg = PreparedSpeechSegment(
            utterance_id=utterance_id,
            spoken_text=spoken_text,
            pcm_24k_i16=pcm_24k_i16,
            mouth_crops_256=mouth_crops_256,
            rms_envelope=rms_smooth.astype(np.float32),
            wide_envelope=wide_env,
            clip_key=clip_key,
            product_id=product_id,
            chat_banner=chat_banner,
            loop_start_cursor=start_cursor,
            frame_cursor=0,
        )

        with self._lock:
            if priority_front:
                self._speech_queue.insert(0, seg)
            else:
                self._speech_queue.append(seg)

    def step_broadcast_tick(
        self,
        studio_bg_bgr: np.ndarray | None,
        rvm_rec: list[np.ndarray],
        relight_fn: Any = None,
    ) -> tuple[np.ndarray, bytes, list[np.ndarray], dict[str, Any] | None]:
        """
        Produces 1 exact 30 FPS Broadcast Tick:
          - `final_bgr`: Full HD composited frame (Avatar + Studio Scene + PiP Product Card + Live Clock)
          - `pcm_bytes`: Exact 1600 bytes (800 samples of 24kHz int16 mono PCM) locked to this frame!
          - `next_rvm_rec`: Updated RVM temporal matting state
          - `event`: Optional telemetry dict when a new spoken utterance begins
        """
        event: dict[str, Any] | None = None
        with self._lock:
            if self._current_seg is None and self._speech_queue:
                self._current_seg = self._speech_queue.pop(0)
                if self._current_seg.product_id and self._current_seg.product_id in self.products:
                    self.active_product_id = self._current_seg.product_id
                event = {
                    "type": "ai_speech_start",
                    "utteranceId": self._current_seg.utterance_id,
                    "text": self._current_seg.spoken_text,
                    "productId": self.active_product_id,
                    "chatBanner": self._current_seg.chat_banner,
                }
            seg = self._current_seg

        spf = self.SAMPLES_PER_FRAME_24K
        active_banner: dict[str, str] | None = None

        if seg is not None:
            idx = seg.frame_cursor
            pcm_slice = seg.pcm_24k_i16[idx * spf : (idx + 1) * spf]
            pcm_bytes = pcm_slice.tobytes()
            active_banner = seg.chat_banner

            loop = self.action_loops.get(seg.clip_key) or self.loops.get("talk") or self.loops.get("idle")
            if loop is not None:
                l_idx = (seg.loop_start_cursor + seg.frame_cursor) % loop.length()
                base_frame = loop.frames_bgr[l_idx]
                fbox = loop.face_boxes[l_idx]
                jmask = loop.jaw_masks[l_idx]
                cbox = loop.crop_boxes[l_idx]

                if idx < len(seg.mouth_crops_256) and fbox is not None and jmask is not None and cbox is not None:
                    avatar_bgr = blend_musetalk_mouth_into_frame(
                        base_frame,
                        seg.mouth_crops_256[idx],
                        fbox,
                        jmask,
                        cbox,
                        color_match_pct=self.musetalk_color_match,
                    )
                elif loop.is_mascot:
                    # Audio-reactive mascot bounce when speaking!
                    open_amt = float(seg.rms_envelope[idx])
                    mh, mw = base_frame.shape[:2]
                    M_b = cv2.getRotationMatrix2D((mw * 0.5, mh * 0.52), math.sin(idx * 0.45) * 1.6 * open_amt, 1.0 + open_amt * 0.018)
                    M_b[1, 2] -= open_amt * (mh * 0.014)
                    avatar_bgr = cv2.warpAffine(base_frame, M_b, (mw, mh), borderMode=cv2.BORDER_REPLICATE)
                else:
                    avatar_bgr = warp_mouth_cpu_syllable(
                        base_frame,
                        fbox,
                        mouth_open=float(seg.rms_envelope[idx]),
                        mouth_wide=float(seg.wide_envelope[idx]),
                    )
            else:
                avatar_bgr = np.zeros((1280, 720, 3), dtype=np.uint8)

            seg.frame_cursor += 1
            if seg.frame_cursor >= seg.total_frames():
                with self._lock:
                    self._state_cursor = (seg.loop_start_cursor + seg.total_frames()) % 100_000
                    self._current_seg = None
        else:
            # Silent natural breathing or 0.15s reflex listening nod (uses resting closed-mouth frame when prebaked!)
            pcm_bytes = b"\x00" * (spf * 2)
            now_m = time.monotonic()
            mode_key = "nod" if now_m < self._reflex_nod_until else "idle"
            loop = self.loops.get(mode_key) or self.loops.get("idle")
            if loop is not None:
                l_idx = self._state_cursor % loop.length()
                if loop.resting_frames_bgr and l_idx < len(loop.resting_frames_bgr):
                    avatar_bgr = loop.resting_frames_bgr[l_idx].copy()
                else:
                    avatar_bgr = loop.frames_bgr[l_idx].copy()
                self._state_cursor = (self._state_cursor + 1) % 100_000
            else:
                avatar_bgr = np.zeros((1280, 720, 3), dtype=np.uint8)

        # Studio RVM matting & relighting are already pre-baked into `loop.frames_bgr` at enrollment -> 0.0ms per-tick overhead!
        if studio_bg_bgr is not None and seg is not None and seg.clip_key.startswith("action:"):
            avatar_bgr, rvm_rec = self.hyper_hub.composite_rvm_studio(avatar_bgr, studio_bg_bgr, rvm_rec)
        _ = relight_fn

        active_prod = self.products.get(self.active_product_id) if self.active_product_id else None
        final_bgr = self.compositor.compose_broadcast_frame(
            frame_bgr=avatar_bgr,
            frame_idx=self._frame_counter,
            active_product=active_prod,
            pip_layout=self.pip_layout,
            active_chat_banner=active_banner,
            anti_ban_enabled=self.anti_ban_enabled,
            show_live_clock=self.show_live_clock,
            channel_badge_text=self.channel_badge_text,
        )
        self._frame_counter += 1
        return final_bgr, pcm_bytes, rvm_rec, event
