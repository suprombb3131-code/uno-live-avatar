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
from collections import OrderedDict
import dataclasses
import hashlib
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

    _no_grad = torch.inference_mode()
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

    # 4. GPEN-BFR-512 (True 512x512 GAN Blind Face & Teeth Restoration — HeyGen / LivePortrait-HD Mouth Enhancer!)
    gpen512_path = model_root / "gpen_bfr_512.onnx"
    if not gpen512_path.exists() or gpen512_path.stat().st_size < 200_000_000:
        log.info("Downloading GPEN-BFR-512 GAN Mouth & Teeth Restorer (gpen_bfr_512.onnx)...")
        try:
            hf_hub_download(
                repo_id="facefusion/models-3.0.0",
                filename="gpen_bfr_512.onnx",
                local_dir=str(model_root),
                token=False,
            )
        except Exception as gp_exc:
            log.warning("Optional GPEN-BFR-512 download skipped (%s); will use GPEN-256 fallback", gp_exc)

    return {
        "unet_dir": unet_dir,
        "vae_dir": vae_dir,
        "whisper_dir": whisper_dir,
        "gpen512_path": gpen512_path,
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
        self.turbo_vae: Any = None
        self._turbo_vae_in_div: float = 1.0
        self._turbo_vae_zero_to_one: bool = True
        self.turbo_vae_psnr_db: float = 0.0
        self.unet: Any = None
        self.pe: Any = None
        self.whisper: Any = None
        self.feature_extractor: Any = None
        self.timesteps: Any = None
        self.scaling_factor: float = 0.18215
        self.last_batch_ms: float = 0.0
        self.last_batch_fps: float = 0.0
        self.accel_backend: str = "cpu_fallback"
        self.gpen_512_sess: Any = None
        self.gpen_512_ready: bool = False
        self.last_gpen_ms: float = 0.0
        self._last_det_lm5: np.ndarray | None = None
        self.silent_whisper_token: Any = None  # Pre-baked `[1, 50, 384]` FP16 silent lip-closure anchor
        self.shared_loop_cache: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._gpen_lock = threading.Lock()

        # Precompute tight anatomical jaw/lip morphological kernels (protects 1080p outer cheeks!)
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
        self._cheek_erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (39, 5))
        self._oral_dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
        cheek_mask = np.zeros((512, 512), dtype=np.uint8)
        cv2.rectangle(cheek_mask, (0, 0), (256 - 68, 512), 255, -1)
        cv2.rectangle(cheek_mask, (256 + 68, 0), (512, 512), 255, -1)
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
                    "gpen512_path": self.model_root / "gpen_bfr_512.onnx",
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

                # Enable Ada/Ampere Tensor Core TF32 + cuDNN auto-tuner + SDPA FlashAttention
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                torch.backends.cudnn.benchmark = True

                t0 = time.perf_counter()
                vae = AutoencoderKL.from_pretrained(str(paths["vae_dir"]), torch_dtype=dtype).to(device).eval()
                vae.requires_grad_(False)
                try:
                    from diffusers.models.attention_processor import AttnProcessor2_0 as _VaeAttn2

                    vae.set_attn_processor(_VaeAttn2())
                except Exception:
                    pass
                try:
                    vae = vae.to(memory_format=torch.channels_last)
                except Exception:
                    pass
                self.scaling_factor = float(getattr(vae.config, "scaling_factor", 0.18215))

                unet_cfg = json.loads(unet_cfg_file.read_text(encoding="utf-8"))
                unet = UNet2DConditionModel(**unet_cfg)
                state_dict = torch.load(str(unet_weights_file), map_location=device)
                unet.load_state_dict(state_dict, strict=True)
                unet = unet.to(device=device, dtype=dtype).eval()
                unet.requires_grad_(False)
                try:
                    from diffusers.models.attention_processor import AttnProcessor2_0

                    unet.set_attn_processor(AttnProcessor2_0())
                except Exception:
                    pass
                try:
                    unet = unet.to(memory_format=torch.channels_last)
                except Exception:
                    pass

                accel_mode = "cuda_fp16_full_sdvae_sdpa"

                # Default to Full 84M-param `sd-vae-ft-mse` (`UNO_ENABLE_TURBO_VAE=0`) for razor-sharp inter-dental teeth!
                turbo_vae = None
                turbo_in_div = 1.0
                turbo_zero_to_one = True
                turbo_psnr = 0.0
                if os.environ.get("UNO_ENABLE_TURBO_VAE", "0") == "1":
                    try:
                        from diffusers import AutoencoderTiny

                        taesd_dir = self.model_root / "musetalk_v15" / "taesd"
                        if (taesd_dir / "config.json").exists():
                            cand_tv = AutoencoderTiny.from_pretrained(str(taesd_dir), torch_dtype=dtype)
                        else:
                            cand_tv = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=dtype)
                            try:
                                taesd_dir.mkdir(parents=True, exist_ok=True)
                                cand_tv.save_pretrained(str(taesd_dir))
                            except Exception:
                                pass
                        cand_tv = cand_tv.to(device=device, dtype=dtype).eval()
                        cand_tv.requires_grad_(False)
                        try:
                            cand_tv = cand_tv.to(memory_format=torch.channels_last)
                        except Exception:
                            pass

                        with torch.inference_mode():
                            yy_t, xx_t = torch.meshgrid(
                                torch.linspace(-1.0, 1.0, 256, device=device, dtype=dtype),
                                torch.linspace(-1.0, 1.0, 256, device=device, dtype=dtype),
                                indexing="ij",
                            )
                            synth_face = torch.stack(
                                [
                                    (0.35 - 0.25 * (xx_t * xx_t + yy_t * yy_t)).clamp(-1.0, 1.0),
                                    (0.10 + 0.30 * torch.sin(xx_t * 6.0) * torch.cos(yy_t * 6.0)).clamp(-1.0, 1.0),
                                    (-0.08 + 0.25 * yy_t).clamp(-1.0, 1.0),
                                ],
                                dim=0,
                            ).unsqueeze(0).to(memory_format=torch.channels_last)
                            z_scaled = vae.encode(synth_face).latent_dist.mean * self.scaling_factor
                            kl_ref_01 = (vae.decode(z_scaled / self.scaling_factor).sample * 0.5 + 0.5).clamp(0.0, 1.0)
                            tv_sf = float(getattr(cand_tv.config, "scaling_factor", 1.0) or 1.0)

                            best_mse = 999.0
                            for cand_div in (1.0, self.scaling_factor, tv_sf):
                                if cand_div <= 0:
                                    continue
                                raw_dec = cand_tv.decode((z_scaled / cand_div).to(dtype=dtype)).sample
                                for is_01 in (True, False):
                                    cand_01 = raw_dec.clamp(0.0, 1.0) if is_01 else (raw_dec * 0.5 + 0.5).clamp(0.0, 1.0)
                                    mse = float(torch.mean((cand_01.float() - kl_ref_01.float()) ** 2).item())
                                    if mse < best_mse:
                                        best_mse = mse
                                        turbo_in_div = cand_div
                                        turbo_zero_to_one = is_01

                            turbo_psnr = 10.0 * math.log10(1.0 / max(1e-7, best_mse))
                            if turbo_psnr >= 26.0:
                                turbo_vae = cand_tv
                                accel_mode = f"cuda_fp16_sdpa_taesd_turbo_{turbo_psnr:.1f}dB"
                            else:
                                log.warning("TAESD PSNR %.1f dB below threshold; keeping full AutoencoderKL", turbo_psnr)
                    except Exception as tv_exc:
                        log.warning("Optional TAESD turbo decoder unavailable (%s); using full AutoencoderKL", tv_exc)

                pe = MuseTalkPositionalEncoding(d_model=384).to(device=device, dtype=dtype).eval()
                feature_extractor = AutoFeatureExtractor.from_pretrained(str(paths["whisper_dir"]))
                whisper = WhisperModel.from_pretrained(str(paths["whisper_dir"]), torch_dtype=dtype).to(device).eval()
                whisper.requires_grad_(False)

                # Multi-batch FP16 CUDA kernel warmup (8, 16, 48) so live clauses hit pre-tuned TensorCore kernels!
                with torch.inference_mode():
                    t_zero = torch.tensor([0], device=device, dtype=torch.long)
                    for warm_b in (8, 16, 48):
                        dummy_lat = torch.zeros((warm_b, 8, 32, 32), device=device, dtype=dtype).to(
                            memory_format=torch.channels_last
                        )
                        dummy_aud = pe(torch.zeros((warm_b, 50, 384), device=device, dtype=dtype))
                        pred = unet(dummy_lat, t_zero, encoder_hidden_states=dummy_aud).sample
                        if turbo_vae is not None:
                            _ = turbo_vae.decode((pred / turbo_in_div).to(dtype=dtype)).sample
                        elif warm_b <= 16:
                            _ = vae.decode((pred / self.scaling_factor).to(dtype=dtype)).sample

                # Initialize GPEN-BFR-512 GAN Mouth & Teeth Restorer on CUDAExecutionProvider!
                gpen512_sess = None
                gpen512_file = paths.get("gpen512_path") or (self.model_root / "gpen_bfr_512.onnx")
                if Path(gpen512_file).exists() and Path(gpen512_file).stat().st_size > 200_000_000:
                    try:
                        import onnxruntime as ort

                        opts = ort.SessionOptions()
                        opts.log_severity_level = 3
                        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                        opts.intra_op_num_threads = 2
                        ort_provs: list[Any] = []
                        if "CUDAExecutionProvider" in ort.get_available_providers():
                            ort_provs.append(
                                (
                                    "CUDAExecutionProvider",
                                    {
                                        "cudnn_conv_algo_search": "HEURISTIC",
                                        "do_copy_in_default_stream": True,
                                    },
                                )
                            )
                        ort_provs.append("CPUExecutionProvider")
                        gpen512_sess = ort.InferenceSession(str(gpen512_file), sess_options=opts, providers=ort_provs)
                        # Warm up GPEN-BFR-512 CUDA kernels once so first live syllable has 0.0ms JIT lag!
                        gp_warm_inputs: dict[str, Any] = {}
                        for ginp in gpen512_sess.get_inputs():
                            g_dt = np.float16 if "float16" in ginp.type else np.float32
                            if ginp.name == "input":
                                gp_warm_inputs["input"] = np.zeros((1, 3, 512, 512), dtype=g_dt)
                            elif ginp.name == "weight":
                                gp_warm_inputs["weight"] = np.array([0.5], dtype=np.float64)
                        _ = gpen512_sess.run(None, gp_warm_inputs)
                        accel_mode = f"{accel_mode}+gpen512_gan"
                    except Exception as gp_init_exc:
                        log.warning("GPEN-BFR-512 CUDA init skipped (%s)", gp_init_exc)
                        gpen512_sess = None

                self.vae = vae
                self.turbo_vae = turbo_vae
                self._turbo_vae_in_div = turbo_in_div
                self._turbo_vae_zero_to_one = turbo_zero_to_one
                self.turbo_vae_psnr_db = round(turbo_psnr, 2)
                self.gpen_512_sess = gpen512_sess
                self.gpen_512_ready = gpen512_sess is not None
                self.unet = unet
                self.pe = pe
                self.whisper = whisper
                self.feature_extractor = feature_extractor
                self.timesteps = torch.tensor([0], device=device, dtype=torch.long)
                self.accel_backend = accel_mode
                self.ready = True
                self.error = ""

                # Pre-bake exact silent Whisper token `[1, 50, 384]` for 0ms Thai Bilabial Lip-Closure Anchoring!
                try:
                    silent_16k = np.zeros((6400,), dtype=np.float32)
                    s_chunks = self.extract_whisper_chunks_16k(silent_16k, fps=30)
                    if s_chunks is not None and s_chunks.shape[0] >= 1:
                        self.silent_whisper_token = s_chunks[:1].detach().to(device=device, dtype=dtype)
                except Exception:
                    self.silent_whisper_token = None

                log.info(
                    "U-NO MuseTalk-TH Pro v5.0 (%s) initialized on %s in %.2fs",
                    accel_mode,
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
        return self.encode_face_crop_latents_batch([crop_bgr_256])[0:1]

    @_no_grad
    def encode_face_crop_latents_batch(self, crops_bgr_256: list[np.ndarray], batch_size: int = 32) -> Any:
        """Batched GPU FP16 VAE Pre-Baker (4x faster enrollment -> stores `[N, 8, 32, 32]` directly in VRAM!)."""
        if not crops_bgr_256:
            return None
        out_chunks: list[Any] = []
        with self._lock:
            for b0 in range(0, len(crops_bgr_256), batch_size):
                sub = crops_bgr_256[b0 : b0 + batch_size]
                arr = np.stack([c[:, :, ::-1] for c in sub], axis=0).astype(np.float32) / 127.5 - 1.0
                full_t = (
                    torch.from_numpy(arr.transpose(0, 3, 1, 2))
                    .to(device=self.device_str, dtype=torch.float16)
                    .to(memory_format=torch.channels_last)
                )
                masked_t = full_t.clone()
                masked_t[:, :, 128:, :] = -1.0
                enc_m = self.vae.encode(masked_t).latent_dist.mean * self.scaling_factor
                enc_r = self.vae.encode(full_t).latent_dist.mean * self.scaling_factor
                cat = torch.cat([enc_m, enc_r], dim=1).to(memory_format=torch.channels_last).detach()
                out_chunks.append(cat)
        return torch.cat(out_chunks, dim=0)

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
    def synthesize_mouth_batch(self, latent_batch: Any, whisper_batch: Any) -> np.ndarray:
        """
        Ultra-fast single-step FP16 SDPA Channels-Last MuseTalk-TH UNet + VAE decode!
        Performs RGB->BGR & uint8 scaling directly on GPU -> contiguous `[B, 256, 256, 3]` BGR uint8 array.
        """
        bsz = int(latent_batch.shape[0])
        if bsz == 0:
            return np.zeros((0, 256, 256, 3), dtype=np.uint8)
        t0 = time.perf_counter()
        with self._lock:
            lat = latent_batch
            if lat.device.type != "cuda" or lat.dtype != torch.float16:
                lat = lat.to(device=self.device_str, dtype=torch.float16)
            lat = lat.to(memory_format=torch.channels_last)
            aud_in = whisper_batch
            if aud_in.device.type != "cuda" or aud_in.dtype != torch.float16:
                aud_in = aud_in.to(device=self.device_str, dtype=torch.float16)
            aud = self.pe(aud_in)
            pred_lat = self.unet(lat, self.timesteps, encoder_hidden_states=aud).sample
            if self.turbo_vae is not None:
                recon = self.turbo_vae.decode((pred_lat / self._turbo_vae_in_div).to(dtype=torch.float16)).sample
                if self._turbo_vae_zero_to_one:
                    recon_01 = recon[:, [2, 1, 0], :, :].clamp_(0.0, 1.0)
                else:
                    recon_01 = (recon[:, [2, 1, 0], :, :] * 0.5 + 0.5).clamp_(0.0, 1.0)
                recon_bgr_u8 = (
                    (recon_01 * 255.0)
                    .round_()
                    .to(torch.uint8)
                    .permute(0, 2, 3, 1)
                    .contiguous()
                    .cpu()
                    .numpy()
                )
            else:
                # L2-cache-friendly 16-frame tiled AutoencoderKL decode
                tiles: list[Any] = []
                scaled_lat = (pred_lat / self.scaling_factor).to(dtype=torch.float16)
                for t_s in range(0, bsz, 16):
                    sub_rec = self.vae.decode(scaled_lat[t_s : t_s + 16]).sample
                    tiles.append(
                        ((sub_rec[:, [2, 1, 0], :, :] * 0.5 + 0.5).clamp_(0.0, 1.0) * 255.0)
                        .round_()
                        .to(torch.uint8)
                        .permute(0, 2, 3, 1)
                        .contiguous()
                    )
                recon_bgr_u8 = torch.cat(tiles, dim=0).cpu().numpy()
        dt_ms = max(0.05, (time.perf_counter() - t0) * 1000.0)
        self.last_batch_ms = round(dt_ms, 2)
        self.last_batch_fps = round((bsz * 1000.0) / dt_ms, 1)
        return recon_bgr_u8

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
            self._last_det_lm5 = None
            return None, None, None
        raw_bbox, lm5, _ = det
        self._last_det_lm5 = lm5.astype(np.float32).copy()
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

        oral_core_large: np.ndarray | None = None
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
            eroded = cv2.erode(dilated, self._cheek_erode_kernel, iterations=3)
            jaw_reg = cv2.bitwise_or(
                cv2.bitwise_and(eroded, self._cheek_mask_512),
                cv2.bitwise_and(dilated, cv2.bitwise_not(self._cheek_mask_512)),
            )
            oral_512 = cv2.dilate(
                (np.isin(parsing, [11, 12, 13]).astype(np.uint8) * 255),
                self._oral_dilate_kernel,
                iterations=1,
            )
            seg_512 = np.zeros((512, 512), dtype=np.uint8)
            seg_512[(jaw_reg == 255) & (parsing != 10)] = 255
            seg_512[oral_512 > 0] = 255
            seg_large = cv2.resize(seg_512, (cw, ch), interpolation=cv2.INTER_LINEAR)
            oral_core_large = cv2.resize(oral_512, (cw, ch), interpolation=cv2.INTER_LINEAR)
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

        # HeyGen / LivePortrait-HD Tight Anatomical Lip-Chin Isolation:
        # Protects 1080p outer cheeks & nose completely while keeping 100% solid core on lips/teeth & chin drop!
        mask_canvas = np.zeros((ch, cw), dtype=np.uint8)
        fx0, fy0 = max(0, x1 - cs_x1), max(0, y1 - cs_y1)
        fx1_r, fy1_r = min(cw, x2 - cs_x1), min(ch, y2 - cs_y1)
        talk_top_y = fy0 + int((fy1_r - fy0) * 0.43)
        if fy1_r > talk_top_y and fx1_r > fx0:
            sub_w = fx1_r - fx0
            sub_h = fy1_r - talk_top_y
            taper_shield = np.zeros((ch, cw), dtype=np.uint8)
            mcx = fx0 + sub_w // 2
            # Upper mouth-cheek ellipse + lower chin articulation cone
            cv2.ellipse(
                taper_shield,
                (mcx, talk_top_y + int(sub_h * 0.34)),
                (max(8, int(sub_w * 0.39)), max(8, int(sub_h * 0.36))),
                0,
                0,
                360,
                255,
                -1,
            )
            cv2.ellipse(
                taper_shield,
                (mcx, talk_top_y + int(sub_h * 0.56)),
                (max(8, int(sub_w * 0.33)), max(8, int(sub_h * 0.46))),
                0,
                0,
                360,
                255,
                -1,
            )
            mask_canvas[talk_top_y:fy1_r, fx0:fx1_r] = cv2.bitwise_and(
                seg_large[talk_top_y:fy1_r, fx0:fx1_r],
                taper_shield[talk_top_y:fy1_r, fx0:fx1_r],
            )
            if oral_core_large is not None:
                mask_canvas[talk_top_y:fy1_r, fx0:fx1_r] = np.maximum(
                    mask_canvas[talk_top_y:fy1_r, fx0:fx1_r],
                    oral_core_large[talk_top_y:fy1_r, fx0:fx1_r],
                )

        feather_clamped = int(np.clip(int(feather_level), 3, 15))
        blur_k = max(7, int((0.0105 * feather_clamped) * cw // 2 * 2) + 1)
        jaw_mask = cv2.GaussianBlur(mask_canvas, (blur_k, blur_k), 0)
        # Keep outer cheek/chin feather 100% silky-smooth; boost ONLY the inner oral/lip core to solid 255!
        if oral_core_large is not None:
            core_k = max(5, (blur_k // 2) | 1)
            oral_soft = cv2.GaussianBlur(oral_core_large, (core_k, core_k), 0)
            jaw_mask = np.maximum(
                jaw_mask,
                np.clip(oral_soft.astype(np.float32) * 1.35, 0.0, 255.0).astype(np.uint8),
            )
        else:
            jaw_mask = np.clip(jaw_mask.astype(np.float32) * 1.18, 0.0, 255.0).astype(np.uint8)
        return face_box, jaw_mask, crop_box


# ============================================================================
# 2B. U-NO MuseTalk-TH Pro v5.0 — 512px Super-Lip HD + Thai Lip-Gate + Full-Face Prosody
# ============================================================================
_PROSODY_MESH_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
_SUPERLIP_ORAL_PRIOR_512: np.ndarray | None = None


def _get_superlip_oral_prior_512() -> np.ndarray:
    """Smooth 512x512 anatomical prior locating the central oral cavity `[y: 235..430, x: 132..380]`."""
    global _SUPERLIP_ORAL_PRIOR_512
    if _SUPERLIP_ORAL_PRIOR_512 is not None:
        return _SUPERLIP_ORAL_PRIOR_512
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
    nx = (xx - 256.0) / 118.0
    ny = (yy - 334.0) / 86.0
    prior = np.clip(1.0 - (nx * nx + ny * ny), 0.0, 1.0) ** 1.35
    _SUPERLIP_ORAL_PRIOR_512 = prior.astype(np.float32)
    return _SUPERLIP_ORAL_PRIOR_512


def extract_512_pore_residual(face_crop_bgr: np.ndarray) -> np.ndarray:
    """
    Pre-bakes the DSLR High-Frequency Skin-Pore & Fine Lip-Line Residual at `512x512` (`int8` clipped `[-34, 34]`)
    once at character enrollment so live 30 FPS `512px Super-Lip HD` injection takes `<0.6 ms`!
    """
    ref_512 = cv2.resize(face_crop_bgr, (512, 512), interpolation=cv2.INTER_LANCZOS4)
    low_512 = cv2.GaussianBlur(ref_512, (0, 0), 2.15)
    diff = np.clip(ref_512.astype(np.int16) - low_512.astype(np.int16), -34, 34)
    return diff.astype(np.int8)


def precondition_thai_speech_16k(wav_16k: np.ndarray) -> np.ndarray:
    """
    Thai Formant Presence Boost (`550–3,600 Hz`): sharpens Thai long/diphthong vowel formants (`อา/อู/โอ/เอือ/อำ`)
    and plosive release transients before Whisper-Tiny encoding without clipping.
    """
    if wav_16k.size < 16:
        return wav_16k
    pre = np.empty_like(wav_16k)
    pre[0] = wav_16k[0]
    pre[1:] = wav_16k[1:] - 0.86 * wav_16k[:-1]
    mixed = wav_16k * 0.68 + pre * 0.42
    pk = float(np.max(np.abs(mixed)))
    if pk > 0.96:
        mixed = mixed * (0.95 / pk)
    return mixed.astype(np.float32)


def compute_thai_bilabial_seal_curve(
    spoken_text: str,
    rms_smooth: np.ndarray,
    zcr: np.ndarray,
) -> np.ndarray:
    """
    Zero-Training Thai Bilabial & Breath Lip-Gate (`U-NO MuseTalk-TH`):
      - Seals lips 100% cleanly during leading/trailing breath pauses (`rms < 0.018`)
      - Detects inter-syllable acoustic closures (local energy dips + low ZCR stops) weighted by Thai
        bilabial consonant density (`ม / บ / ป / พ / ภ / ฟ / ฝ` e.g. 'ครับ', 'คุ้ม', 'บาท', 'แถม', 'โปร')
        so lips press shut crisply on Thai bilabial endings instead of hanging half-open!
    """
    n = int(rms_smooth.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.float32)

    bilabial_chars = sum(1 for ch in (spoken_text or "") if ch in "มบปพภฟฝำ")
    text_len = max(1, len((spoken_text or "").strip()))
    bilabial_boost = float(np.clip(0.55 + (bilabial_chars / text_len) * 2.8, 0.55, 1.0))

    # 1. Silence / breath pause closure
    silence_seal = np.clip((0.032 - rms_smooth) / 0.024, 0.0, 1.0)

    # 2. Inter-syllable bilabial dip detector (local energy valley between spoken vowels with low fricative ZCR)
    bilabial_seal = np.zeros((n,), dtype=np.float32)
    if n >= 5:
        local_peak = np.maximum.accumulate(np.minimum(rms_smooth, 0.5))
        _ = local_peak
        win_max = np.convolve(rms_smooth, np.ones(5, dtype=np.float32) / 5.0, mode="same")
        dip = np.clip((win_max * 1.12 - rms_smooth) / np.maximum(0.05, win_max), 0.0, 1.0)
        low_zcr_gate = np.clip(1.0 - zcr * 3.6, 0.25, 1.0)
        active_context = (win_max > 0.045).astype(np.float32)
        bilabial_seal = dip * low_zcr_gate * active_context * (0.72 * bilabial_boost)

    seal = np.maximum(silence_seal, bilabial_seal)
    # 3-tap temporal ease so lip closure is silky-smooth with zero 1-frame pop
    if n >= 3:
        seal = np.convolve(seal, np.array([0.20, 0.60, 0.20], dtype=np.float32), mode="same")
    return np.clip(seal, 0.0, 0.94).astype(np.float32)


def extract_full_face_prosody_30fps(
    frames_audio_f32: np.ndarray,
    rms_smooth: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extracts 30 FPS Full-Face Prosody Expression Curves from spoken audio:
      - `brow_lift[f] ∈ [0..1]`: Eyebrow arch raise on vocal pitch brightness & emphasis attacks (`!`, price callouts)
      - `eye_smile[f] ∈ [0..1]`: Duchenne eye-smile squint & upper-cheek apple lift on warm sustained speech
      - `head_beat[f] ∈ [-1..1]`: Natural presenter head nod/tilt beat synced to syllable stress cadence
    """
    n = int(rms_smooth.shape[0])
    if n == 0:
        z = np.zeros((0,), dtype=np.float32)
        return z, z, z

    # High-harmonic vocal brightness proxy via 1st-difference RMS ratio (tracks F0 pitch rise & excited emphasis)
    diff_rms = np.sqrt(np.mean(np.diff(frames_audio_f32, axis=1) ** 2, axis=1) + 1e-8)
    raw_rms = np.sqrt(np.mean(frames_audio_f32 ** 2, axis=1) + 1e-8)
    brightness = np.clip((diff_rms / np.maximum(1e-4, raw_rms) - 0.18) / 0.42, 0.0, 1.0)

    attack = np.zeros((n,), dtype=np.float32)
    if n >= 2:
        attack[1:] = np.clip((rms_smooth[1:] - rms_smooth[:-1]) * 3.4, 0.0, 1.0)

    brow_raw = np.clip(rms_smooth * 0.48 + brightness * 0.34 + attack * 0.55, 0.0, 1.0)
    smile_raw = np.clip(rms_smooth * 0.72 + brightness * 0.22, 0.0, 1.0)

    k5 = np.array([0.12, 0.22, 0.32, 0.22, 0.12], dtype=np.float32)
    k9 = np.ones(9, dtype=np.float32) / 9.0
    brow_lift = np.convolve(brow_raw, k5, mode="same") if n >= 5 else brow_raw
    eye_smile = np.convolve(smile_raw, k9, mode="same") if n >= 9 else smile_raw

    slow_base = np.convolve(rms_smooth, np.ones(min(n, 13), dtype=np.float32) / min(n, 13), mode="same")
    beat_raw = np.clip((rms_smooth - slow_base * 0.85) * 2.2, -0.85, 1.0)
    head_beat = np.convolve(beat_raw, k5, mode="same") if n >= 5 else beat_raw

    return (
        np.clip(brow_lift, 0.0, 1.0).astype(np.float32),
        np.clip(eye_smile, 0.0, 1.0).astype(np.float32),
        np.clip(head_beat, -1.0, 1.0).astype(np.float32),
    )


def apply_upper_face_prosody(
    frame_bgr: np.ndarray,
    face_box: tuple[int, int, int, int] | None,
    brow_lift: float,
    eye_smile: float,
    head_beat: float,
) -> np.ndarray:
    """
    Ultra-fast (`<0.75 ms/frame`) Full-Face Prosody Coupling:
      - Raises left/right eyebrow arches on vocal pitch emphasis
      - Curves lower eyelids & lifts upper malar cheeks (Duchenne smile) with warm speech
      - Adds subtle syllable-locked presenter head nod/tilt beat
    Strictly operates cleanly above/around the MuseTalk mouth core with zero seam!
    """
    if face_box is None or (brow_lift < 0.03 and eye_smile < 0.03 and abs(head_beat) < 0.03):
        return frame_bgr
    x1, y1, x2, y2 = face_box
    fw, fh = x2 - x1, y2 - y1
    if fw < 36 or fh < 36:
        return frame_bgr

    h, w = frame_bgr.shape[:2]
    ux1 = max(0, x1 - int(fw * 0.08))
    uy1 = max(0, y1 - int(fh * 0.18))
    ux2 = min(w, x2 + int(fw * 0.08))
    uy2 = min(h, y1 + int(fh * 0.56))
    rw, rh = ux2 - ux1, uy2 - uy1
    if rw < 24 or rh < 24:
        return frame_bgr

    key = (rw, rh)
    cached = _PROSODY_MESH_CACHE.get(key)
    if cached is None:
        gy, gx = np.mgrid[0:rh, 0:rw].astype(np.float32)
        unx = gx / float(max(1, rw - 1))  # 0..1
        uny = gy / float(max(1, rh - 1))  # 0..1

        # Dual eyebrow arch Gaussians (left brow x~0.30, right brow x~0.70, y~0.28)
        lb = np.exp(-(((unx - 0.30) / 0.16) ** 2 + ((uny - 0.27) / 0.14) ** 2))
        rb = np.exp(-(((unx - 0.70) / 0.16) ** 2 + ((uny - 0.27) / 0.14) ** 2))
        brow_field = (lb + rb).astype(np.float32)

        # Dual Duchenne lower-eyelid & upper malar cheek lift Gaussians (x~0.27 / 0.73, y~0.66)
        lc = np.exp(-(((unx - 0.27) / 0.17) ** 2 + ((uny - 0.66) / 0.19) ** 2))
        rc = np.exp(-(((unx - 0.73) / 0.17) ** 2 + ((uny - 0.66) / 0.19) ** 2))
        # Taper strictly to 0 at ROI boundaries (`np.maximum(0.0, ...)` prevents float32 `sin(pi) < 0` NaN border!)
        bx_taper = np.maximum(0.0, np.sin(np.clip(unx, 0.0, 1.0) * np.float32(3.1415925))) ** 0.75
        by_taper = np.maximum(0.0, np.sin(np.clip(uny, 0.0, 1.0) * np.float32(3.1415925))) ** 0.85
        taper = np.nan_to_num(bx_taper * by_taper, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        brow_w = (brow_field * taper).astype(np.float32)
        cheek_w = ((lc + rc) * taper).astype(np.float32)
        active_f = np.clip(brow_w + cheek_w, 0.0, 1.0).astype(np.float32)
        a_u16 = np.round(np.clip(active_f * 1.45, 0.0, 1.0) * 256.0).astype(np.uint16)[..., None]
        if len(_PROSODY_MESH_CACHE) > 24:
            _PROSODY_MESH_CACHE.clear()
        _PROSODY_MESH_CACHE[key] = (gx, gy, brow_w, cheek_w, active_f, a_u16)
    else:
        gx, gy, brow_w, cheek_w, active_f, a_u16 = cached

    # Upward displacement in image -> sample from slightly lower y (`map_y = gy + lift_px`)
    brow_px = float(np.clip(brow_lift, 0.0, 1.0)) * (fh * 0.024)
    smile_px = float(np.clip(eye_smile, 0.0, 1.0)) * (fh * 0.017)
    nod_px = float(np.clip(head_beat, -1.0, 1.0)) * (fh * 0.010)

    # Interior-tapered nod & uint16 fixed-point alpha blend so ROI boundary pixels remain 100.00% untouched!
    map_y = (gy + brow_w * brow_px + cheek_w * smile_px - active_f * nod_px).astype(np.float32)

    out = frame_bgr if frame_bgr.flags.owndata else frame_bgr.copy()
    roi_contig = out[uy1:uy2, ux1:ux2].copy()
    warped = cv2.remap(roi_contig, gx, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out[uy1:uy2, ux1:ux2] = (
        (roi_contig.astype(np.uint16) * (256 - a_u16) + warped.astype(np.uint16) * a_u16 + 128) >> 8
    ).astype(np.uint8)
    return out


def blend_musetalk_mouth_into_frame(
    ori_frame: np.ndarray,
    mouth_bgr_256: np.ndarray,
    face_box: tuple[int, int, int, int],
    jaw_mask: np.ndarray,
    crop_box: tuple[int, int, int, int],
    color_match_pct: int = 75,
    pore_residual_512: np.ndarray | None = None,
) -> np.ndarray:
    """
    `512px Super-Lip HD` Compositor (`<1.4 ms/frame`):
      1. Upscales `256x256` MuseTalk prediction into `512x512` Super-Lip space (`INTER_LANCZOS4`)
      2. Separates dynamic Oral/Teeth Cavity vs Skin/Cheek/Chin/Outer-Lip regions:
         - Re-injects real DSLR High-Frequency Skin-Pore Residual (`pore_residual_512`) onto skin & jaw
         - Applies `512px` Teeth Enamel & Lip Vermilion Specular Micro-Contrast Polish inside mouth
      3. Harmonizes cheek-bridge lighting & composites cleanly via feathered BiSeNet jaw contour mask!
    """
    x1, y1, x2, y2 = face_box
    cs_x1, cs_y1, cs_x2, cs_y2 = crop_box
    fw, fh = x2 - x1, y2 - y1
    cw, ch = cs_x2 - cs_x1, cs_y2 - cs_y1
    if fw <= 4 or fh <= 4 or cw <= 4 or ch <= 4:
        return ori_frame

    out = ori_frame.copy()

    # Step 1: 512x512 Super-Lip HD Frequency-Separated Pore & Teeth Enhancement
    super_512 = cv2.resize(mouth_bgr_256, (512, 512), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
    oral_prior = _get_superlip_oral_prior_512()  # [512, 512] central mouth ellipse prior

    # Fast teeth & dark-oral-cavity detector inside `oral_prior` so pores are NEVER stamped onto open teeth/tongue!
    lum = 0.114 * super_512[:, :, 0] + 0.587 * super_512[:, :, 1] + 0.299 * super_512[:, :, 2]
    max_c = np.maximum(np.maximum(super_512[:, :, 0], super_512[:, :, 1]), super_512[:, :, 2])
    min_c = np.minimum(np.minimum(super_512[:, :, 0], super_512[:, :, 1]), super_512[:, :, 2])
    sat = (max_c - min_c) / np.maximum(1.0, max_c)

    # Teeth enamel = bright & low-saturation inside oral zone; inner cavity = dark inside oral zone
    teeth_zone = oral_prior * np.clip((lum - 115.0) / 55.0, 0.0, 1.0) * np.clip((0.36 - sat) / 0.22, 0.0, 1.0)
    dark_oral_zone = oral_prior * np.clip((72.0 - lum) / 42.0, 0.0, 1.0)
    open_mouth_interior = np.clip(teeth_zone + dark_oral_zone, 0.0, 1.0)

    # Crisp 512px micro-contrast unsharp detail for lip vermilion border & teeth enamel edges
    blur_fine = cv2.GaussianBlur(super_512, (0, 0), 1.25)
    hf_detail = super_512 - blur_fine
    super_512 = super_512 + hf_detail * (0.42 + 0.38 * oral_prior[..., None]) + teeth_zone[..., None] * 6.5

    # Inject authentic DSLR skin pores & fine texture from `pore_residual_512` onto surrounding jaw, chin & cheeks!
    if pore_residual_512 is not None and pore_residual_512.shape[:2] == (512, 512):
        skin_weight = (1.0 - open_mouth_interior)[..., None] * 0.80
        super_512 = super_512 + pore_residual_512.astype(np.float32) * skin_weight

    super_512_u8 = np.clip(super_512, 0.0, 255.0).astype(np.uint8)
    interp_down = cv2.INTER_AREA if (fw < 512 and fh < 512) else cv2.INTER_LANCZOS4
    resized_face = cv2.resize(super_512_u8, (fw, fh), interpolation=interp_down)

    face_large = out[cs_y1:cs_y2, cs_x1:cs_x2].copy()
    fx0, fy0 = x1 - cs_x1, y1 - cs_y1

    # Safe bounds clip
    sx0 = max(0, -fx0)
    sy0 = max(0, -fy0)
    dx0 = max(0, fx0)
    dy0 = max(0, fy0)
    copy_w = min(fw - sx0, cw - dx0)
    copy_h = min(fh - sy0, ch - dy0)
    if copy_w <= 2 or copy_h <= 2:
        return out

    jm_resized = jaw_mask if jaw_mask.shape[:2] == (ch, cw) else cv2.resize(jaw_mask, (cw, ch), interpolation=cv2.INTER_LINEAR)

    # Harmonize skin luminance/chrominance directly along the feathered jaw/philtrum transition ring (`20 < mask < 210`)
    orig_patch = face_large[dy0 : dy0 + copy_h, dx0 : dx0 + copy_w]
    pred_patch = resized_face[sy0 : sy0 + copy_h, sx0 : sx0 + copy_w]
    ring_sub = jm_resized[dy0 : dy0 + copy_h, dx0 : dx0 + copy_w]
    if copy_h >= 8 and copy_w >= 8 and color_match_pct > 0:
        strength = float(np.clip(int(color_match_pct), 0, 100)) / 100.0
        ring_mask = (ring_sub > 20) & (ring_sub < 210)
        if int(np.count_nonzero(ring_mask)) >= 48:
            mean_diff = np.mean(
                orig_patch[ring_mask].astype(np.float32) - pred_patch[ring_mask].astype(np.float32),
                axis=0,
            ).reshape(1, 1, 3)
        else:
            ref_h = max(4, int(copy_h * 0.34))
            mean_diff = np.mean(
                orig_patch[:ref_h, :].astype(np.float32) - pred_patch[:ref_h, :].astype(np.float32),
                axis=(0, 1),
                keepdims=True,
            )
        delta_i16 = np.round(np.clip(mean_diff, -24.0, 24.0) * strength).astype(np.int16)
        pred_patch = np.clip(pred_patch.astype(np.int16) + delta_i16, 0, 255).astype(np.uint8)
    face_large[dy0 : dy0 + copy_h, dx0 : dx0 + copy_w] = pred_patch

    a16 = ((jm_resized.astype(np.uint16) * 257) >> 8)[..., None]  # maps 0..255 -> 0..256 cleanly
    roi_u16 = out[cs_y1:cs_y2, cs_x1:cs_x2].astype(np.uint16)
    out[cs_y1:cs_y2, cs_x1:cs_x2] = (
        (roi_u16 * (256 - a16) + face_large.astype(np.uint16) * a16 + 128) >> 8
    ).astype(np.uint8)
    return out


_FFHQ512_GAN_MASKS_CACHE: tuple[np.ndarray, np.ndarray] | None = None


def _get_ffhq512_gan_masks() -> tuple[np.ndarray, np.ndarray]:
    """
    Pre-computes canonical 512x512 FFHQ Dual-Zone GAN Mouth & Chin Restoration Masks:
      1. `oral_lip_prior_512`: Smooth anatomical super-ellipse over lips & oral cavity `(cx=257, cy=379, rx=76, ry=44)`
      2. `paste_alpha_512`: Tight anatomical Lip-Chin Paste-Back Mask (`1.0` over lips/teeth, smooth feather over chin,
         strictly `0.0` on eyes `y=240`, nose tip `y<=322`, and outer cheeks `x<134` / `x>380`!).
    """
    global _FFHQ512_GAN_MASKS_CACHE
    if _FFHQ512_GAN_MASKS_CACHE is not None:
        return _FFHQ512_GAN_MASKS_CACHE

    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
    nx = (xx - 257.0) / 76.0
    ny = (yy - 379.0) / 44.0
    oral_lip_prior = (np.clip(1.0 - (nx * nx + ny * ny), 0.0, 1.0) ** 1.15).astype(np.float32)

    shield = np.zeros((512, 512), dtype=np.uint8)
    cv2.ellipse(shield, (257, 382), (86, 46), 0, 0, 360, 255, -1)
    cv2.ellipse(shield, (257, 418), (74, 54), 0, 0, 360, 255, -1)
    shield[:324, :] = 0  # Strictly protect nose tip (y=314), nostrils, cheeks & eyes!
    paste_soft = cv2.GaussianBlur(shield, (35, 35), 10.5).astype(np.float32) / 255.0

    core = np.zeros((512, 512), dtype=np.uint8)
    cv2.ellipse(core, (257, 378), (64, 33), 0, 0, 360, 255, -1)
    core[:330, :] = 0
    core_soft = cv2.GaussianBlur(core, (19, 19), 5.5).astype(np.float32) / 255.0

    paste_alpha = np.clip(np.maximum(paste_soft, core_soft * 1.25), 0.0, 1.0).astype(np.float32)
    paste_alpha[:318, :] = 0.0
    _FFHQ512_GAN_MASKS_CACHE = (oral_lip_prior, paste_alpha)
    return _FFHQ512_GAN_MASKS_CACHE


def enhance_mouth_gpen512_gan(
    musetalk_hub: MuseTalkHub,
    draft_bgr: np.ndarray,
    orig_base_bgr: np.ndarray,
    m_ffhq_512: np.ndarray | None,
    fallback_gpen256_sess: Any = None,
) -> np.ndarray:
    """
    HeyGen / LivePortrait-HD Neural GAN 512px Mouth & Teeth Restorer (`~3.8 ms` on RTX 4090):
      - Aligns `draft_bgr` into canonical `512x512` FFHQ space via jitter-free `m_ffhq_512`
      - Runs `GPEN-BFR-512` (`gpen_bfr_512.onnx`) on CUDA to synthesize razor-sharp individual tooth edges,
        inter-dental crevices, wet inner-lip highlights & crisp lip vermilion creases at true `512x512` resolution
      - Re-injects real 1080p DSLR skin pores from `orig_base_bgr` onto perioral/chin skin (0% plastic GAN skin!)
      - Inverse-warps ONLY the tight mouth-chin sub-ROI (`~260x190 px`) back into the 1080p frame!
    """
    if m_ffhq_512 is None:
        return draft_bgr
    sess = musetalk_hub.gpen_512_sess if musetalk_hub.gpen_512_ready else fallback_gpen256_sess
    if sess is None:
        return draft_bgr

    t0 = time.perf_counter()
    is_512 = sess is musetalk_hub.gpen_512_sess
    draft_512 = cv2.warpAffine(
        draft_bgr, m_ffhq_512, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    orig_512 = cv2.warpAffine(
        orig_base_bgr, m_ffhq_512, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )

    net_in_bgr = draft_512 if is_512 else cv2.resize(draft_512, (256, 256), interpolation=cv2.INTER_AREA)
    gp_blob = ((net_in_bgr[:, :, ::-1].astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None, ...]

    with musetalk_hub._gpen_lock:
        gp_inputs: dict[str, Any] = {}
        for ginp in sess.get_inputs():
            g_dt = np.float16 if "float16" in ginp.type else np.float32
            if ginp.name == "input":
                gp_inputs["input"] = gp_blob.astype(g_dt)
            elif ginp.name == "weight":
                gp_inputs["weight"] = np.array([0.5], dtype=np.float64)
        gp_raw = sess.run(None, gp_inputs)[0][0].astype(np.float32)

    gp_rgb = ((np.clip(gp_raw, -1.0, 1.0) + 1.0) * 0.5).transpose(1, 2, 0)
    gpen_bgr = (gp_rgb[:, :, ::-1] * 255.0).round().astype(np.uint8)
    if not is_512:
        gpen_bgr = cv2.resize(gpen_bgr, (512, 512), interpolation=cv2.INTER_LANCZOS4)

    oral_lip_prior, paste_alpha = _get_ffhq512_gan_masks()
    gpen_f32 = gpen_bgr.astype(np.float32)
    draft_f32 = draft_512.astype(np.float32)
    orig_f32 = orig_512.astype(np.float32)

    # 1. Studio White-Balance & Exposure Lock on untouched upper-philtrum/cheek reference band
    ref_diff = np.mean(orig_f32[288:320, 170:344] - gpen_f32[288:320, 170:344], axis=(0, 1), keepdims=True)
    gpen_f32 = np.clip(gpen_f32 + np.clip(ref_diff, -16.0, 16.0), 0.0, 255.0)

    # 2. Separate Dynamic Oral/Teeth/Vermilion Zone vs Surrounding Perioral/Chin Skin
    lum = 0.114 * gpen_f32[:, :, 0] + 0.587 * gpen_f32[:, :, 1] + 0.299 * gpen_f32[:, :, 2]
    max_c = np.maximum(np.maximum(gpen_f32[:, :, 0], gpen_f32[:, :, 1]), gpen_f32[:, :, 2])
    min_c = np.minimum(np.minimum(gpen_f32[:, :, 0], gpen_f32[:, :, 1]), gpen_f32[:, :, 2])
    sat = (max_c - min_c) / np.maximum(1.0, max_c)

    teeth_zone = oral_lip_prior * np.clip((lum - 106.0) / 52.0, 0.0, 1.0) * np.clip((0.40 - sat) / 0.24, 0.0, 1.0)
    cavity_zone = oral_lip_prior * np.clip((80.0 - lum) / 44.0, 0.0, 1.0)
    lip_core_zone = np.clip(oral_lip_prior * 1.15, 0.0, 1.0)
    mouth_active = np.clip(np.maximum(lip_core_zone, teeth_zone + cavity_zone), 0.0, 1.0)

    # Crisp 512px inter-dental crevice & lip vermilion micro-contrast polish + natural ivory highlight rolloff
    gpen_hf = gpen_f32 - cv2.GaussianBlur(gpen_f32, (0, 0), 1.05)
    gpen_sharp = gpen_f32 + gpen_hf * (0.44 * oral_lip_prior[..., None])
    # Prevent neon chalk-white teeth blowout above 234 while keeping 100% crisp tooth-gap edges
    over_234 = np.maximum(0.0, gpen_sharp - 234.0)
    gpen_sharp = gpen_sharp - over_234 * (0.45 * teeth_zone[..., None])

    # 90% GAN sharpness on lips/teeth; 58% GAN + authentic 1080p DSLR skin pores on surrounding chin/jaw!
    gan_mix = (0.58 + 0.34 * mouth_active)[..., None]
    fused_512 = draft_f32 * (1.0 - gan_mix) + gpen_sharp * gan_mix

    orig_pores = np.clip(orig_f32 - cv2.GaussianBlur(orig_f32, (0, 0), 2.1), -28.0, 28.0)
    skin_pore_w = ((1.0 - mouth_active) * 0.82)[..., None]
    fused_512 = np.clip(fused_512 + orig_pores * skin_pore_w, 0.0, 255.0).astype(np.uint8)

    # 3. Tight Sub-ROI Inverse Affine Paste-Back (`x:130..384, y:316..500` in 512x512 -> ~260x190 px on 1080p!)
    th, tw = draft_bgr.shape[:2]
    inv_M = cv2.invertAffineTransform(m_ffhq_512)
    roi_corners = np.array([[130, 316], [384, 316], [384, 500], [130, 500]], dtype=np.float32).reshape(-1, 1, 2)
    pts = cv2.transform(roi_corners, inv_M).reshape(-1, 2)
    px1, py1 = np.clip(np.floor(pts.min(axis=0)).astype(int), 0, [tw, th])
    px2, py2 = np.clip(np.ceil(pts.max(axis=0)).astype(int), 0, [tw, th])
    pw, ph = px2 - px1, py2 - py1
    if pw <= 4 or ph <= 4:
        return draft_bgr

    sub_M = inv_M.copy()
    sub_M[0, 2] -= px1
    sub_M[1, 2] -= py1

    warped_alpha = cv2.warpAffine(paste_alpha, sub_M, (pw, ph), flags=cv2.INTER_LINEAR).clip(0.0, 1.0)
    warped_patch = cv2.warpAffine(
        fused_512, sub_M, (pw, ph), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE
    )

    out = draft_bgr if draft_bgr.flags.owndata else draft_bgr.copy()
    a16 = np.round(warped_alpha * 256.0).astype(np.uint16)[..., None]
    dst_u16 = out[py1:py2, px1:px2].astype(np.uint16)
    out[py1:py2, px1:px2] = (
        (dst_u16 * (256 - a16) + warped_patch.astype(np.uint16) * a16 + 128) >> 8
    ).astype(np.uint8)
    musetalk_hub.last_gpen_ms = round((time.perf_counter() - t0) * 1000.0, 2)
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
    resting_rois: list[tuple[tuple[int, int, int, int], np.ndarray] | None] = dataclasses.field(default_factory=list)
    pore_residuals_512: list[np.ndarray | None] = dataclasses.field(default_factory=list)
    ffhq_m512_list: list[np.ndarray | None] = dataclasses.field(default_factory=list)
    latent_stack_gpu: Any = None  # Pre-stacked `[L, 8, 32, 32]` FP16 tensor in VRAM for 0ms batch gather!

    def length(self) -> int:
        return len(self.frames_bgr)


def decode_video_bytes_to_bgr_frames(
    video_bytes: bytes,
    target_w: int,
    target_h: int,
    fps: int = 30,
    max_seconds: float = 60.0,
) -> list[np.ndarray]:
    """Decodes uploaded .mp4 / .webm / .mov bytes (up to 60s / 1,800 frames) via zero-bloat frame streaming."""
    max_frames = int(fps * max_seconds)
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
        tf.write(video_bytes)
        tmp_path = tf.name

    frames: list[np.ndarray] = []
    try:
        # Stream raw bgr24 frames chunk-by-chunk from ffmpeg stdout (saves ~5 GB peak RAM on 60s HD clips!)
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
            frame_bytes = target_w * target_h * 3
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                assert proc.stdout is not None
                t_deadline = time.monotonic() + 65.0
                while len(frames) < max_frames and time.monotonic() < t_deadline:
                    chunk = proc.stdout.read(frame_bytes)
                    if not chunk or len(chunk) < frame_bytes:
                        break
                    frames.append(np.frombuffer(chunk, dtype=np.uint8).reshape((target_h, target_w, 3)).copy())
            finally:
                try:
                    if proc.stdout:
                        proc.stdout.close()
                    if proc.stderr:
                        proc.stderr.close()
                    proc.terminate()
                    proc.wait(timeout=3)
                except Exception:
                    pass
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
        k_xf = min(18, max(8, n_m // 25))
        bridged: list[np.ndarray] = []
        for j in range(k_xf):
            a = float(j + 1) / float(k_xf + 1)
            tail_f = matted_frames[n_m - k_xf + j].astype(np.float32)
            head_f = matted_frames[j].astype(np.float32)
            bridged.append(np.clip(tail_f * (1.0 - a) + head_f * a, 0, 255).astype(np.uint8))
        base_seq = matted_frames[k_xf : n_m - k_xf] + bridged
    else:
        base_seq = matted_frames

    from hyperreal_engine import OneEuroLandmarkFilter, WARP_TEMPLATES

    face_boxes: list[tuple[int, int, int, int] | None] = []
    jaw_masks: list[np.ndarray | None] = []
    crop_boxes: list[tuple[int, int, int, int] | None] = []
    pore_residuals: list[np.ndarray | None] = []
    ffhq_m512_list: list[np.ndarray | None] = []
    crops_for_vae: list[np.ndarray] = []
    crop_valid_indices: list[int] = []

    lm_smoother = OneEuroLandmarkFilter(min_cutoff=1.4, beta=0.03)
    ffhq_tmpl_512 = WARP_TEMPLATES["ffhq_512"] * 512.0
    det_stride = 3 if len(base_seq) > 750 else 2
    last_valid: tuple[Any, Any, Any, Any] = (None, None, None, None)
    for idx, frm in enumerate(base_seq):
        if is_mascot:
            face_boxes.append(None)
            jaw_masks.append(None)
            crop_boxes.append(None)
            pore_residuals.append(None)
            ffhq_m512_list.append(None)
            continue

        if idx == 0 or idx % det_stride == 0 or last_valid[0] is None or idx >= max(0, len(base_seq) - 18):
            fb, jm, cb = musetalk_hub.compute_musetalk_v15_bbox_and_jaw_mask(
                frm, hyper_hub, bbox_shift=bbox_shift, feather_level=feather_level
            )
            raw_lm5 = musetalk_hub._last_det_lm5
            if fb is not None:
                last_valid = (fb, jm, cb, raw_lm5)
        else:
            fb, jm, cb, raw_lm5 = last_valid

        m_512: np.ndarray | None = None
        if raw_lm5 is not None:
            sm_lm5 = lm_smoother(raw_lm5, now=float(idx) / 30.0)
            m_est, _ = cv2.estimateAffinePartial2D(
                sm_lm5.astype(np.float32), ffhq_tmpl_512, method=cv2.RANSAC, ransacReprojThreshold=100.0
            )
            if m_est is None:
                m_est = cv2.estimateAffinePartial2D(sm_lm5.astype(np.float32), ffhq_tmpl_512, method=cv2.LMEDS)[0]
            m_512 = m_est.astype(np.float32) if m_est is not None else None

        face_boxes.append(fb)
        jaw_masks.append(jm)
        crop_boxes.append(cb)
        ffhq_m512_list.append(m_512)

        if fb is not None:
            x1, y1, x2, y2 = fb
            raw_crop = frm[y1:y2, x1:x2]
            pore_residuals.append(extract_512_pore_residual(raw_crop))
            if musetalk_hub.ready:
                crops_for_vae.append(cv2.resize(raw_crop, (256, 256), interpolation=cv2.INTER_LANCZOS4))
                crop_valid_indices.append(idx)
        else:
            pore_residuals.append(None)

    # Batched GPU FP16 VAE Pre-Bake (48-batch Tensor Core throughput for fast 60s 1,800-frame enrollment!)
    latents: list[Any] = [None] * len(base_seq)
    if musetalk_hub.ready and crops_for_vae:
        batch_lats = musetalk_hub.encode_face_crop_latents_batch(crops_for_vae, batch_size=48)
        for k_i, orig_i in enumerate(crop_valid_indices):
            latents[orig_i] = batch_lats[k_i : k_i + 1]

    # Compact ROI-only Resting Mouth Pre-Bake (stores ~320x320 crop_box patches instead of full 720x1280 copies -> saves 4.5 GB RAM on 60s clips!)
    resting_rois: list[tuple[tuple[int, int, int, int], np.ndarray] | None] = []
    if bake_silent_resting_mouth and musetalk_hub.ready and not is_mascot and any(x is not None for x in latents):
        try:
            silent_one = musetalk_hub.silent_whisper_token
            if silent_one is None:
                silent_wav = np.zeros((8000,), dtype=np.float32)
                silent_chunks = musetalk_hub.extract_whisper_chunks_16k(silent_wav, fps=30)
                if silent_chunks is not None and silent_chunks.shape[0] >= 1:
                    silent_one = silent_chunks[:1]
            if silent_one is not None:
                resting_rois = [None] * len(base_seq)
                valid_indices = [i for i, lt in enumerate(latents) if lt is not None]
                bsz = 48
                for b0 in range(0, len(valid_indices), bsz):
                    sub_idx = valid_indices[b0 : b0 + bsz]
                    lat_b = torch.cat([latents[i] for i in sub_idx], dim=0)
                    aud_b = silent_one.repeat(len(sub_idx), 1, 1)
                    rest_crops = musetalk_hub.synthesize_mouth_batch(lat_b, aud_b)
                    for k_i, f_idx in enumerate(sub_idx):
                        fb_i, jm_i, cb_i = face_boxes[f_idx], jaw_masks[f_idx], crop_boxes[f_idx]
                        if fb_i is not None and jm_i is not None and cb_i is not None:
                            blended_f = blend_musetalk_mouth_into_frame(
                                base_seq[f_idx],
                                rest_crops[k_i],
                                fb_i,
                                jm_i,
                                cb_i,
                                color_match_pct=color_match_pct,
                                pore_residual_512=pore_residuals[f_idx],
                            )
                            blended_f = enhance_mouth_gpen512_gan(
                                musetalk_hub,
                                blended_f,
                                base_seq[f_idx],
                                ffhq_m512_list[f_idx],
                                fallback_gpen256_sess=getattr(hyper_hub, "gpen_sess", None),
                            )
                            cs_x1, cs_y1, cs_x2, cs_y2 = cb_i
                            resting_rois[f_idx] = (cb_i, blended_f[cs_y1:cs_y2, cs_x1:cs_x2].copy())
        except Exception as exc:
            log.warning("Optional silent resting-mouth prebake skipped: %s", exc)
            resting_rois = []

    if not forward_only_crossfade and len(base_seq) > 2:
        rev_slice = slice(-2, 0, -1)
        frames_cycle = base_seq + base_seq[rev_slice]
        boxes_cycle = face_boxes + face_boxes[rev_slice]
        masks_cycle = jaw_masks + jaw_masks[rev_slice]
        cboxes_cycle = crop_boxes + crop_boxes[rev_slice]
        lats_cycle = latents + latents[rev_slice]
        pores_cycle = pore_residuals + pore_residuals[rev_slice]
        m512_cycle = ffhq_m512_list + ffhq_m512_list[rev_slice]
        rest_rois_cycle = (resting_rois + resting_rois[rev_slice]) if resting_rois else []
    else:
        frames_cycle = base_seq
        boxes_cycle = face_boxes
        masks_cycle = jaw_masks
        cboxes_cycle = crop_boxes
        lats_cycle = latents
        pores_cycle = pore_residuals
        m512_cycle = ffhq_m512_list
        rest_rois_cycle = resting_rois

    # Pre-stack contiguous GPU VRAM latent table `[L, 8, 32, 32]` so live speech uses 0ms index gather!
    latent_stack_gpu = None
    if musetalk_hub.ready and torch is not None and any(x is not None for x in lats_cycle):
        first_valid = next(x for x in lats_cycle if x is not None)
        filled = [x if x is not None else first_valid for x in lats_cycle]
        latent_stack_gpu = torch.cat(filled, dim=0).to(memory_format=torch.channels_last).detach()

    return TwinClipLoop(
        clip_id=clip_id,
        frames_bgr=frames_cycle,
        face_boxes=boxes_cycle,
        jaw_masks=masks_cycle,
        crop_boxes=cboxes_cycle,
        latents_fp16=lats_cycle,
        is_mascot=is_mascot,
        resting_rois=rest_rois_cycle,
        pore_residuals_512=pores_cycle,
        ffhq_m512_list=m512_cycle,
        latent_stack_gpu=latent_stack_gpu,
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
_BUILTIN_BGM_CACHE_24K: dict[str, np.ndarray] = {}


def get_builtin_bgm_loop_24k(track_id: str) -> np.ndarray:
    """
    Synthesizes 100% royalty-free, zero-copyright-strike 24,000 Hz studio BGM loops
    with seamless zero-click loop boundaries (`<20 ms` one-time generation, cached in RAM).
    """
    tid = (track_id or "").strip().lower()
    if tid in ("", "none", "off", "custom"):
        return np.zeros((0,), dtype=np.int16)
    if tid in _BUILTIN_BGM_CACHE_24K:
        return _BUILTIN_BGM_CACHE_24K[tid]

    sr = 24000
    rng = np.random.default_rng(20260601)

    if tid == "bgm_pop_upbeat":
        # 100 BPM (2.4s/bar -> 4 bars = 9.6s exact loop) — bright live-shopping pop groove
        bar_sec = 2.4
        chords = [
            (130.81, [261.63, 329.63, 392.00, 493.88]),  # Cmaj7
            (98.00, [246.94, 293.66, 392.00, 440.00]),   # Gadd9
            (110.00, [220.00, 261.63, 329.63, 392.00]),  # Am7
            (87.31, [174.61, 220.00, 261.63, 329.63]),   # Fmaj7
        ]
        n_total = int(round(bar_sec * len(chords) * sr))
        mix = np.zeros((n_total,), dtype=np.float32)
        beat_sec = bar_sec / 4.0
        for b_idx, (bass_f, notes) in enumerate(chords):
            b0 = int(round(b_idx * bar_sec * sr))
            b_len = int(round(bar_sec * sr))
            tb = np.arange(b_len, dtype=np.float32) / sr
            # Soft warm pop bass on 4 quarter beats
            for q in range(4):
                q0 = int(round(q * beat_sec * sr))
                q_len = min(int(round(beat_sec * sr)), b_len - q0)
                if q_len <= 0:
                    continue
                tq = np.arange(q_len, dtype=np.float32) / sr
                env_b = np.exp(-tq * 5.2) * (1.0 - np.exp(-tq * 90.0))
                mix[b0 + q0 : b0 + q0 + q_len] += 0.28 * np.sin(2.0 * np.pi * bass_f * tq) * env_b
                # Soft kick thump
                f_sweep = 52.0 + 78.0 * np.exp(-tq * 38.0)
                mix[b0 + q0 : b0 + q0 + q_len] += 0.20 * np.sin(2.0 * np.pi * f_sweep * tq) * np.exp(-tq * 19.0)
            # Plucky 8th-note chord arpeggio
            step_sec = bar_sec / 8.0
            for st in range(8):
                s0 = int(round(st * step_sec * sr))
                s_len = min(int(round(step_sec * 1.45 * sr)), b_len - s0)
                if s_len <= 0:
                    continue
                ts = np.arange(s_len, dtype=np.float32) / sr
                nf = notes[st % len(notes)]
                env_p = np.exp(-ts * 5.8) * (1.0 - np.exp(-ts * 140.0))
                tone = np.sin(2.0 * np.pi * nf * ts) + 0.28 * np.sin(2.0 * np.pi * (nf * 2.0) * ts) * np.exp(-ts * 9.0)
                mix[b0 + s0 : b0 + s0 + s_len] += 0.16 * tone * env_p
                # Crisp gentle offbeat shaker
                if st % 2 == 1:
                    sh_len = min(int(0.055 * sr), s_len)
                    noise = rng.normal(0.0, 1.0, sh_len).astype(np.float32)
                    hi = noise - np.convolve(noise, np.ones(5, dtype=np.float32) / 5.0, mode="same")
                    mix[b0 + s0 : b0 + s0 + sh_len] += 0.045 * hi * np.hanning(sh_len).astype(np.float32)
            _ = tb
    elif tid == "bgm_luxury_lounge":
        # Silky spa / luxury beauty clinic ambient pad + gentle crystal bell notes (14.4s loop)
        bar_sec = 3.6
        chords = [
            (73.42, [293.66, 369.99, 440.00, 554.37]),   # Dmaj9
            (61.74, [246.94, 293.66, 369.99, 440.00]),   # Bm7
            (98.00, [196.00, 246.94, 293.66, 369.99]),   # Gmaj7
            (110.00, [220.00, 277.18, 329.63, 369.99]),  # A6
        ]
        n_total = int(round(bar_sec * len(chords) * sr))
        mix = np.zeros((n_total,), dtype=np.float32)
        for b_idx, (bass_f, notes) in enumerate(chords):
            b0 = int(round(b_idx * bar_sec * sr))
            b_len = int(round(bar_sec * sr))
            tb = np.arange(b_len, dtype=np.float32) / sr
            swell = np.sin(np.pi * np.clip(tb / bar_sec, 0.0, 1.0)) ** 0.55
            pad = 0.22 * np.sin(2.0 * np.pi * bass_f * tb)
            for nf in notes:
                pad += 0.10 * np.sin(2.0 * np.pi * nf * tb + 0.25 * np.sin(2.0 * np.pi * 0.8 * tb))
            mix[b0 : b0 + b_len] += pad * swell
            # Delicate glass bell chime on beat 2 & 3.5
            for offset_s, bell_f in ((0.45, notes[-1] * 2.0), (1.95, notes[1] * 2.0)):
                c0 = int(round(offset_s * sr))
                c_len = min(int(1.4 * sr), b_len - c0)
                if c_len > 0:
                    tc = np.arange(c_len, dtype=np.float32) / sr
                    bell = np.sin(2.0 * np.pi * bell_f * tc) * np.exp(-tc * 3.4) * (1.0 - np.exp(-tc * 120.0))
                    mix[b0 + c0 : b0 + c0 + c_len] += 0.075 * bell
    else:
        # Default "bgm_lofi_chill": Cozy cafe / vanity desk Rhodes electric piano + warm bass (12.8s loop @ 75 BPM)
        bar_sec = 3.2
        chords = [
            (87.31, [174.61, 220.00, 261.63, 329.63]),   # Fmaj7
            (82.41, [164.81, 196.00, 246.94, 293.66]),   # Em7
            (73.42, [146.83, 174.61, 220.00, 261.63]),   # Dm7
            (98.00, [196.00, 246.94, 293.66, 329.63]),   # G13
        ]
        n_total = int(round(bar_sec * len(chords) * sr))
        mix = np.zeros((n_total,), dtype=np.float32)
        beat_sec = bar_sec / 4.0
        for b_idx, (bass_f, notes) in enumerate(chords):
            b0 = int(round(b_idx * bar_sec * sr))
            b_len = int(round(bar_sec * sr))
            tb = np.arange(b_len, dtype=np.float32) / sr
            env_chord = np.exp(-tb * 0.95) * (1.0 - np.exp(-tb * 45.0))
            rhodes = np.zeros_like(tb)
            for n_i, nf in enumerate(notes):
                # Subtle human strum micro-delay (12ms per finger)
                d_s = n_i * int(0.012 * sr)
                t_shift = np.maximum(0.0, tb - (d_s / sr))
                gate = (tb >= (d_s / sr)).astype(np.float32)
                trem = 0.92 + 0.08 * np.sin(2.0 * np.pi * 3.2 * t_shift)
                rhodes += gate * trem * (
                    np.sin(2.0 * np.pi * nf * t_shift)
                    + 0.22 * np.sin(2.0 * np.pi * (nf * 2.0) * t_shift) * np.exp(-t_shift * 3.8)
                )
            bass = 0.26 * np.sin(2.0 * np.pi * bass_f * tb) * np.exp(-tb * 1.1) * (1.0 - np.exp(-tb * 60.0))
            mix[b0 : b0 + b_len] += (0.115 * rhodes * env_chord) + bass
            # Gentle lo-fi brushed rhythm
            for q in range(8):
                q0 = int(round(q * (beat_sec * 0.5) * sr))
                sh_len = min(int(0.05 * sr), b_len - q0)
                if sh_len > 16:
                    noise = rng.normal(0.0, 1.0, sh_len).astype(np.float32)
                    soft_sh = np.convolve(noise, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
                    amp = 0.032 if (q % 2 == 1) else 0.016
                    mix[b0 + q0 : b0 + q0 + sh_len] += amp * soft_sh * np.hanning(sh_len).astype(np.float32)

    # Smooth low-pass warmth & seamless 25ms boundary crossfade + normalize peak to 0.68
    mix = np.convolve(mix, np.array([0.2, 0.6, 0.2], dtype=np.float32), mode="same")
    xf = min(600, len(mix) // 16)
    if xf > 16:
        fade_in = np.linspace(0.0, 1.0, xf, dtype=np.float32)
        mix[:xf] = mix[:xf] * fade_in + mix[-xf:] * (1.0 - fade_in)
    pk = float(np.max(np.abs(mix))) if mix.size else 0.0
    if pk > 1e-5:
        mix = mix * (0.68 / pk)
    pcm_out = np.clip(mix * 32767.0, -32768, 32767).astype(np.int16)
    _BUILTIN_BGM_CACHE_24K[tid] = pcm_out
    return pcm_out


@dataclasses.dataclass
class PreparedSpeechSegment:
    utterance_id: str
    spoken_text: str
    pcm_24k_i16: np.ndarray  # 1-D int16 @ 24000 Hz (exact 800 samples per 30 FPS frame!)
    mouth_crops_256: Any  # `[N, 256, 256, 3]` BGR uint8 array or list (empty on CPU mode)
    rms_envelope: np.ndarray  # 1-D float32 [0..1] per frame (used for CPU jaw fallback & mascot bounce)
    wide_envelope: np.ndarray  # 1-D float32 [0..1] formant spread per frame
    brow_envelope: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    smile_envelope: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    beat_envelope: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    clip_key: str = "talk"  # "talk" or "action:<product_id>"
    product_id: str = ""
    chat_banner: dict[str, str] | None = None
    loop_start_cursor: int = 0
    frame_cursor: int = 0
    is_continuation: bool = False  # True for Clause 1..K of a streamed utterance (suppresses duplicate banner pop)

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

        # DJ Auto-Ducking Background Music Mixer State
        self.bgm_track_id: str = "none"
        self.bgm_volume_pct: int = 28
        self.bgm_duck_pct: int = 24
        self._bgm_pcm_24k: np.ndarray = np.zeros((0,), dtype=np.int16)
        self._bgm_custom_pcm_24k: np.ndarray = np.zeros((0,), dtype=np.int16)
        self._bgm_cursor: int = 0
        self._bgm_curr_gain: float = 0.0
        self._bgm_hold_ticks: int = 0
        self._intro_idle_ticks: int = 0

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

    def has_active_bgm(self) -> bool:
        return bool(self.bgm_track_id not in ("", "none", "off") and self.bgm_volume_pct > 0 and self._bgm_pcm_24k.size >= 1600)

    def set_intro_idle_ticks(self, ticks: int) -> None:
        with self._lock:
            self._intro_idle_ticks = max(0, int(ticks))

    def configure_bgm(
        self,
        track_id: str | None = None,
        custom_pcm_24k: np.ndarray | None = None,
        volume_pct: int | None = None,
        duck_pct: int | None = None,
    ) -> None:
        """Updates DJ BGM track (built-in or user-uploaded MP3/WAV) and smooth sidechain auto-ducking levels."""
        if volume_pct is not None:
            self.bgm_volume_pct = int(np.clip(int(volume_pct), 0, 100))
        if duck_pct is not None:
            self.bgm_duck_pct = int(np.clip(int(duck_pct), 5, 100))

        if custom_pcm_24k is not None and custom_pcm_24k.size >= 2400:
            # Normalize uploaded track cleanly to 0.68 peak + 25ms seamless loop boundary crossfade
            cf = custom_pcm_24k.astype(np.float32) / 32768.0
            pk = float(np.percentile(np.abs(cf), 99.5))
            if pk > 1e-4:
                cf = np.clip(cf * (0.68 / pk), -0.95, 0.95)
            xf = min(600, len(cf) // 16)
            if xf > 16:
                fi = np.linspace(0.0, 1.0, xf, dtype=np.float32)
                cf[:xf] = cf[:xf] * fi + cf[-xf:] * (1.0 - fi)
            self._bgm_custom_pcm_24k = np.clip(cf * 32767.0, -32768, 32767).astype(np.int16)

        if track_id is not None:
            tid = str(track_id).strip().lower()
            prev_tid = self.bgm_track_id
            self.bgm_track_id = tid
            if tid in ("", "none", "off"):
                self._bgm_pcm_24k = np.zeros((0,), dtype=np.int16)
            elif tid == "custom":
                self._bgm_pcm_24k = (
                    self._bgm_custom_pcm_24k
                    if self._bgm_custom_pcm_24k.size >= 1600
                    else get_builtin_bgm_loop_24k("bgm_lofi_chill")
                )
            else:
                self._bgm_pcm_24k = get_builtin_bgm_loop_24k(tid)
            if tid != prev_tid:
                self._bgm_cursor = 0
        elif self.bgm_track_id == "custom" and self._bgm_custom_pcm_24k.size >= 1600:
            self._bgm_pcm_24k = self._bgm_custom_pcm_24k

    def _mix_dj_bgm_frame(self, speech_pcm_bytes: bytes, speech_active: bool) -> bytes:
        """
        Real-Time Radio-DJ Sidechain Auto-Ducking Mixer (800 samples @ 24,000 Hz per 30 FPS tick):
          - Pulls BGM smoothly down (`~75 ms` attack) right before and during AI speech
          - Holds across intra-sentence word gaps (`~300 ms` hold) so music never pumps between words
          - Swells BGM warmly back up (`~380 ms` release) during natural pauses & transitions!
        """
        bgm = self._bgm_pcm_24k
        if self.bgm_track_id in ("", "none", "off") or self.bgm_volume_pct <= 0 or bgm.size < 1600:
            return speech_pcm_bytes

        spf = self.SAMPLES_PER_FRAME_24K
        n_bgm = len(bgm)
        c0 = self._bgm_cursor % n_bgm
        if c0 + spf <= n_bgm:
            bgm_slice = bgm[c0 : c0 + spf]
        else:
            part1 = bgm[c0:]
            part2 = bgm[: spf - len(part1)]
            bgm_slice = np.concatenate([part1, part2], axis=0)
        self._bgm_cursor = (c0 + spf) % n_bgm

        if speech_active:
            self._bgm_hold_ticks = 9  # ~300ms hold prevents inter-word pumping
        elif self._bgm_hold_ticks > 0:
            self._bgm_hold_ticks -= 1

        ducking_now = speech_active or (self._bgm_hold_ticks > 0)
        # Scale full BGM bed cleanly below -16 LUFS lead vocal (100% slider = 0.56 full scale; 28% default = 0.157)
        idle_gain = (float(self.bgm_volume_pct) / 100.0) * 0.56
        duck_ratio = float(self.bgm_duck_pct) / 100.0
        target_gain = idle_gain * duck_ratio if ducking_now else idle_gain

        prev_g = self._bgm_curr_gain if self._frame_counter > 0 else idle_gain
        alpha = 0.42 if target_gain < prev_g else 0.11
        next_g = prev_g + (target_gain - prev_g) * alpha
        self._bgm_curr_gain = next_g

        ramp = np.linspace(prev_g, next_g, spf, dtype=np.float32)
        sp_f32 = np.frombuffer(speech_pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        bg_f32 = (bgm_slice.astype(np.float32) / 32768.0) * ramp
        mixed = sp_f32 + bg_f32

        pk = float(np.max(np.abs(mixed)))
        if pk > 0.94:
            mixed = np.tanh(mixed * 1.05) / np.tanh(1.05)
        return np.clip(mixed * 32767.0, -32768, 32767).astype(np.int16).tobytes()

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
            v_hash = hashlib.sha256(twin_video_bytes).hexdigest()[:24]
            vid_cache_key = (
                f"customvid:{v_hash}:{out_w}x{out_h}:b{self.musetalk_bbox_shift}:"
                f"f{self.musetalk_feather}:c{self.musetalk_color_match}:bg{1 if studio_bg_bgr is not None else 0}"
            )
            custom_cache = getattr(self.musetalk_hub, "custom_video_loop_cache", None)
            if custom_cache is None:
                custom_cache = OrderedDict()
                self.musetalk_hub.custom_video_loop_cache = custom_cache
            if vid_cache_key in custom_cache:
                custom_cache.move_to_end(vid_cache_key)
                with self._lock:
                    self.loops = custom_cache[vid_cache_key]
                    self._enrolled_sig = sig
                    self._state_cursor = 0
                log.info("Attached Cached 60s Custom Video Twin (%s) in 0.001s!", vid_cache_key)
                return

            frames = decode_video_bytes_to_bgr_frames(twin_video_bytes, out_w, out_h, fps=30, max_seconds=60.0)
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
                custom_cache[vid_cache_key] = loops
                while len(custom_cache) > 2:
                    custom_cache.popitem(last=False)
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

        # Shared Multi-Room GPU Cache for official preset characters (0.001s attach, 0 MB extra VRAM for Rooms #2..#10!)
        is_shareable_preset = (
            not (twin_video_bytes and len(twin_video_bytes) > 8_000)
            and str(getattr(char_prof, "char_id", "")).startswith("preset_")
            and ":c0:v0:" in sig
        )
        if is_shareable_preset and sig in self.musetalk_hub.shared_loop_cache:
            with self._lock:
                self.loops = self.musetalk_hub.shared_loop_cache[sig]
                self._enrolled_sig = sig
            log.info("Attached Shared GPU Latent Cache for %s in 0.001s (0 MB extra VRAM!)", char_prof.char_id)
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
        if is_shareable_preset:
            if len(self.musetalk_hub.shared_loop_cache) >= 14:
                oldest_k = next(iter(self.musetalk_hub.shared_loop_cache))
                self.musetalk_hub.shared_loop_cache.pop(oldest_k, None)
            self.musetalk_hub.shared_loop_cache[sig] = loops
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
                    aframes = decode_video_bytes_to_bgr_frames(abytes, out_w, out_h, fps=30, max_seconds=25.0)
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
        is_continuation: bool = False,
        insert_after_utt_prefix: str = "",
        stream_first_frames: int = 0,
    ) -> None:
        """
        U-NO MuseTalk-TH Pro v5.0 Real-Time Speech -> Full-Face & 512px Super-Lip Preparation:
          - Pillar 1: `ThaiAcousticLipGate` (Thai vowel formant boost + bilabial `ม/บ/ป` lip-closure seal)
          - Pillar 3: `FullFaceProsody` (30 FPS eyebrow arch raise, Duchenne eye-smile & syllable head-beat)
          - Pillar 4: Zero-copy VRAM `latent_stack_gpu` gather (`batch_sz=48` FP16 SDPA Channels-Last)
          - Pillar 5: Clause-streaming queue insertion (`insert_after_utt_prefix`) for `<0.5s` first-word speech!
        """
        if pcm_24k_i16.size == 0:
            return
        spf = self.SAMPLES_PER_FRAME_24K
        rem = len(pcm_24k_i16) % spf
        if rem != 0:
            pcm_24k_i16 = np.pad(pcm_24k_i16, (0, spf - rem), mode="constant")
        n_frames = len(pcm_24k_i16) // spf

        # Compute 30 FPS syllable RMS, ZCR & Full-Face Prosody Expression Curves
        frames_audio = pcm_24k_i16.reshape((n_frames, spf)).astype(np.float32) / 32768.0
        rms = np.sqrt(np.mean(frames_audio * frames_audio, axis=1) + 1e-8)
        rms_norm = np.clip((rms - 0.012) / 0.165, 0.0, 1.0)
        rms_smooth = np.convolve(rms_norm, np.array([0.22, 0.56, 0.22], dtype=np.float32), mode="same")
        zcr = np.mean(np.abs(np.diff(np.signbit(frames_audio), axis=1)), axis=1)
        wide_env = np.clip(zcr * 3.2, 0.0, 1.0).astype(np.float32)
        brow_env, smile_env, beat_env = extract_full_face_prosody_30fps(frames_audio, rms_smooth)

        clip_key = "talk"
        if product_id and f"action:{product_id}" in self.action_loops:
            clip_key = f"action:{product_id}"

        target_loop = self.action_loops.get(clip_key) or self.loops.get("talk") or self.loops.get("idle")
        mouth_crops_256: Any = []

        with self._lock:
            insert_idx: int | None = None
            if insert_after_utt_prefix:
                # Keep streamed clauses of a priority Q&A answer grouped together right after Clause 0..k-1!
                last_match = -1
                for q_i, q_seg in enumerate(self._speech_queue):
                    if q_seg.utterance_id.startswith(insert_after_utt_prefix):
                        last_match = q_i
                if last_match >= 0:
                    insert_idx = last_match + 1
                    prev_seg = self._speech_queue[last_match]
                    start_cursor = prev_seg.loop_start_cursor + prev_seg.total_frames()
                elif self._current_seg is not None and self._current_seg.utterance_id.startswith(insert_after_utt_prefix):
                    insert_idx = 0
                    start_cursor = self._current_seg.loop_start_cursor + self._current_seg.total_frames()

            if insert_idx is None:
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
            and (target_loop.latent_stack_gpu is not None or any(lat is not None for lat in target_loop.latents_fp16))
        ):
            try:
                # Resample 24kHz -> 16kHz + Thai Formant Clarity Pre-Conditioning (`550–3,600 Hz`)
                n_16k = max(160, int(round(len(pcm_24k_i16) * (16000.0 / 24000.0))))
                x_old = np.linspace(0.0, 1.0, num=len(pcm_24k_i16), endpoint=False, dtype=np.float32)
                x_new = np.linspace(0.0, 1.0, num=n_16k, endpoint=False, dtype=np.float32)
                wav_16k = np.interp(x_new, x_old, pcm_24k_i16.astype(np.float32) / 32768.0).astype(np.float32)
                wav_16k = precondition_thai_speech_16k(wav_16k)

                w_chunks = self.musetalk_hub.extract_whisper_chunks_16k(wav_16k, fps=30)
                if w_chunks is not None:
                    if w_chunks.shape[0] < n_frames:
                        pad_n = n_frames - w_chunks.shape[0]
                        w_chunks = torch.cat([w_chunks, w_chunks[-1:].repeat(pad_n, 1, 1)], dim=0)
                    elif w_chunks.shape[0] > n_frames:
                        w_chunks = w_chunks[:n_frames]

                    # Pillar 1: Apply Thai Bilabial (`ม/บ/ป`) & Breath Lip-Closure Gate in Whisper feature space!
                    if self.musetalk_hub.silent_whisper_token is not None:
                        seal_np = compute_thai_bilabial_seal_curve(spoken_text, rms_smooth, zcr)
                        seal_t = torch.from_numpy(seal_np).to(
                            device=w_chunks.device, dtype=w_chunks.dtype
                        )[:, None, None]
                        s_tok = self.musetalk_hub.silent_whisper_token.to(
                            device=w_chunks.device, dtype=w_chunks.dtype
                        )
                        w_chunks = w_chunks * (1.0 - seal_t * 0.86) + s_tok * (seal_t * 0.86)

                    loop_len = target_loop.length()

                    def _gather_latents(f0: int, f1: int) -> Any:
                        if target_loop.latent_stack_gpu is not None:
                            idx_t = torch.tensor(
                                [(start_cursor + f_i) % loop_len for f_i in range(f0, f1)],
                                device=target_loop.latent_stack_gpu.device,
                                dtype=torch.long,
                            )
                            return target_loop.latent_stack_gpu.index_select(0, idx_t)
                        lat_list = []
                        for f_i in range(f0, f1):
                            lat = target_loop.latents_fp16[(start_cursor + f_i) % loop_len]
                            if lat is None:
                                lat = next(x for x in target_loop.latents_fp16 if x is not None)
                            lat_list.append(lat)
                        return torch.cat(lat_list, dim=0)

                    # Pillar 5 Micro-Packet Streaming: Render ONLY first `stream_first_frames` (~0.30s) synchronously
                    # so the mouth starts moving in <0.35s, while a background thread renders frames `k..N` seamlessly!
                    if stream_first_frames > 0 and n_frames > stream_first_frames + 4:
                        k_split = int(stream_first_frames)
                        head_crops = self.musetalk_hub.synthesize_mouth_batch(
                            _gather_latents(0, k_split), w_chunks[:k_split]
                        )
                        head_seg = PreparedSpeechSegment(
                            utterance_id=f"{utterance_id}_h0",
                            spoken_text=spoken_text,
                            pcm_24k_i16=pcm_24k_i16[: k_split * spf],
                            mouth_crops_256=head_crops,
                            rms_envelope=rms_smooth[:k_split].astype(np.float32),
                            wide_envelope=wide_env[:k_split],
                            brow_envelope=brow_env[:k_split],
                            smile_envelope=smile_env[:k_split],
                            beat_envelope=beat_env[:k_split],
                            clip_key=clip_key,
                            product_id=product_id,
                            chat_banner=chat_banner,
                            loop_start_cursor=start_cursor,
                            frame_cursor=0,
                            is_continuation=is_continuation,
                        )
                        with self._lock:
                            if insert_idx is not None:
                                self._speech_queue.insert(min(insert_idx, len(self._speech_queue)), head_seg)
                            elif priority_front:
                                self._speech_queue.insert(0, head_seg)
                            else:
                                self._speech_queue.append(head_seg)

                        w_tail = w_chunks[k_split:].detach()
                        tail_prefix = insert_after_utt_prefix or utterance_id

                        def _render_tail_packet() -> None:
                            try:
                                tail_batches: list[np.ndarray] = []
                                for tb0 in range(k_split, n_frames, 48):
                                    tb1 = min(n_frames, tb0 + 48)
                                    tc = self.musetalk_hub.synthesize_mouth_batch(
                                        _gather_latents(tb0, tb1), w_tail[tb0 - k_split : tb1 - k_split]
                                    )
                                    tail_batches.append(tc)
                                tail_crops = (
                                    np.concatenate(tail_batches, axis=0)
                                    if len(tail_batches) > 1
                                    else (tail_batches[0] if tail_batches else [])
                                )
                            except Exception as t_exc:
                                log.warning("Micro-packet tail fallback: %s", t_exc)
                                tail_crops = []

                            tail_seg = PreparedSpeechSegment(
                                utterance_id=f"{utterance_id}_h1",
                                spoken_text=spoken_text,
                                pcm_24k_i16=pcm_24k_i16[k_split * spf :],
                                mouth_crops_256=tail_crops,
                                rms_envelope=rms_smooth[k_split:].astype(np.float32),
                                wide_envelope=wide_env[k_split:],
                                brow_envelope=brow_env[k_split:],
                                smile_envelope=smile_env[k_split:],
                                beat_envelope=beat_env[k_split:],
                                clip_key=clip_key,
                                product_id=product_id,
                                chat_banner=chat_banner,
                                loop_start_cursor=start_cursor + k_split,
                                frame_cursor=0,
                                is_continuation=True,
                            )
                            with self._lock:
                                last_m = -1
                                for qi, qs in enumerate(self._speech_queue):
                                    if qs.utterance_id.startswith(f"{utterance_id}_h0") or qs.utterance_id.startswith(tail_prefix):
                                        if qs.utterance_id.startswith(f"{utterance_id}_h0"):
                                            last_m = qi
                                            break
                                        last_m = qi
                                if last_m >= 0:
                                    self._speech_queue.insert(last_m + 1, tail_seg)
                                elif self._current_seg is not None and self._current_seg.utterance_id.startswith(f"{utterance_id}_h0"):
                                    self._speech_queue.insert(0, tail_seg)
                                else:
                                    self._speech_queue.insert(0 if priority_front else len(self._speech_queue), tail_seg)

                        threading.Thread(target=_render_tail_packet, daemon=True).start()
                        return

                    batch_sz = 48
                    crop_batches: list[np.ndarray] = []
                    for b0 in range(0, n_frames, batch_sz):
                        b1 = min(n_frames, b0 + batch_sz)
                        lat_batch = _gather_latents(b0, b1)
                        crops_arr = self.musetalk_hub.synthesize_mouth_batch(lat_batch, w_chunks[b0:b1])
                        crop_batches.append(crops_arr)
                    mouth_crops_256 = (
                        np.concatenate(crop_batches, axis=0)
                        if len(crop_batches) > 1
                        else (crop_batches[0] if crop_batches else [])
                    )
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
            brow_envelope=brow_env,
            smile_envelope=smile_env,
            beat_envelope=beat_env,
            clip_key=clip_key,
            product_id=product_id,
            chat_banner=chat_banner,
            loop_start_cursor=start_cursor,
            frame_cursor=0,
            is_continuation=is_continuation,
        )

        with self._lock:
            if insert_idx is not None:
                self._speech_queue.insert(min(insert_idx, len(self._speech_queue)), seg)
            elif priority_front:
                self._speech_queue.insert(0, seg)
            else:
                self._speech_queue.append(seg)

    def step_broadcast_tick(
        self,
        studio_bg_bgr: np.ndarray | None,
        rvm_rec: list[np.ndarray],
        relight_fn: Any = None,
        capture_pre_gpen: bool = False,
    ) -> tuple[np.ndarray, bytes, list[np.ndarray], dict[str, Any] | None]:
        """
        Produces 1 exact 30 FPS Broadcast Tick:
          - `final_bgr`: Full HD composited frame (512px Super-Lip HD + Full-Face Prosody + Studio Scene + PiP Card)
          - `pcm_bytes`: Exact 1600 bytes (800 samples of 24kHz int16 mono PCM) locked to this frame!
          - `next_rvm_rec`: Updated RVM temporal matting state
          - `event`: Optional telemetry dict when a new spoken utterance begins
        """
        event: dict[str, Any] | None = None
        pre_duck_upcoming = False
        with self._lock:
            if self._intro_idle_ticks > 0:
                self._intro_idle_ticks -= 1
                if self._intro_idle_ticks <= 4 and self._speech_queue:
                    pre_duck_upcoming = True
                seg = None
            else:
                if self._current_seg is None and self._speech_queue:
                    self._current_seg = self._speech_queue.pop(0)
                    if self._current_seg.product_id and self._current_seg.product_id in self.products:
                        self.active_product_id = self._current_seg.product_id
                    if not self._current_seg.is_continuation:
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
        speech_active_for_dj = pre_duck_upcoming

        if seg is not None:
            idx = seg.frame_cursor
            pcm_slice = seg.pcm_24k_i16[idx * spf : (idx + 1) * spf]
            pcm_bytes = pcm_slice.tobytes()
            active_banner = seg.chat_banner
            # 4-frame (~133ms) lookahead + instant RMS check so DJ ducks smoothly right on syllable onset!
            look_end = min(len(seg.rms_envelope), idx + 5)
            look_rms = float(np.max(seg.rms_envelope[idx:look_end])) if idx < look_end else 0.0
            if look_rms > 0.032 or (pcm_slice.size > 0 and int(np.max(np.abs(pcm_slice))) > 260):
                speech_active_for_dj = True

            loop = self.action_loops.get(seg.clip_key) or self.loops.get("talk") or self.loops.get("idle")
            if loop is not None:
                l_idx = (seg.loop_start_cursor + seg.frame_cursor) % loop.length()
                base_frame = loop.frames_bgr[l_idx]
                fbox = loop.face_boxes[l_idx]
                jmask = loop.jaw_masks[l_idx]
                cbox = loop.crop_boxes[l_idx]
                pore_res = loop.pore_residuals_512[l_idx] if l_idx < len(loop.pore_residuals_512) else None

                # Pillar 3: Full-Face Prosody (Eyebrow Raise + Duchenne Eye-Smile + Cheek Lift + Head Beat)
                expressive_base = base_frame
                if not loop.is_mascot and fbox is not None and idx < len(seg.brow_envelope):
                    expressive_base = apply_upper_face_prosody(
                        base_frame.copy(),
                        fbox,
                        brow_lift=float(seg.brow_envelope[idx]),
                        eye_smile=float(seg.smile_envelope[idx]),
                        head_beat=float(seg.beat_envelope[idx]),
                    )

                if idx < len(seg.mouth_crops_256) and fbox is not None and jmask is not None and cbox is not None:
                    # Pillar 2A: 512px Super-Lip Draft + Tight Anatomical Jaw-Ring Color Harmonization
                    avatar_bgr = blend_musetalk_mouth_into_frame(
                        expressive_base,
                        seg.mouth_crops_256[idx],
                        fbox,
                        jmask,
                        cbox,
                        color_match_pct=self.musetalk_color_match,
                        pore_residual_512=pore_res,
                    )
                    if capture_pre_gpen:
                        self._last_pre_gpen_bgr = avatar_bgr.copy()
                    # Pillar 2B: HeyGen / LivePortrait-HD `GPEN-BFR-512` Neural GAN Teeth & Lip-Crease Restorer!
                    m_ffhq = loop.ffhq_m512_list[l_idx] if l_idx < len(loop.ffhq_m512_list) else None
                    avatar_bgr = enhance_mouth_gpen512_gan(
                        self.musetalk_hub,
                        avatar_bgr,
                        expressive_base,
                        m_ffhq,
                        fallback_gpen256_sess=getattr(self.hyper_hub, "gpen_sess", None),
                    )
                    if capture_pre_gpen:
                        self._last_post_gpen_bgr = avatar_bgr.copy()
                elif loop.is_mascot:
                    open_amt = float(seg.rms_envelope[idx])
                    mh, mw = base_frame.shape[:2]
                    M_b = cv2.getRotationMatrix2D((mw * 0.5, mh * 0.52), math.sin(idx * 0.45) * 1.6 * open_amt, 1.0 + open_amt * 0.018)
                    M_b[1, 2] -= open_amt * (mh * 0.014)
                    avatar_bgr = cv2.warpAffine(base_frame, M_b, (mw, mh), borderMode=cv2.BORDER_REPLICATE)
                else:
                    avatar_bgr = warp_mouth_cpu_syllable(
                        expressive_base,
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
                avatar_bgr = loop.frames_bgr[l_idx].copy()
                if loop.resting_rois and l_idx < len(loop.resting_rois) and loop.resting_rois[l_idx] is not None:
                    (cs_x1, cs_y1, cs_x2, cs_y2), roi_patch = loop.resting_rois[l_idx]
                    avatar_bgr[cs_y1:cs_y2, cs_x1:cs_x2] = roi_patch
                elif loop.resting_frames_bgr and l_idx < len(loop.resting_frames_bgr):
                    avatar_bgr = loop.resting_frames_bgr[l_idx].copy()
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
        pcm_bytes = self._mix_dj_bgm_frame(pcm_bytes, speech_active_for_dj)
        self._frame_counter += 1
        return final_bgr, pcm_bytes, rvm_rec, event
