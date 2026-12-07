# ==============================================================================
# U-NO Live Avatar Studio v3.0 — Standard Room All-in-One GPU Image (24GB VRAM)
# Pre-bakes:
#   1. GVCLab/PersonaLive (CVPR 2026) 3D Pose-Guided Streaming Diffusion
#   2. HyperSwap 256 Pro + XSeg Occlusion Shield + BiSeNet + GPEN-256 + Halo-Free RVM
#   3. Built-in Character Presets & DSLR f/1.4 Bokeh Studio Scenes
#
# Target GPUs: NVIDIA GeForce RTX 4090 (24GB) / NVIDIA L40S / NVIDIA L4 (24GB)
# ==============================================================================
FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04
LABEL org.opencontainers.image.source="https://github.com/suprombb3131-code/uno-live-avatar"
LABEL org.opencontainers.image.description="U-NO Live Avatar Studio v3.0 Standard 3D GPU Engine"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    UNO_MODEL_DIR=/opt/uno-live/models \
    UNO_TIER=standard \
    UNO_PRELOAD_PERSONALIVE=1 \
    UNO_PORT=8765

RUN apt-get update -qq && \
    apt-get install -y --no-install-recommends \
        ffmpeg \
        git \
        curl \
        ca-certificates \
        libgl1 \
        libglib2.0-0 \
        libgomp1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /opt/uno-live

# 1. Install Binary Wheel Stack for PersonaLive 3D Diffusion + ONNXRuntime-GPU 1.24.4
RUN python3 -m pip install --no-cache-dir --prefer-binary \
        "numpy>=1.26.4,<2.0.0" \
        "opencv-python-headless>=4.10.0.84" \
        "scipy>=1.13.0" \
        "fastapi>=0.115.0" \
        "uvicorn[standard]>=0.32.0" \
        "websockets>=13.1" \
        "onnxruntime-gpu==1.24.4" \
        "av" \
        "diffusers==0.27.2" \
        "transformers==4.38.2" \
        "accelerate==0.30.1" \
        "peft==0.10.0" \
        "huggingface_hub==0.25.2" \
        "hf_transfer" \
        "omegaconf==2.3.0" \
        "einops==0.8.0"

# 2. Copy HyperReal v3.0 Engine Modules
COPY gpu-worker/download_models.py /opt/uno-live/download_models.py
COPY gpu-worker/hyperreal_engine.py /opt/uno-live/hyperreal_engine.py
COPY gpu-worker/personalive_runner.py /opt/uno-live/personalive_runner.py
COPY gpu-worker/editalive_wan_runner.py /opt/uno-live/editalive_wan_runner.py
COPY gpu-worker/server.py /opt/uno-live/server.py

# 3. Pre-bake All 11 HyperReal ONNX Models + Full PersonaLive 3D Diffusion Weights (clean cache in same layer!)
RUN python3 /opt/uno-live/download_models.py /opt/uno-live/models && \
    python3 -c "from pathlib import Path; from personalive_runner import ensure_personalive_assets; ensure_personalive_assets(Path('/opt/uno-live/models'))" && \
    rm -rf /root/.cache /tmp/* /opt/uno-live/models/PersonaLive/pretrained_weights/**/.cache /opt/uno-live/models/PersonaLive/.cache

# 4. Pre-bake Character Presets & Photorealistic DSLR Studio Rooms
COPY cloudflare-worker/public/presets/ /opt/uno-live/models/presets/
COPY cloudflare-worker/public/scenes/ /opt/uno-live/models/scenes/

EXPOSE 8765

CMD ["python3", "-m", "uvicorn", "server:app", "--app-dir", "/opt/uno-live", "--host", "0.0.0.0", "--port", "8765", "--workers", "1"]
