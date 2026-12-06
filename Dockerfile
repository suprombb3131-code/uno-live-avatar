# ==============================================================================
# U-NO Live Avatar Studio — All-in-One Standalone GPU Engine Image (v2.0)
# Pre-bakes CUDA 12.4 + cuDNN 9 + FFmpeg + ONNXRuntime-GPU 1.24.4 + All 11 SOTA
# Neural Models + Preset Portraits & DSLR Studio Scenes into /opt/uno-live!
#
# Zero runtime apt-get. Zero runtime pip install. Zero runtime model downloads.
# Boots straight into 30 FPS Uvicorn engine on ANY free NVIDIA L4 / RTX 4090 / L40S!
# ==============================================================================
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UNO_MODEL_DIR=/opt/uno-live/models \
    UNO_PORT=8765 \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH

# 1. Minimal OS runtime libraries + FFmpeg (with NVENC support) + Python 3.10/3.11
RUN apt-get update -qq && \
    apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        ffmpeg \
        ca-certificates \
        curl \
        libgl1 \
        libglib2.0-0 \
        libgomp1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /opt/uno-live

# 2. Pure Pre-Built Binary Wheel Python Stack (Zero Cython/g++ Build Needed!)
RUN python3 -m pip install --no-cache-dir --upgrade pip && \
    python3 -m pip install --no-cache-dir \
        "numpy>=1.26.4,<2.0.0" \
        "opencv-python-headless>=4.10.0.84" \
        "scipy>=1.13.0" \
        "fastapi>=0.115.0" \
        "uvicorn[standard]>=0.32.0" \
        "websockets>=13.1" \
        "onnxruntime-gpu==1.24.4"

# 3. Bake All 11 SOTA ONNX Neural Models Directly into the Image (/opt/uno-live/models)
COPY gpu-worker/download_models.py /opt/uno-live/download_models.py
RUN python3 /opt/uno-live/download_models.py /opt/uno-live/models

# 4. Bake Built-in Character Portraits & Photorealistic DSLR Studio Rooms
COPY cloudflare-worker/public/presets/ /opt/uno-live/models/presets/
COPY cloudflare-worker/public/scenes/ /opt/uno-live/models/scenes/

# 5. Copy HyperReal v2.0 Synthesis Engine & Streaming Server
COPY gpu-worker/hyperreal_engine.py /opt/uno-live/hyperreal_engine.py
COPY gpu-worker/server.py /opt/uno-live/server.py

EXPOSE 8765

CMD ["python3", "-m", "uvicorn", "server:app", "--app-dir", "/opt/uno-live", "--host", "0.0.0.0", "--port", "8765", "--workers", "1"]
