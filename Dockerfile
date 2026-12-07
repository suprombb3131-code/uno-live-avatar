# ==============================================================================
# U-NO Autonomous AI Live Studio v6.0 — Pre-Baked MuseTalk 1.5 FP16 GPU Image
# Reduces RunPod Cold-Boot from ~2 minutes -> ~10-15 seconds!
#
# Pre-bakes into /opt/uno-live:
#   1. FFmpeg NVENC + ONNXRuntime-GPU 1.24.4 + Diffusers 0.30.3 + Transformers 4.44.2
#   2. Full MuseTalk 1.5 FP16 Weights (musetalkV15 UNet + SD-VAE-FT-MSE + Whisper-Tiny)
#   3. Base ONNX Models (SCRFD-2.5G, BiSeNet, Halo-Free RVM, LivePortrait 512)
#   4. NotoSansThai Typography + All 10 Official Presets & 5 DSLR Studio Scenes
# ==============================================================================
FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04
LABEL org.opencontainers.image.source="https://github.com/suprombb3131-code/uno-live-avatar"
LABEL org.opencontainers.image.description="U-NO Autonomous AI Live Studio v6.0 Pre-Baked MuseTalk 1.5 FP16 Engine"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    UNO_MODEL_DIR=/opt/uno-live/models \
    UNO_TIER=standard \
    UNO_PRELOAD_PERSONALIVE=1 \
    UNO_PRELOAD_MUSETALK=1 \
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

# 1. Lock base CUDA torch/torchvision and install MuseTalk 1.5 FP16 + ONNXRuntime-GPU wheels
RUN python3 -c "import pathlib, torch, torchvision; pathlib.Path('/tmp/constraints.txt').write_text(f'torch=={torch.__version__.split(\"+\")[0]}\ntorchvision=={torchvision.__version__.split(\"+\")[0]}\n')" && \
    python3 -m pip install --no-cache-dir --prefer-binary -c /tmp/constraints.txt \
        "numpy>=1.26.4,<2.0.0" \
        "opencv-python-headless>=4.10.0.84" \
        "scipy>=1.13.0" \
        "Pillow>=10.3.0" \
        "fastapi>=0.115.0" \
        "uvicorn[standard]>=0.32.0" \
        "websockets>=13.1" \
        "onnxruntime-gpu==1.24.4" \
        "diffusers==0.30.3" \
        "transformers==4.44.2" \
        "accelerate==0.34.2" \
        "safetensors>=0.4.5" \
        "huggingface_hub>=0.25.2,<1.0.0" \
        "hf_transfer" \
        "av" \
        "edge-tts>=7.0.0" && \
    (python3 -m pip install --no-cache-dir --prefer-binary -c /tmp/constraints.txt "TikTokLive" || true) && \
    rm -rf /root/.cache /tmp/*

# 2A. Pre-bake Base ONNX Models + Thai Font (Layer B — pulls in parallel on RunPod!)
COPY gpu-worker/download_models.py /opt/uno-live/download_models.py
COPY gpu-worker/musetalk_twin_runner.py /opt/uno-live/musetalk_twin_runner.py
RUN python3 /opt/uno-live/download_models.py /opt/uno-live/models && \
    python3 -c "import sys; sys.path.insert(0, '/opt/uno-live'); from pathlib import Path; from musetalk_twin_runner import ensure_thai_font; ensure_thai_font(Path('/opt/uno-live/models'))" && \
    rm -rf /root/.cache /tmp/*

# 2B. Pre-bake Full MuseTalk 1.5 FP16 Weights (UNet + SD-VAE-FT-MSE + Whisper-Tiny — zero download at boot!)
RUN python3 -c "import sys; sys.path.insert(0, '/opt/uno-live'); from pathlib import Path; from musetalk_twin_runner import ensure_musetalk_assets; ensure_musetalk_assets(Path('/opt/uno-live/models'))" && \
    find /opt/uno-live/models -name ".cache" -type d -prune -exec rm -rf {} + && \
    rm -rf /root/.cache /tmp/*

# 3. Copy Autonomous v6.0 Engine Modules, Official Presets & Studio Scenes + Fast Hot-Sync Entrypoint
COPY gpu-worker/hyperreal_engine.py /opt/uno-live/hyperreal_engine.py
COPY gpu-worker/autonomous_director.py /opt/uno-live/autonomous_director.py
COPY gpu-worker/personalive_runner.py /opt/uno-live/personalive_runner.py
COPY gpu-worker/editalive_wan_runner.py /opt/uno-live/editalive_wan_runner.py
COPY gpu-worker/server.py /opt/uno-live/server.py
COPY cloudflare-worker/public/presets/ /opt/uno-live/models/presets/
COPY cloudflare-worker/public/scenes/ /opt/uno-live/models/scenes/

RUN printf '#!/usr/bin/env bash\nset -e\nO="${UNO_LIVE_ORIGIN:-https://live.unoaistudio.com}"\ncurl -fsSL --max-time 5 "$O/api/gpu-hyperreal-engine.py" -o /opt/uno-live/hyperreal_engine.py || true\ncurl -fsSL --max-time 5 "$O/api/gpu-musetalk-runner.py" -o /opt/uno-live/musetalk_twin_runner.py || true\ncurl -fsSL --max-time 5 "$O/api/gpu-autonomous-director.py" -o /opt/uno-live/autonomous_director.py || true\ncurl -fsSL --max-time 5 "$O/api/gpu-worker-bundle.py" -o /opt/uno-live/server.py || true\nCUDA_PATHS=$(python3 -c "import glob, os, sys, torch; ps=[os.path.join(os.path.dirname(torch.__file__), \"lib\"), \"/usr/local/cuda/lib64\", \"/usr/lib/x86_64-linux-gnu\"]; [ps.extend(glob.glob(os.path.join(sp, \"nvidia\", \"*\", \"lib\"))) for sp in sys.path if os.path.isdir(os.path.join(sp, \"nvidia\"))]; print(\":\".join(dict.fromkeys(p for p in ps if os.path.isdir(p))))")\nexport LD_LIBRARY_PATH="${CUDA_PATHS}:${LD_LIBRARY_PATH}"\nexport PYTHONPATH="/opt/uno-live:${PYTHONPATH}"\nexec python3 -m uvicorn server:app --app-dir /opt/uno-live --host 0.0.0.0 --port "${UNO_PORT:-8765}" --workers 1\n' > /opt/uno-live/start-prebaked.sh && \
    chmod +x /opt/uno-live/start-prebaked.sh

EXPOSE 8765

CMD ["/opt/uno-live/start-prebaked.sh"]
