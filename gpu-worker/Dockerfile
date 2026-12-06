FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UNO_MODEL_DIR=/workspace/uno-live/models \
    UNO_PORT=8765

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libavdevice-dev libavfilter-dev libopus-dev libvpx-dev pkg-config curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY server.py /app/server.py
COPY bootstrap-runpod.sh /app/bootstrap-runpod.sh
RUN chmod +x /app/bootstrap-runpod.sh

EXPOSE 8765
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8765"]
