#!/usr/bin/env bash
mkdir -p /workspace/uno-live
cat << 'EOF_SUPERVISOR' > /workspace/uno-live/supervisor.py
import glob
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

WORK_DIR = Path("/workspace/uno-live")
DEPS_DIR = WORK_DIR / "pydeps"
MODEL_DIR = WORK_DIR / "models"
PRESET_DIR = MODEL_DIR / "presets"
LOG_FILE = WORK_DIR / "boot.log"
PORT = int(os.environ.get("UNO_PORT", "8765"))
ORIGIN = os.environ.get("UNO_LIVE_ORIGIN", "https://live.unoaistudio.com").rstrip("/")
UA = "Mozilla/5.0 (X11; Linux x86_64) Chrome/131.0.0.0"

STATUS = {
    "ok": False,
    "installing": True,
    "stage": "starting_supervisor",
    "error": "",
    "started_at": int(time.time()),
}

def log_line(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}\n"
    sys.stdout.write(line)
    sys.stdout.flush()
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line)

def tail_log(lines: int = 25) -> str:
    if not LOG_FILE.exists():
        return ""
    return "".join(LOG_FILE.read_text("utf-8", errors="replace").splitlines(True)[-lines:])

class BootHealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        payload = dict(STATUS)
        payload["log_tail"] = tail_log(20)
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        pass

def download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1024:
        return
    log_line(f"Downloading {url} -> {dest.name}")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as out:
        shutil.copyfileobj(r, out)
    tmp.replace(dest)

def run_cmd(cmd: list[str], env: dict | None = None) -> None:
    log_line("RUN: " + " ".join(cmd))
    with open(LOG_FILE, "a", encoding="utf-8") as lf:
        res = subprocess.run(cmd, stdout=lf, stderr=lf, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (exit {res.returncode}): {' '.join(cmd[:4])}")

def main() -> None:
    for d in (WORK_DIR, DEPS_DIR, MODEL_DIR, PRESET_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # Start temporary HTTP health server on PORT immediately so RunPod proxy returns 200 with live progress!
    httpd = HTTPServer(("0.0.0.0", PORT), BootHealthHandler)
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()
    log_line(f"Temporary bootstrap health server listening on 0.0.0.0:{PORT}")

    try:
        if not shutil.which("ffmpeg"):
            STATUS["stage"] = "installing_system_ffmpeg"
            deb_env = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
            run_cmd(["apt-get", "update", "-qq"], env=deb_env)
            run_cmd(
                [
                    "apt-get", "install", "-y", "--no-install-recommends",
                    "ffmpeg", "libavdevice-dev", "libavfilter-dev", "libopus-dev",
                    "libvpx-dev", "pkg-config", "curl", "ca-certificates",
                    "build-essential", "python3-dev",
                ],
                env=deb_env,
            )

        marker = DEPS_DIR / ".installed_v3"
        if not marker.exists():
            STATUS["stage"] = "installing_python_gpu_packages"
            run_cmd(
                [
                    sys.executable, "-m", "pip", "install", "--no-cache-dir",
                    "--target", str(DEPS_DIR),
                    "numpy>=1.26.4,<2.0.0",
                    "fastapi>=0.115.0",
                    "uvicorn[standard]>=0.32.0",
                    "aiortc>=1.9.0",
                    "opencv-python-headless>=4.10.0.84",
                    "scipy>=1.13.0",
                    "onnxruntime-gpu>=1.19.2",
                    "insightface>=0.7.3",
                ]
            )
            marker.write_text("ok", encoding="utf-8")

        STATUS["stage"] = "downloading_fp16_models"
        download_file(
            "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp16.onnx",
            MODEL_DIR / "rvm_mobilenetv3_fp16.onnx",
        )
        download_file(
            "https://huggingface.co/hacksider/deep-live-cam/resolve/main/inswapper_128_fp16.onnx",
            MODEL_DIR / "inswapper_128_fp16.onnx",
        )

        STATUS["stage"] = "downloading_preset_portraits"
        for pid in ("preset_praew", "preset_nana", "preset_mintra", "preset_kin", "preset_airin_lp", "preset_luna_vtuber"):
            try:
                download_file(f"{ORIGIN}/presets/{pid}.jpg", PRESET_DIR / f"{pid}.jpg")
            except Exception as pe:
                log_line(f"Preset {pid} warning: {pe}")

        STATUS["stage"] = "fetching_gpu_server_bundle"
        req = urllib.request.Request(f"{ORIGIN}/api/gpu-worker-bundle.py", headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as r:
            (WORK_DIR / "server.py").write_bytes(r.read())

        STATUS["stage"] = "launching_uvicorn_30fps_engine"
        log_line("Shutting down bootstrap HTTP listener and handing port over to Uvicorn...")
        httpd.shutdown()
        httpd.server_close()
        time.sleep(0.5)

        child_env = dict(os.environ)
        child_env["UNO_MODEL_DIR"] = str(MODEL_DIR)
        child_env["PYTHONPATH"] = f"{DEPS_DIR}:{WORK_DIR}:{child_env.get('PYTHONPATH', '')}"

        nv_dirs = []
        for sp in list(sys.path) + [str(DEPS_DIR)]:
            nv_root = os.path.join(sp, "nvidia")
            if os.path.isdir(nv_root):
                nv_dirs.extend(glob.glob(os.path.join(nv_root, "*", "lib")))
        if nv_dirs:
            child_env["LD_LIBRARY_PATH"] = ":".join(nv_dirs) + ":" + child_env.get("LD_LIBRARY_PATH", "")

        os.chdir(str(WORK_DIR))
        os.execvpe(
            sys.executable,
            [sys.executable, "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", str(PORT), "--workers", "1"],
            child_env,
        )

    except Exception as exc:
        STATUS["installing"] = False
        STATUS["stage"] = "failed"
        STATUS["error"] = str(exc)
        log_line(f"FATAL BOOTSTRAP ERROR: {exc}")
        while True:
            time.sleep(30)

if __name__ == "__main__":
    main()
EOF_SUPERVISOR
exec python3 /workspace/uno-live/supervisor.py
