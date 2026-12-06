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

WORK_DIR = Path("/opt/uno-live")
if Path("/workspace").exists():
    WORK_DIR = Path("/workspace/uno-live")
TMP_DIR = WORK_DIR / "tmp"
MODEL_DIR = WORK_DIR / "models"
PRESET_DIR = MODEL_DIR / "presets"
SCENE_DIR = MODEL_DIR / "scenes"
LOG_FILE = WORK_DIR / "boot.log"
PORT = int(os.environ.get("UNO_PORT", "8765"))
ORIGIN = os.environ.get("UNO_LIVE_ORIGIN", "https://uno-live-avatar-studio.arunsuprom4.workers.dev").rstrip("/")
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"

STATUS = {
    "ok": False,
    "installing": True,
    "stage": "starting_supervisor",
    "error": "",
    "started_at": int(time.time()),
}


class ReusableHTTPServer(HTTPServer):
    allow_reuse_address = True


def log_line(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}\n"
    sys.stdout.write(line)
    sys.stdout.flush()
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line)


def tail_log(lines: int = 30) -> str:
    if not LOG_FILE.exists():
        return ""
    return "".join(LOG_FILE.read_text("utf-8", errors="replace").splitlines(True)[-lines:])


class BootHealthHandler(BaseHTTPRequestHandler):
    def do_HEAD(self):
        self.send_response(200)
        self.end_headers()

    def do_GET(self):
        payload = dict(STATUS)
        payload["log_tail"] = tail_log(30)
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        pass


def start_health_server() -> ReusableHTTPServer:
    httpd = ReusableHTTPServer(("0.0.0.0", PORT), BootHealthHandler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd


def run_cmd(cmd: list[str], env: dict | None = None) -> None:
    log_line("RUN: " + " ".join(cmd))
    with open(LOG_FILE, "a", encoding="utf-8") as lf:
        res = subprocess.run(cmd, stdout=lf, stderr=lf, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (exit {res.returncode}): {' '.join(cmd[:6])}")


def curl_download(url: str, dest: Path, force: bool = False) -> None:
    if not force and dest.exists() and dest.stat().st_size > 1024:
        return
    log_line(f"Downloading {url} -> {dest.name}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    run_cmd(["curl", "-fsSL", "-L", "--retry", "3", "-A", UA, url, "-o", str(tmp)])
    tmp.replace(dest)


def discover_cuda_ld_paths() -> str:
    paths: list[str] = []
    try:
        import torch

        tlib = os.path.join(os.path.dirname(torch.__file__), "lib")
        if os.path.isdir(tlib):
            paths.append(tlib)
    except Exception:
        pass
    for extra in ("/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu"):
        if os.path.isdir(extra):
            paths.append(extra)
    for sp in list(sys.path):
        nv_root = os.path.join(sp, "nvidia")
        if os.path.isdir(nv_root):
            paths.extend(glob.glob(os.path.join(nv_root, "*", "lib")))
    return ":".join(dict.fromkeys(paths))


def main() -> None:
    for d in (WORK_DIR, TMP_DIR, MODEL_DIR, PRESET_DIR, SCENE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(TMP_DIR)

    httpd = start_health_server()
    log_line(f"HyperReal v2.0 bootstrap listening on 0.0.0.0:{PORT}")

    try:
        if not shutil.which("ffmpeg") or not shutil.which("curl"):
            STATUS["stage"] = "installing_system_ffmpeg"
            deb_env = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
            run_cmd(["apt-get", "update", "-qq"], env=deb_env)
            run_cmd(
                ["apt-get", "install", "-y", "--no-install-recommends", "ffmpeg", "curl", "ca-certificates", "libgl1", "libglib2.0-0", "libgomp1"],
                env=deb_env,
            )

        # Pure wheel stack (zero Cython/insightface build — installs in ~18s if not pre-baked!)
        try:
            import cv2  # noqa: F401
            import fastapi  # noqa: F401
            import onnxruntime as _ort

            has_wheels = "CUDAExecutionProvider" in _ort.get_available_providers()
        except Exception:
            has_wheels = False

        if not has_wheels:
            STATUS["stage"] = "installing_fast_wheels"
            pip_cache = WORK_DIR / "pipcache"
            pip_cache.mkdir(parents=True, exist_ok=True)
            pip_env = dict(os.environ, TMPDIR=str(TMP_DIR), PIP_CACHE_DIR=str(pip_cache))
            run_cmd(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--prefer-binary",
                    "numpy>=1.26.4,<2.0.0",
                    "opencv-python-headless>=4.10.0.84",
                    "scipy>=1.13.0",
                    "fastapi>=0.115.0",
                    "uvicorn[standard]>=0.32.0",
                    "websockets>=13.1",
                    "onnxruntime-gpu==1.24.4",
                ],
                env=pip_env,
            )

        STATUS["stage"] = "fetching_hyperreal_v2_engine"
        curl_download(f"{ORIGIN}/api/gpu-download-models.py", WORK_DIR / "download_models.py", force=True)
        curl_download(f"{ORIGIN}/api/gpu-hyperreal-engine.py", WORK_DIR / "hyperreal_engine.py", force=True)
        curl_download(f"{ORIGIN}/api/gpu-worker-bundle.py", WORK_DIR / "server.py", force=True)

        STATUS["stage"] = "verifying_11_sota_models"
        run_cmd([sys.executable, str(WORK_DIR / "download_models.py"), str(MODEL_DIR)])

        STATUS["stage"] = "syncing_presets_and_scenes"
        for pid in ("preset_praew", "preset_nana", "preset_mintra", "preset_kin", "preset_airin_lp", "preset_luna_vtuber"):
            try:
                curl_download(f"{ORIGIN}/presets/{pid}.jpg", PRESET_DIR / f"{pid}.jpg")
            except Exception:
                pass
        for sid in ("modern_shelf", "beauty_counter", "luxury_penthouse", "fashion_boutique", "tech_neon"):
            try:
                curl_download(f"{ORIGIN}/scenes/{sid}.jpg", SCENE_DIR / f"{sid}.jpg")
            except Exception:
                pass

        ld_path = discover_cuda_ld_paths()
        STATUS["stage"] = "launching_hyperreal_v2"
        httpd.shutdown()
        httpd.server_close()
        httpd = None
        time.sleep(0.3)

        child_env = dict(os.environ)
        child_env["UNO_MODEL_DIR"] = str(MODEL_DIR)
        child_env["PYTHONPATH"] = f"{WORK_DIR}:{child_env.get('PYTHONPATH', '')}"
        if ld_path:
            child_env["LD_LIBRARY_PATH"] = ld_path + ":" + child_env.get("LD_LIBRARY_PATH", "")

        with open(LOG_FILE, "a", encoding="utf-8") as lf:
            uv_res = subprocess.run(
                [sys.executable, "-m", "uvicorn", "server:app", "--app-dir", str(WORK_DIR), "--host", "0.0.0.0", "--port", str(PORT), "--workers", "1"],
                cwd=str(WORK_DIR),
                env=child_env,
                stdout=lf,
                stderr=lf,
            )
        raise RuntimeError(f"Uvicorn exited with code {uv_res.returncode}")

    except Exception as exc:
        STATUS["installing"] = False
        STATUS["stage"] = "failed"
        STATUS["error"] = str(exc)
        log_line(f"ERROR: {exc}")
        if httpd is None:
            httpd = start_health_server()
        while True:
            time.sleep(30)


if __name__ == "__main__":
    main()
