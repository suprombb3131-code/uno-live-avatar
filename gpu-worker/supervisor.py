from concurrent.futures import ThreadPoolExecutor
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
if Path("/workspace").exists() and os.environ.get("UNO_USE_WORKSPACE", "0") == "1":
    WORK_DIR = Path("/workspace/uno-live")
TMP_DIR = WORK_DIR / "tmp"
MODEL_DIR = WORK_DIR / "models"
PRESET_DIR = MODEL_DIR / "presets"
SCENE_DIR = MODEL_DIR / "scenes"
LOG_FILE = WORK_DIR / "boot.log"
PORT = int(os.environ.get("UNO_PORT", "8765"))
TIER = os.environ.get("UNO_TIER", "autonomous").strip().lower()
ORIGIN = os.environ.get("UNO_LIVE_ORIGIN", "https://uno-live-avatar-studio.arunsuprom4.workers.dev").rstrip("/")
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"

STATUS = {
    "ok": False,
    "installing": True,
    "tier": TIER,
    "stage": "starting_autonomous_v4",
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


def tail_log(lines: int = 35) -> str:
    if not LOG_FILE.exists():
        return ""
    return "".join(LOG_FILE.read_text("utf-8", errors="replace").splitlines(True)[-lines:])


class BootHealthHandler(BaseHTTPRequestHandler):
    def do_HEAD(self):
        self.send_response(200)
        self.end_headers()

    def do_GET(self):
        payload = dict(STATUS)
        payload["log_tail"] = tail_log(35)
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
    if not force and dest.exists() and dest.stat().st_size > 256:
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
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    httpd = start_health_server()
    log_line(f"U-NO Autonomous v6.0 ({TIER}) bootstrap listening on 0.0.0.0:{PORT}")

    try:
        prebaked_ready = False
        try:
            import diffusers  # noqa: F401
            import edge_tts  # noqa: F401
            import fastapi  # noqa: F401
            import onnxruntime  # noqa: F401
            import uvicorn  # noqa: F401

            prebaked_ready = (
                bool(shutil.which("ffmpeg"))
                and (MODEL_DIR / "musetalkV15" / "unet.pth").exists()
                and (MODEL_DIR / "sd-vae-ft-mse").exists()
                and (MODEL_DIR / "whisper-tiny").exists()
            )
        except Exception as pre_exc:
            log_line(f"Pre-baked check note: {pre_exc}")
            prebaked_ready = False

        if prebaked_ready:
            STATUS["stage"] = "prebaked_hotsync_v6"
            log_line("Pre-baked MuseTalk 1.5 FP16 image detected! Skipping apt, pip, and model downloads (~0.5s fast path).")

            def _safe_hotsync(item: tuple[str, str]) -> None:
                ep, fname = item
                dest = WORK_DIR / fname
                tmp = dest.with_suffix(dest.suffix + ".part")
                try:
                    res = subprocess.run(
                        ["curl", "-fsSL", "-L", "--max-time", "5", "-A", UA, f"{ORIGIN}{ep}", "-o", str(tmp)],
                        capture_output=True,
                    )
                    if res.returncode == 0 and tmp.exists() and tmp.stat().st_size > 1000:
                        head = tmp.read_text("utf-8", errors="ignore")[:400]
                        if "import " in head or "from " in head or "#!/" in head or '"""' in head:
                            tmp.replace(dest)
                            return
                except Exception as sync_exc:
                    log_line(f"Hot-sync {fname} note (using pre-baked copy): {sync_exc}")
                try:
                    tmp.unlink(missing_ok=True)
                except Exception:
                    pass

            with ThreadPoolExecutor(max_workers=4) as pool:
                list(
                    pool.map(
                        _safe_hotsync,
                        [
                            ("/api/gpu-hyperreal-engine.py", "hyperreal_engine.py"),
                            ("/api/gpu-musetalk-runner.py", "musetalk_twin_runner.py"),
                            ("/api/gpu-autonomous-director.py", "autonomous_director.py"),
                            ("/api/gpu-worker-bundle.py", "server.py"),
                        ],
                    )
                )
        else:
            if not shutil.which("ffmpeg") or not shutil.which("curl"):
                STATUS["stage"] = "installing_system_tools"
                deb_env = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
                run_cmd(["apt-get", "update", "-qq"], env=deb_env)
                run_cmd(
                    [
                        "apt-get",
                        "install",
                        "-y",
                        "--no-install-recommends",
                        "ffmpeg",
                        "curl",
                        "ca-certificates",
                        "libgl1",
                        "libglib2.0-0",
                        "libgomp1",
                    ],
                    env=deb_env,
                )

            pip_cache = WORK_DIR / "pipcache"
            pip_cache.mkdir(parents=True, exist_ok=True)
            pip_env = dict(os.environ, TMPDIR=str(TMP_DIR), PIP_CACHE_DIR=str(pip_cache))

            # Lock existing CUDA-matched torch & torchvision so pip NEVER overwrites them!
            constraints_file = TMP_DIR / "torch_constraints.txt"
            pin_lines: list[str] = []
            try:
                import torch as _t

                pin_lines.append(f"torch=={_t.__version__.split('+')[0]}")
            except Exception:
                pass
            try:
                import torchvision as _tv

                pin_lines.append(f"torchvision=={_tv.__version__.split('+')[0]}")
            except Exception:
                pass
            constraint_args: list[str] = []
            if pin_lines:
                constraints_file.write_text("\n".join(pin_lines) + "\n", encoding="utf-8")
                constraint_args = ["-c", str(constraints_file)]

            STATUS["stage"] = "installing_autonomous_musetalk_wheels"
            pkgs = [
                "numpy>=1.26.4,<2.0.0",
                "opencv-python-headless>=4.10.0.84",
                "scipy>=1.13.0",
                "Pillow>=10.3.0",
                "fastapi>=0.115.0",
                "uvicorn[standard]>=0.32.0",
                "websockets>=13.1",
                "onnxruntime-gpu==1.24.4",
                "diffusers==0.30.3",
                "transformers==4.44.2",
                "accelerate==0.34.2",
                "safetensors>=0.4.5",
                "huggingface_hub>=0.25.2,<1.0.0",
                "hf_transfer",
                "av",
                "edge-tts>=7.0.0",
                "TikTokLive",
            ]
            core_pkgs = [p for p in pkgs if p != "TikTokLive"]
            run_cmd(
                [sys.executable, "-m", "pip", "install", "--no-cache-dir", "--prefer-binary", *constraint_args, *core_pkgs],
                env=pip_env,
            )
            try:
                run_cmd(
                    [sys.executable, "-m", "pip", "install", "--no-cache-dir", "--prefer-binary", *constraint_args, "TikTokLive"],
                    env=pip_env,
                )
            except Exception as exc:
                log_line(f"Optional TikTokLive install note: {exc}")

            STATUS["stage"] = "fetching_autonomous_v6_engine"
            curl_download(f"{ORIGIN}/api/gpu-download-models.py", WORK_DIR / "download_models.py", force=True)
            curl_download(f"{ORIGIN}/api/gpu-hyperreal-engine.py", WORK_DIR / "hyperreal_engine.py", force=True)
            curl_download(f"{ORIGIN}/api/gpu-musetalk-runner.py", WORK_DIR / "musetalk_twin_runner.py", force=True)
            curl_download(f"{ORIGIN}/api/gpu-autonomous-director.py", WORK_DIR / "autonomous_director.py", force=True)
            curl_download(f"{ORIGIN}/api/gpu-worker-bundle.py", WORK_DIR / "server.py", force=True)

            STATUS["stage"] = "verifying_base_onnx_models"
            run_cmd([sys.executable, str(WORK_DIR / "download_models.py"), str(MODEL_DIR)])

            STATUS["stage"] = "downloading_musetalk_v15_fp16_weights"
            run_cmd(
                [
                    sys.executable,
                    "-c",
                    f"import sys; sys.path.insert(0, {str(WORK_DIR)!r}); from pathlib import Path; "
                    f"from musetalk_twin_runner import ensure_musetalk_assets; ensure_musetalk_assets(Path({str(MODEL_DIR)!r}))",
                ],
                env=pip_env,
            )

        STATUS["stage"] = "syncing_presets_and_scenes"
        for pid in (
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
        ):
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
        STATUS["stage"] = "warming_musetalk_gpu_vram"
        log_line(f"Handing off port {PORT} to Uvicorn Autonomous v4.0 ...")
        httpd.shutdown()
        httpd.server_close()
        httpd = None
        time.sleep(0.3)

        child_env = dict(os.environ)
        child_env["UNO_MODEL_DIR"] = str(MODEL_DIR)
        child_env["UNO_TIER"] = TIER
        child_env["UNO_LOCAL_MODE"] = "0"
        child_env["PYTHONPATH"] = f"{WORK_DIR}:{child_env.get('PYTHONPATH', '')}"
        if ld_path:
            child_env["LD_LIBRARY_PATH"] = ld_path + ":" + child_env.get("LD_LIBRARY_PATH", "")

        with open(LOG_FILE, "a", encoding="utf-8") as lf:
            uv_res = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "server:app",
                    "--app-dir",
                    str(WORK_DIR),
                    "--host",
                    "0.0.0.0",
                    "--port",
                    str(PORT),
                    "--workers",
                    "1",
                ],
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
