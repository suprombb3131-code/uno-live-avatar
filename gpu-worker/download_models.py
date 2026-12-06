#!/usr/bin/env python3
"""
Downloads and verifies all 11 SOTA ONNX models for U-NO HyperReal Synthesis Engine v2.0.
Uses native libcurl (`curl -fsSL -L`) for maximum multi-stream throughput (30+ MB/s).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

MODELS: list[tuple[str, str, int]] = [
    ("scrfd_2.5g.onnx", "https://huggingface.co/facefusion/models-3.0.0/resolve/main/scrfd_2.5g.onnx", 2_000_000),
    ("arcface_w600k_r50.onnx", "https://huggingface.co/facefusion/models-3.0.0/resolve/main/arcface_w600k_r50.onnx", 150_000_000),
    ("hyperswap_1a_256.onnx", "https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1a_256.onnx", 350_000_000),
    ("xseg_1.onnx", "https://huggingface.co/facefusion/models-3.1.0/resolve/main/xseg_1.onnx", 60_000_000),
    ("bisenet_resnet_18.onnx", "https://huggingface.co/facefusion/models-3.1.0/resolve/main/bisenet_resnet_18.onnx", 45_000_000),
    ("gpen_bfr_256.onnx", "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gpen_bfr_256.onnx", 65_000_000),
    ("live_portrait_feature_extractor.onnx", "https://huggingface.co/facefusion/models-3.0.0/resolve/main/live_portrait_feature_extractor.onnx", 2_500_000),
    ("live_portrait_motion_extractor.onnx", "https://huggingface.co/facefusion/models-3.0.0/resolve/main/live_portrait_motion_extractor.onnx", 95_000_000),
    ("live_portrait_generator.onnx", "https://huggingface.co/facefusion/models-3.0.0/resolve/main/live_portrait_generator.onnx", 190_000_000),
    ("live_portrait_stitcher.onnx", "https://huggingface.co/facefusion/models-3.0.0/resolve/main/live_portrait_stitcher.onnx", 100_000),
    ("rvm_mobilenetv3_fp16.onnx", "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp16.onnx", 6_000_000),
]


def fetch_one(dest_dir: Path, filename: str, url: str, min_bytes: int) -> str:
    target = dest_dir / filename
    if target.exists() and target.stat().st_size >= min_bytes:
        return f"cached: {filename} ({target.stat().st_size // 1048576} MB)"
    part = target.with_suffix(".onnx.part")
    curl_bin = shutil.which("curl")
    if curl_bin:
        subprocess.run(
            [curl_bin, "-fsSL", "-L", "--retry", "3", "-A", "Mozilla/5.0 (UNO-HyperReal/2.0)", url, "-o", str(part)],
            check=True,
        )
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (UNO-HyperReal/2.0)"})
        with urllib.request.urlopen(req, timeout=180) as resp, open(part, "wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
    size = part.stat().st_size
    if size < min_bytes:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded {filename} too small ({size} < {min_bytes})")
    part.replace(target)
    return f"downloaded: {filename} ({size // 1048576} MB)"


def main() -> None:
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("UNO_MODEL_DIR", "/opt/uno-live/models"))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading 11 SOTA ONNX models into {out_dir} ...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(fetch_one, out_dir, fn, url, mb): fn for fn, url, mb in MODELS}
        for fut in as_completed(futs):
            print("  [OK]", fut.result(), flush=True)
    print("All 11 ONNX models verified!", flush=True)


if __name__ == "__main__":
    main()
