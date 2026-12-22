"""模型权重下载脚本。

rembg 官方通过 pooch 从 GitHub Releases 拉取 onnx 权重，国内网络常失败，
本脚本改为从 HuggingFace 镜像拉取，并落到 rembg 默认的 ~/.u2net 目录，
下载完成后 rembg 即可直接按模型名加载。

用法:
    python scripts/download_models.py                # 下载默认模型集
    python scripts/download_models.py --models u2netp # 只下载指定模型
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request

MODEL_DIR = os.path.join(os.path.expanduser("~"), ".u2net")

# 模型名 -> 备用下载地址列表（按顺序尝试）
MODEL_SOURCES = {
    "u2net.onnx": [
        "https://hf-mirror.com/tomjackson2023/rembg/resolve/main/u2net.onnx",
        "https://gh-proxy.com/https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx",
    ],
    "u2netp.onnx": [
        "https://hf-mirror.com/tomjackson2023/rembg/resolve/main/u2netp.onnx",
        "https://gh-proxy.com/https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx",
    ],
    "u2net_human_seg.onnx": [
        "https://hf-mirror.com/tomjackson2023/rembg/resolve/main/u2net_human_seg.onnx",
        "https://gh-proxy.com/https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net_human_seg.onnx",
    ],
    "isnet-general-use.onnx": [
        "https://hf-mirror.com/tomjackson2023/rembg/resolve/main/isnet-general-use.onnx",
        "https://gh-proxy.com/https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx",
    ],
}

DEFAULT_MODELS = list(MODEL_SOURCES)

# 证件照构图需要的人脸检测模型（OpenCV Zoo YuNet，约 230KB）
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
YUNET_DST = os.path.join(PROJECT_DIR, "models", "face_detection_yunet_2023mar.onnx")
YUNET_SOURCES = [
    "https://gh-proxy.com/https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
]


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def download(url: str, dst: str) -> None:
    tmp = dst + ".part"

    def hook(blocks: int, block_size: int, total: int) -> None:
        if total <= 0:
            return
        done = min(blocks * block_size, total)
        pct = done / total * 100
        sys.stdout.write(f"\r    {pct:5.1f}%  {human(done)} / {human(total)}")
        sys.stdout.flush()

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total > 0:
                sys.stdout.write(f"\r    {done / total * 100:5.1f}%  {human(done)} / {human(total)}")
                sys.stdout.flush()
    print()
    os.replace(tmp, dst)


def ensure_model(name: str) -> bool:
    dst = os.path.join(MODEL_DIR, name)
    if os.path.exists(dst) and os.path.getsize(dst) > 1024 * 1024:
        print(f"[skip] {name} 已存在 ({human(os.path.getsize(dst))})")
        return True
    for url in MODEL_SOURCES[name]:
        print(f"[get ] {name} <- {url}")
        try:
            download(url, dst)
            print(f"[ok  ] {name} 下载完成 ({human(os.path.getsize(dst))})")
            return True
        except Exception as exc:  # noqa: BLE001 网络不稳定时换下一个源
            print(f"         失败: {type(exc).__name__}: {exc}")
            part = dst + ".part"
            if os.path.exists(part):
                os.remove(part)
    print(f"[fail] {name} 全部下载源均不可用")
    return False


def ensure_yunet() -> bool:
    """下载 YuNet 人脸检测模型，供证件照自动构图使用。"""
    if os.path.exists(YUNET_DST) and os.path.getsize(YUNET_DST) > 100 * 1024:
        print(f"[skip] YuNet 已存在 ({human(os.path.getsize(YUNET_DST))})")
        return True
    os.makedirs(os.path.dirname(YUNET_DST), exist_ok=True)
    for url in YUNET_SOURCES:
        print(f"[get ] YuNet <- {url}")
        try:
            download(url, YUNET_DST)
            print(f"[ok  ] YuNet 下载完成 ({human(os.path.getsize(YUNET_DST))})")
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"         失败: {type(exc).__name__}: {exc}")
    print("[fail] YuNet 下载失败，证件照将退化为按主体轮廓构图")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="下载 rembg ONNX 模型权重")
    parser.add_argument(
        "--models",
        nargs="*",
        default=DEFAULT_MODELS,
        help="要下载的模型文件名，默认下载全部推荐模型",
    )
    parser.add_argument("--skip-yunet", action="store_true", help="跳过 YuNet 人脸模型")
    args = parser.parse_args()

    os.makedirs(MODEL_DIR, exist_ok=True)
    print(f"抠图模型目录: {MODEL_DIR}\n")

    failed = [m for m in args.models if not ensure_model(m)]
    if not args.skip_yunet:
        print()
        ensure_yunet()

    if failed:
        print(f"\n以下模型下载失败: {', '.join(failed)}")
        return 1
    print("\n全部模型就绪。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
