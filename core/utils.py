"""图像读写、缩放、编码等通用工具。"""

from __future__ import annotations

import io
import os

import cv2
import numpy as np
from PIL import Image, ImageOps

from config import ALLOWED_EXTENSIONS, PREVIEW_MAX_SIDE


def load_image(src) -> Image.Image:
    """把上传文件 / 路径 / 字节流统一读成 RGB 的 PIL 图像，并修正 EXIF 方向。"""
    if hasattr(src, "read"):
        data = src.read()
        img = Image.open(io.BytesIO(data))
    elif isinstance(src, (bytes, bytearray)):
        img = Image.open(io.BytesIO(bytes(src)))
    elif isinstance(src, (str, os.PathLike)):
        img = Image.open(src)
    else:
        raise TypeError(f"不支持的图像来源: {type(src)}")

    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        # 已经带透明通道的图先铺白底，避免透明区域被当成背景色
        base = Image.new("RGB", img.size, (255, 255, 255))
        rgba = img.convert("RGBA")
        base.paste(rgba, mask=rgba.split()[-1])
        img = base
    else:
        img = img.convert("RGB")
    return img


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[-1].lower() in ALLOWED_EXTENSIONS


def fit_within(img: Image.Image, max_side: int = PREVIEW_MAX_SIDE) -> Image.Image:
    """按最长边等比缩放，仅用于浏览器预览。"""
    w, h = img.size
    if max(w, h) <= max_side:
        return img.copy()
    scale = max_side / max(w, h)
    return img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)


def pil_to_bytes(img: Image.Image, fmt: str = "PNG", **kwargs) -> bytes:
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img = img.convert("RGB")
        img.save(buf, "JPEG", quality=kwargs.get("quality", 95), dpi=kwargs.get("dpi", (300, 300)))
    else:
        img.save(buf, "PNG", optimize=True)
    return buf.getvalue()


def pil_to_cv(img: Image.Image) -> np.ndarray:
    """PIL(RGB) -> OpenCV(BGR)"""
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def cv_to_pil(arr: np.ndarray) -> Image.Image:
    """OpenCV(BGR) -> PIL(RGB)"""
    if arr.ndim == 2:
        return Image.fromarray(arr)
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def alpha_of(img: Image.Image) -> Image.Image:
    """取 RGBA 图像的 alpha 通道为单通道 L 图；无 alpha 则返回全白。"""
    if img.mode == "RGBA":
        return img.getchannel("A")
    return Image.new("L", img.size, 255)
