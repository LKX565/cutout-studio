"""背景生成与合成：纯色 / 线性渐变 / 自定义图片 / 原图虚化。

这是本项目的第二层扩展 —— rembg 只输出透明 PNG，
本项目在此之上补齐了「背景替换」能力，渐变由程序实时绘制，不依赖外部素材。
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from config import GRADIENT_PRESETS, SOLID_COLORS


def solid_background(size: tuple[int, int], color) -> Image.Image:
    """纯色背景，color 支持预设 key 或 (r, g, b)。"""
    if isinstance(color, str):
        color = SOLID_COLORS.get(color, SOLID_COLORS["white"])["rgb"]
    return Image.new("RGB", size, tuple(color))


def gradient_background(
    size: tuple[int, int],
    start=(28, 63, 111),
    end=(86, 168, 216),
    angle: float = 90.0,
) -> Image.Image:
    """生成任意角度的线性渐变背景（angle 为渐变方向，单位度）。"""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rad = np.deg2rad(angle)
    proj = xx * np.cos(rad) + yy * np.sin(rad)
    span = proj.max() - proj.min()
    t = (proj - proj.min()) / (span if span > 1e-6 else 1.0)

    c0 = np.array(start, dtype=np.float32)
    c1 = np.array(end, dtype=np.float32)
    arr = c0[None, None, :] * (1.0 - t[..., None]) + c1[None, None, :] * t[..., None]
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8), "RGB")


def preset_gradient(size: tuple[int, int], name: str) -> Image.Image:
    preset = GRADIENT_PRESETS.get(name, GRADIENT_PRESETS["ocean"])
    return gradient_background(size, preset["colors"][0], preset["colors"][1], preset["angle"])


def cover_resize(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    """等比缩放并居中裁剪，铺满目标尺寸（background-size: cover 的效果）。"""
    tw, th = size
    sw, sh = img.size
    scale = max(tw / sw, th / sh)
    nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
    resized = img.resize((nw, nh), Image.LANCZOS)
    left = (nw - tw) // 2
    top = (nh - th) // 2
    return resized.crop((left, top, left + tw, top + th))


def blurred_background(
    source: Image.Image,
    size: tuple[int, int],
    strength: float = 18.0,
    dim: float = 0.92,
) -> Image.Image:
    """把原图缩小再放大并模糊，模拟大光圈景深虚化。"""
    base = cover_resize(source.convert("RGB"), size)
    small = base.resize((max(8, base.width // 12), max(8, base.height // 12)), Image.BILINEAR)
    blur = small.resize(base.size, Image.BICUBIC).filter(
        ImageFilter.GaussianBlur(radius=max(0.0, strength) * 0.6)
    )
    return ImageEnhance.Brightness(blur).enhance(dim)


def build_background(
    size: tuple[int, int],
    kind: str,
    option: str | None = None,
    custom: Image.Image | None = None,
    source: Image.Image | None = None,
    blur_strength: float = 18.0,
) -> Image.Image | None:
    """按前端参数构造背景层，返回 None 表示保留透明。"""
    if kind == "transparent":
        return None
    if kind == "solid":
        return solid_background(size, option or "white")
    if kind == "gradient":
        return preset_gradient(size, option or "ocean")
    if kind == "image" and custom is not None:
        return cover_resize(custom.convert("RGB"), size)
    if kind == "blur" and source is not None:
        return blurred_background(source, size, blur_strength)
    return None


def compose(cutout: Image.Image, background: Image.Image | None) -> Image.Image:
    """把带 alpha 的前景合成到背景上；背景为 None 时保留透明通道。"""
    if background is None:
        return cutout
    base = background.convert("RGBA")
    if cutout.size != base.size:
        cutout = cutout.resize(base.size, Image.LANCZOS)
    base.alpha_composite(cutout)
    return base
