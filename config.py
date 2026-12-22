"""全局配置：模型清单、证件照规格库、背景预设、运行参数。"""

from __future__ import annotations

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- 路径
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
SAMPLE_DIR = os.path.join(BASE_DIR, "samples")
MODEL_DIR = os.path.join(os.path.expanduser("~"), ".u2net")
YUNET_PATH = os.path.join(BASE_DIR, "models", "face_detection_yunet_2023mar.onnx")

# 上传限制与支持的格式
MAX_CONTENT_LENGTH = 32 * 1024 * 1024  # 单次请求 32MB
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp"}
MAX_BATCH_FILES = 30

# 预览用的最长边，避免把 8000px 的原图直接丢给浏览器
PREVIEW_MAX_SIDE = 1600

# ---------------------------------------------------------------- 抠图模型
# key 与 rembg 的模型名保持一致，前端只认 key
MODEL_CHOICES = {
    "u2net": {
        "label": "U2Net（通用，默认）",
        "desc": "通用显著性目标抠图，人像/商品/动物都适用，体积 168MB",
    },
    "isnet-general-use": {
        "label": "ISNet（高精度）",
        "desc": "边缘更干净的通用模型，细发丝、镂空结构表现更好",
    },
    "u2net_human_seg": {
        "label": "U2Net-Human（人像专用）",
        "desc": "针对人体分割训练，证件照、人像换背景首选",
    },
    "u2netp": {
        "label": "U2NetP（轻量快速）",
        "desc": "4MB 小模型，速度约为 U2Net 的 5 倍，适合批量预览",
    },
}
DEFAULT_MODEL = "u2net"

# ---------------------------------------------------------------- 证件照规格
# (宽mm, 高mm, 宽px, 高px) —— 像素值按 300dpi 标准冲印尺寸换算
ID_PHOTO_SPECS = {
    "one_inch": {"label": "一寸", "mm": (25, 35), "px": (295, 413)},
    "small_one": {"label": "小一寸", "mm": (22, 32), "px": (260, 378)},
    "big_one": {"label": "大一寸", "mm": (33, 48), "px": (390, 567)},
    "two_inch": {"label": "二寸", "mm": (35, 49), "px": (413, 579)},
    "small_two": {"label": "小二寸", "mm": (35, 45), "px": (413, 531)},
    "big_two": {"label": "大二寸", "mm": (35, 53), "px": (413, 626)},
    "three_inch": {"label": "三寸", "mm": (55, 84), "px": (649, 991)},
    "five_inch": {"label": "五寸", "mm": (89, 127), "px": (1050, 1500)},
    "us_visa": {"label": "美国签证", "mm": (51, 51), "px": (600, 600)},
    "jp_visa": {"label": "日本签证", "mm": (45, 45), "px": (531, 531)},
}
DEFAULT_ID_SPEC = "one_inch"
ID_PHOTO_DPI = 300

# 证件照头部高度占成品高度的比例（摄影行业惯例 0.6~0.7）
DEFAULT_HEAD_RATIO = 0.68

# ---------------------------------------------------------------- 背景预设
SOLID_COLORS = {
    "white": {"label": "纯白", "rgb": (255, 255, 255), "desc": "通用证件照"},
    "blue": {"label": "标准蓝", "rgb": (67, 142, 219), "desc": "毕业证/求职"},
    "red": {"label": "标准红", "rgb": (205, 45, 47), "desc": "结婚证/部分签证"},
    "gray": {"label": "浅灰", "rgb": (217, 217, 217), "desc": "职业形象照"},
    "dark": {"label": "深蓝灰", "rgb": (45, 62, 80), "desc": "商务头像"},
}

# (起始色, 结束色, 渐变角度)，由程序实时绘制，无需额外素材
GRADIENT_PRESETS = {
    "ocean": {"label": "深海蓝", "colors": ((28, 63, 111), (86, 168, 216)), "angle": 90},
    "mint": {"label": "薄荷绿", "colors": ((16, 92, 81), (132, 214, 178)), "angle": 90},
    "sunset": {"label": "暖阳橙", "colors": ((255, 152, 86), (255, 213, 129)), "angle": 120},
    "violet": {"label": "紫罗兰", "colors": ((63, 43, 150), (143, 152, 214)), "angle": 100},
    "graphite": {"label": "石墨灰", "colors": ((38, 41, 46), (120, 128, 140)), "angle": 90},
    "peach": {"label": "蜜桃粉", "colors": ((255, 189, 192), (255, 238, 228)), "angle": 110},
}
