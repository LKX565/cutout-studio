"""核心算法包：抠图引擎、背景合成、证件照构图。"""

from core.background import build_background, compose
from core.engine import CutoutEngine, engine
from core.idphoto import compose_id_photo, detect_face, subject_bbox

__all__ = [
    "CutoutEngine",
    "engine",
    "build_background",
    "compose",
    "compose_id_photo",
    "detect_face",
    "subject_bbox",
]
