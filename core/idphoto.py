"""证件照智能构图：人脸检测 + 按行业规范自动裁切排版。

这是本项目最核心的功能扩展 —— rembg 本身只能输出透明前景图，
而证件照对「头顶留白、头部占比、人像居中」有严格构图要求，
本项目通过 YuNet 人脸检测估计头部位置，再反推裁切窗口，实现一键出片。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from config import ID_PHOTO_SPECS, YUNET_PATH
from core.utils import pil_to_cv

# 由 YuNet 人脸框反推头部范围的系数（经样本标定）
HEAD_TOP_FACTOR = 0.45   # 头顶 = 人脸框上沿 - 0.45 * 框高
CHIN_FACTOR = 1.08       # 下巴 = 人脸框上沿 + 1.08 * 框高
MAX_HEAD_RATIO = 0.85    # 头部占成品高度的上限，防止放大过度糊图


@dataclass
class FaceInfo:
    box: tuple[int, int, int, int]          # x, y, w, h
    eyes: tuple[tuple[float, float], tuple[float, float]]
    score: float

    @property
    def center_x(self) -> float:
        return self.box[0] + self.box[2] / 2


@dataclass
class ComposeInfo:
    """构图结果 + 便于在界面上展示的调试信息。"""

    image: Image.Image
    face: FaceInfo | None
    crop_box: tuple[float, float, float, float]
    head_top: float
    chin: float

    def to_dict(self) -> dict:
        d = {
            "crop_box": [round(v, 1) for v in self.crop_box],
            "head_top": round(self.head_top, 1),
            "chin": round(self.chin, 1),
            "face_detected": self.face is not None,
        }
        if self.face:
            d["face_box"] = list(self.face.box)
            d["face_score"] = round(self.face.score, 3)
        return d


_detector = None


def _readable_model_path(src: str) -> str:
    """OpenCV 在 Windows 下打不开含中文的路径，遇到非 ASCII 路径时复制到纯英文目录。"""
    try:
        src.encode("ascii")
        return src
    except UnicodeEncodeError:
        pass

    import shutil
    import tempfile

    candidates = [
        os.path.join(tempfile.gettempdir(), "cutout_studio_models"),
        os.path.join(os.environ.get("PUBLIC", r"C:\Users\Public"), "cutout_studio_models"),
    ]
    for dst_dir in candidates:
        try:
            dst_dir.encode("ascii")
        except UnicodeEncodeError:
            continue  # 例如临时目录位于中文用户名下，换下一个候选
        try:
            os.makedirs(dst_dir, exist_ok=True)
            dst = os.path.join(dst_dir, os.path.basename(src))
            if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(src):
                shutil.copyfile(src, dst)
            return dst
        except OSError:
            continue
    return src  # 全部失败时退回原路径，由调用方处理异常


def _get_detector():
    """惰性创建 YuNet 人脸检测器（模型随项目下载到 models/ 目录）。"""
    global _detector
    if _detector is None:
        if not os.path.exists(YUNET_PATH):
            return None
        _detector = cv2.FaceDetectorYN.create(
            _readable_model_path(YUNET_PATH),
            "",
            (320, 320),
            score_threshold=0.6,
            nms_threshold=0.3,
            top_k=50,
        )
    return _detector


def detect_face(img: Image.Image) -> FaceInfo | None:
    """返回面积最大的人脸；未检测到或模型缺失时返回 None。"""
    detector = _get_detector()
    if detector is None:
        return None

    bgr = pil_to_cv(img.convert("RGB"))
    h, w = bgr.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(bgr)
    if faces is None or len(faces) == 0:
        return None

    face = max(faces, key=lambda f: f[2] * f[3])
    x, y, fw, fh = [float(v) for v in face[:4]]
    right_eye = (float(face[4]), float(face[5]))
    left_eye = (float(face[6]), float(face[7]))
    return FaceInfo(box=(int(x), int(y), int(fw), int(fh)), eyes=(right_eye, left_eye), score=float(face[-1]))


def subject_bbox(alpha: Image.Image) -> tuple[int, int, int, int] | None:
    """从 alpha 掩码求前景外接框，作为无人脸时的兜底构图依据。"""
    arr = np.array(alpha)
    ys, xs = np.where(arr > 30)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


def _crop_with_padding(img: Image.Image, box: tuple[float, float, float, float]) -> Image.Image:
    """按浮点框裁切，越界部分用透明补齐，避免人像贴边被切掉。"""
    left, top, right, bottom = box
    left_i, top_i = int(np.floor(left)), int(np.floor(top))
    right_i, bottom_i = int(np.ceil(right)), int(np.ceil(bottom))
    canvas = Image.new("RGBA", (right_i - left_i, bottom_i - top_i), (0, 0, 0, 0))
    src_box = (max(0, left_i), max(0, top_i), min(img.width, right_i), min(img.height, bottom_i))
    if src_box[2] > src_box[0] and src_box[3] > src_box[1]:
        patch = img.crop(src_box)
        canvas.paste(patch, (src_box[0] - left_i, src_box[1] - top_i))
    return canvas


def compose_id_photo(
    cutout: Image.Image,
    spec: str,
    background: Image.Image,
    head_ratio: float = 0.68,
    top_margin: float = 0.08,
    face: FaceInfo | None = None,
) -> ComposeInfo:
    """把抠好的前景按证件照构图规则排布到目标尺寸上。

    head_ratio: 头部（头顶到下巴）占成品高度的比例
    top_margin: 头顶到成品上沿的留白比例
    """
    spec_conf = ID_PHOTO_SPECS.get(spec, ID_PHOTO_SPECS["one_inch"])
    out_w, out_h = spec_conf["px"]
    head_ratio = float(min(max(head_ratio, 0.45), MAX_HEAD_RATIO))

    if face is None:
        face = detect_face(cutout)

    if face is not None:
        fx, fy, fw, fh = face.box
        head_top = fy - HEAD_TOP_FACTOR * fh
        chin = fy + CHIN_FACTOR * fh
        head_h = max(chin - head_top, 1.0)
        scale = head_ratio * out_h / head_h
        center_x = face.center_x
    else:
        bbox = subject_bbox(cutout.getchannel("A")) if cutout.mode == "RGBA" else None
        if bbox is None:
            bbox = (0, 0, cutout.width, cutout.height)
        bx, by, bw, bh = bbox
        head_top = float(by)
        chin = float(by + bh)
        # 无脸兜底：整体主体高度占 0.82 成品高度
        scale = 0.82 * out_h / max(bh, 1)
        center_x = bx + bw / 2

    crop_w = out_w / scale
    crop_h = out_h / scale
    left = center_x - crop_w / 2
    top = head_top - (top_margin * out_h) / scale
    crop_box = (left, top, left + crop_w, top + crop_h)

    patch = _crop_with_padding(cutout.convert("RGBA"), crop_box)
    patch = patch.resize((out_w, out_h), Image.LANCZOS)

    canvas = background.convert("RGBA").resize((out_w, out_h), Image.LANCZOS)
    canvas.alpha_composite(patch)
    return ComposeInfo(
        image=canvas.convert("RGB"),
        face=face,
        crop_box=crop_box,
        head_top=head_top,
        chin=chin,
    )
