"""抠图引擎：封装 rembg 推理 + ONNX Runtime 设备调度 + 掩码后处理。

这是本项目对 rembg 的第一层扩展：
1. 统一管理多个模型 session（按需加载、命中缓存），并自动优选 GPU 执行提供者；
2. 在 rembg 输出掩码的基础上追加「小连通域剔除 / 边缘收缩外扩 / 羽化」三级可控后处理；
3. 输出带耗时与设备信息的结构化结果，供 Web 前端展示。
"""

from __future__ import annotations

import glob
import os
import site
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
from rembg import new_session, remove

from config import DEFAULT_MODEL, MODEL_CHOICES


@dataclass
class SegmentResult:
    """一次抠图的完整产物。"""

    cutout: Image.Image                     # 带 alpha 的前景图
    mask: Image.Image                       # 单通道掩码（预览用）
    model: str
    device: str
    elapsed_ms: float
    stage_ms: dict = field(default_factory=dict)


def _extend_cuda_dll_path() -> None:
    """把 pip 安装的 nvidia-*/bin 目录加入 PATH。

    onnxruntime.preload_dlls() 只会预加载有限的几个库，
    cuDNN 9 在构建卷积算子图时还会按文件名动态加载 cudnn_engines_*，
    而 LoadLibrary 只认 PATH，这里补上这一环才能真正跑在 GPU 上。
    """
    if os.name != "nt":
        return
    try:
        candidates = list(site.getsitepackages()) + [site.getusersitepackages()]
    except Exception:  # noqa: BLE001 极端环境下 site 不可用则跳过
        return

    dll_dirs: list[str] = []
    for root in candidates:
        dll_dirs.extend(glob.glob(os.path.join(root, "nvidia", "*", "bin")))
    dll_dirs = [d for d in dll_dirs if os.path.isdir(d)]
    if not dll_dirs:
        return

    path = os.environ.get("PATH", "")
    missing = [d for d in dll_dirs if d not in path]
    if missing:
        os.environ["PATH"] = os.pathsep.join(missing + [path])


def _prepare_onnx_runtime() -> list[str]:
    """初始化 ONNX Runtime：加载 CUDA/cuDNN 动态库并给出可用提供者列表。"""
    _extend_cuda_dll_path()
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:  # noqa: BLE001 缺少 CUDA 依赖时静默回退到 CPU
            pass
    return ort.get_available_providers()


def provider_candidates() -> list[list[str]]:
    """按优先级返回候选执行提供者组合，第一个可用的会被采用。"""
    available = _prepare_onnx_runtime()
    candidates: list[list[str]] = []
    if "CUDAExecutionProvider" in available:
        candidates.append(["CUDAExecutionProvider", "CPUExecutionProvider"])
    candidates.append(["CPUExecutionProvider"])
    return candidates


class CutoutEngine:
    """线程安全的抠图引擎单例。"""

    def __init__(self) -> None:
        self._sessions: dict[str, object] = {}
        self._lock = threading.Lock()
        self._device_cache: dict[str, str] = {}

    # ------------------------------------------------------------ session
    def _build_session(self, model: str):
        last_err: Exception | None = None
        for providers in provider_candidates():
            try:
                return new_session(model, providers=providers)
            except Exception as exc:  # noqa: BLE001 CUDA 初始化失败则换 CPU 重试
                last_err = exc
        raise RuntimeError(f"模型 {model} 加载失败: {last_err}")

    def session(self, model: str):
        model = model if model in MODEL_CHOICES else DEFAULT_MODEL
        if model not in self._sessions:
            with self._lock:
                if model not in self._sessions:
                    self._sessions[model] = self._build_session(model)
        return self._sessions[model]

    def device_of(self, model: str) -> str:
        """查询某个模型实际使用的执行设备。"""
        if model not in self._device_cache:
            sess = self.session(model)
            try:
                used = sess.inner_session.get_providers()
            except AttributeError:
                used = ["CPUExecutionProvider"]
            self._device_cache[model] = "GPU (CUDA)" if "CUDAExecutionProvider" in used else "CPU"
        return self._device_cache[model]

    # ------------------------------------------------------------ 后处理
    @staticmethod
    def refine_alpha(
        alpha: np.ndarray,
        remove_small_ratio: float = 0.02,
        edge_shift: int = 0,
        feather: float = 1.0,
    ) -> np.ndarray:
        """对 rembg 输出的 alpha 掩码做后处理。

        remove_small_ratio: 小于「最大连通域面积 * ratio」的碎片被剔除，0 表示关闭
        edge_shift: >0 外扩（吃掉更多原背景），<0 收缩（去掉边缘残留的背景光晕）
        feather: 高斯羽化半径，让边缘过渡自然
        """
        if alpha.ndim != 2:
            raise ValueError("alpha 必须是单通道掩码")
        out = alpha.astype(np.uint8)

        if edge_shift:
            k = 2 * abs(int(edge_shift)) + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            if edge_shift > 0:
                out = cv2.dilate(out, kernel)
            else:
                out = cv2.erode(out, kernel)

        if remove_small_ratio and remove_small_ratio > 0:
            _, binary = cv2.threshold(out, 20, 255, cv2.THRESH_BINARY)
            num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
            if num > 1:
                areas = stats[1:, cv2.CC_STAT_AREA]
                largest = int(areas.max())
                keep = np.ones(num, dtype=bool)
                keep[0] = False
                keep[1:] = areas >= largest * float(remove_small_ratio)
                out = (out * keep[labels]).astype(np.uint8)

        if feather and feather > 0:
            out = cv2.GaussianBlur(out, (0, 0), float(feather))
        return out

    # ------------------------------------------------------------ 主流程
    def segment(
        self,
        img: Image.Image,
        model: str = DEFAULT_MODEL,
        alpha_matting: bool = False,
        remove_small_ratio: float = 0.02,
        edge_shift: int = 0,
        feather: float = 1.0,
    ) -> SegmentResult:
        t_start = time.perf_counter()
        sess = self.session(model)

        t0 = time.perf_counter()
        if alpha_matting:
            # pymatting 只对边缘带做重算，能得到半透明的发丝
            cutout = remove(
                img,
                session=sess,
                alpha_matting=True,
                alpha_matting_foreground_threshold=240,
                alpha_matting_background_threshold=10,
                alpha_matting_erode_size=10,
            )
            alpha = np.array(cutout.getchannel("A"))
        else:
            mask = remove(img, session=sess, only_mask=True)
            alpha = np.array(mask.convert("L"))
        t_infer = time.perf_counter()

        alpha = self.refine_alpha(alpha, remove_small_ratio, edge_shift, feather)
        t_refine = time.perf_counter()

        rgba = img.convert("RGBA")
        rgba.putalpha(Image.fromarray(alpha))

        return SegmentResult(
            cutout=rgba,
            mask=Image.fromarray(alpha),
            model=model,
            device=self.device_of(model),
            elapsed_ms=round((time.perf_counter() - t_start) * 1000, 1),
            stage_ms={
                "infer": round((t_infer - t0) * 1000, 1),
                "refine": round((t_refine - t_infer) * 1000, 1),
            },
        )

    def warmup(self, model: str = DEFAULT_MODEL) -> None:
        """首帧包含模型加载与算子初始化，提前跑一张小图让计时更真实。"""
        try:
            self.segment(Image.new("RGB", (256, 256), (200, 200, 200)), model=model)
        except Exception:  # noqa: BLE001 预热失败不影响主流程
            pass


engine = CutoutEngine()
