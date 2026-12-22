"""推理性能测试：对比不同模型 / 不同执行设备 / 是否开启 Alpha Matting 的耗时。

用法:
    python scripts/benchmark.py --input samples/portrait_2.jpg --runs 5
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rembg import new_session, remove  # noqa: E402

from config import MODEL_CHOICES  # noqa: E402
from core.engine import _prepare_onnx_runtime  # noqa: E402
from core.utils import load_image  # noqa: E402


def bench(model: str, providers: list[str], img, runs: int) -> tuple[float, float]:
    try:
        sess = new_session(model, providers=providers)
    except Exception as exc:  # noqa: BLE001 CUDA 不可用时跳过该组合
        print(f"  跳过 {model} / {providers[0]}: {exc}")
        return float("nan"), float("nan")

    remove(img, session=sess, only_mask=True)  # 预热，排除首次算子初始化
    infer = []
    for _ in range(runs):
        t0 = time.perf_counter()
        remove(img, session=sess, only_mask=True)
        infer.append((time.perf_counter() - t0) * 1000)

    t0 = time.perf_counter()
    remove(img, session=sess, alpha_matting=True)
    matting = (time.perf_counter() - t0) * 1000
    return statistics.mean(infer), matting


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="samples/portrait_2.jpg")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--models", nargs="*", default=list(MODEL_CHOICES))
    args = parser.parse_args()

    _prepare_onnx_runtime()
    img = load_image(args.input)
    print(f"测试图片: {args.input}  分辨率: {img.size[0]}×{img.size[1]}  重复次数: {args.runs}\n")

    header = f"| {'模型':<20} | {'设备':<12} | {'纯抠图(ms)':>11} | {'+AlphaMatting(ms)':>18} |"
    print(header)
    print("|" + "-" * 22 + "|" + "-" * 14 + "|" + "-" * 13 + "|" + "-" * 20 + "|")

    for model in args.models:
        for providers, label in ((["CUDAExecutionProvider", "CPUExecutionProvider"], "GPU (CUDA)"),
                                 (["CPUExecutionProvider"], "CPU")):
            mean, matting = bench(model, providers, img, args.runs)
            if mean != mean:  # NaN
                continue
            print(f"| {model:<20} | {label:<12} | {mean:>11.1f} | {matting:>18.1f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
