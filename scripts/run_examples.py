"""命令行演示脚本：对文件夹批量执行抠图 / 换背景 / 证件照，并输出耗时表格。

用法示例:
    python scripts/run_examples.py --input samples --out outputs/demo
    python scripts/run_examples.py --input samples --bg gradient:ocean
    python scripts/run_examples.py --input samples --idphoto one_inch --id-color blue
    python scripts/run_examples.py --input samples --model u2netp --repeat 3
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import ID_PHOTO_SPECS  # noqa: E402
from core import build_background, compose, compose_id_photo, detect_face, engine  # noqa: E402
from core.utils import allowed_file, load_image  # noqa: E402


def collect(path: str) -> list[str]:
    if os.path.isfile(path):
        return [path]
    files = []
    for name in sorted(os.listdir(path)):
        full = os.path.join(path, name)
        if os.path.isfile(full) and allowed_file(name):
            files.append(full)
    return files


def parse_bg(value: str):
    """把 gradient:ocean / solid:white 解析成 (kind, option)。"""
    if ":" in value:
        kind, option = value.split(":", 1)
        return kind, option
    return value, None


def main() -> int:
    parser = argparse.ArgumentParser(description="CutOut Studio 命令行演示")
    parser.add_argument("--input", default="samples", help="输入图片或文件夹")
    parser.add_argument("--out", default="outputs/demo", help="输出目录")
    parser.add_argument("--model", default="u2net", help="u2net / u2netp / isnet-general-use / u2net_human_seg")
    parser.add_argument("--bg", default="gradient:ocean", help="背景：transparent/solid:white/gradient:ocean/blur")
    parser.add_argument("--idphoto", default=None, help="生成证件照，值填规格 key，如 one_inch")
    parser.add_argument("--id-color", default="blue", help="证件照底色：white/blue/red/gray")
    parser.add_argument("--alpha-matting", action="store_true", help="启用精细边缘")
    parser.add_argument("--repeat", type=int, default=1, help="重复推理次数，用于测平均耗时")
    args = parser.parse_args()

    files = collect(args.input)
    if not files:
        print(f"未找到图片: {args.input}")
        return 1

    os.makedirs(args.out, exist_ok=True)
    print(f"设备: {engine.device_of(args.model)}   模型: {args.model}   共 {len(files)} 张\n")

    kind, option = parse_bg(args.bg)
    rows = []
    for path in files:
        img = load_image(path)
        times = []
        result = None
        for _ in range(max(1, args.repeat)):
            t0 = time.perf_counter()
            result = engine.segment(img, model=args.model, alpha_matting=args.alpha_matting)
            times.append((time.perf_counter() - t0) * 1000)

        stem = os.path.splitext(os.path.basename(path))[0]
        result.cutout.save(os.path.join(args.out, f"{stem}_cutout.png"))

        bg = build_background(result.cutout.size, kind, option, source=img)
        if bg is not None:
            compose(result.cutout, bg).convert("RGB").save(
                os.path.join(args.out, f"{stem}_bg.jpg"), quality=92
            )

        face_note = "-"
        if args.idphoto:
            spec = args.idphoto if args.idphoto in ID_PHOTO_SPECS else "one_inch"
            face = detect_face(img)
            id_bg = build_background(ID_PHOTO_SPECS[spec]["px"], "solid", args.id_color)
            info = compose_id_photo(result.cutout, spec, id_bg, face=face)
            info.image.save(
                os.path.join(args.out, f"{stem}_idphoto.jpg"), quality=95, dpi=(300, 300)
            )
            face_note = "命中" if face else "未检测到(兜底)"

        rows.append((os.path.basename(path), f"{img.size[0]}x{img.size[1]}",
                     f"{sum(times) / len(times):.0f}", f"{result.stage_ms['infer']:.0f}", face_note))

    print(f"{'图片':<22}{'分辨率':<14}{'平均总耗时(ms)':<18}{'推理(ms)':<12}{'人脸'}")
    print("-" * 76)
    for r in rows:
        print(f"{r[0]:<22}{r[1]:<14}{r[2]:<18}{r[3]:<12}{r[4]}")
    print(f"\n结果已保存到: {os.path.abspath(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
