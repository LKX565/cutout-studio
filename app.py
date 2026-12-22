"""CutOut Studio —— 基于 rembg 的智能抠图与证件照工作台。

后端只做三件事：
1. 接收图片并调用 core.engine 完成抠图；
2. 把抠图结果与背景、证件照规格组合成成品；
3. 把产物落盘并把 URL 返回给前端。
"""

from __future__ import annotations

import os
import time
import uuid
import zipfile
from dataclasses import dataclass, field

from flask import Flask, jsonify, request, send_from_directory
from PIL import Image

import config
from core import build_background, compose, compose_id_photo, engine
from core.utils import allowed_file, ensure_dir, fit_within, load_image

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH
app.config["JSON_AS_ASCII"] = False

ensure_dir(config.OUTPUT_DIR)
ensure_dir(os.path.dirname(config.YUNET_PATH))


# ---------------------------------------------------------------- 任务对象
@dataclass
class Job:
    job_id: str
    source: Image.Image
    cutout: Image.Image
    mask: Image.Image
    meta: dict = field(default_factory=dict)

    @property
    def dir(self) -> str:
        return ensure_dir(os.path.join(config.OUTPUT_DIR, self.job_id))

    def save(self, name: str, img: Image.Image, fmt: str = "PNG", **kwargs) -> str:
        path = os.path.join(self.dir, name)
        if fmt.upper() == "JPEG":
            img.convert("RGB").save(path, "JPEG", quality=95, dpi=kwargs.get("dpi", (300, 300)))
        else:
            img.save(path, "PNG")
        return name


JOBS: dict[str, Job] = {}
MAX_JOBS = 40


def _register(job: Job) -> None:
    JOBS[job.job_id] = job
    if len(JOBS) > MAX_JOBS:  # 只保留最近的任务，避免内存无限增长
        for old in sorted(JOBS, key=lambda k: JOBS[k].meta.get("created", 0))[: len(JOBS) - MAX_JOBS]:
            JOBS.pop(old, None)


def _file_url(job_id: str, name: str) -> str:
    return f"/files/{job_id}/{name}"


def _bust(name: str) -> str:
    """给静态产物加版本号，避免浏览器缓存旧图。"""
    return f"{name}?v={int(time.time() * 1000)}"


def _store_previews(job: Job) -> dict:
    """存一份最长边受限的预览图，浏览器加载更快。"""
    prev_src = fit_within(job.source)
    prev_cut = fit_within(job.cutout.convert("RGBA"))
    job.save("preview_source.png", prev_src)
    job.save("preview_cutout.png", prev_cut)
    return {
        "original": _file_url(job.job_id, "preview_source.png"),
        "cutout": _file_url(job.job_id, "preview_cutout.png"),
        "mask": _file_url(job.job_id, "preview_mask.png"),
        "full_cutout": _file_url(job.job_id, "cutout.png"),
        "size": list(job.source.size),
    }


def _bool(v) -> bool:
    return str(v).lower() in ("1", "true", "yes", "on")


# ---------------------------------------------------------------- 页面
@app.route("/")
def index():
    return send_from_directory(app.template_folder, "index.html")


@app.route("/files/<job_id>/<path:name>")
def job_file(job_id: str, name: str):
    directory = os.path.join(config.OUTPUT_DIR, job_id)
    return send_from_directory(directory, name)


# ---------------------------------------------------------------- 元信息
@app.get("/api/meta")
def api_meta():
    device = "CPU"
    try:
        device = engine.device_of(config.DEFAULT_MODEL)
    except Exception as exc:  # noqa: BLE001 模型未下载时不阻塞页面
        return jsonify({"error": f"模型未就绪: {exc}"}), 503

    return jsonify(
        {
            "models": [
                {"key": k, "label": v["label"], "desc": v["desc"], "device": engine.device_of(k)}
                for k, v in config.MODEL_CHOICES.items()
            ],
            "default_model": config.DEFAULT_MODEL,
            "device": device,
            "specs": [
                {"key": k, "label": v["label"], "size": f"{v['mm'][0]}×{v['mm'][1]}mm",
                 "px": f"{v['px'][0]}×{v['px'][1]}", "width": v["px"][0], "height": v["px"][1]}
                for k, v in config.ID_PHOTO_SPECS.items()
            ],
            "default_spec": config.DEFAULT_ID_SPEC,
            "colors": [{"key": k, "label": v["label"], "rgb": v["rgb"], "desc": v["desc"]}
                       for k, v in config.SOLID_COLORS.items()],
            "gradients": [{"key": k, "label": v["label"],
                           "colors": [list(c) for c in v["colors"]]}
                          for k, v in config.GRADIENT_PRESETS.items()],
            "default_head_ratio": config.DEFAULT_HEAD_RATIO,
            "max_batch": config.MAX_BATCH_FILES,
        }
    )


# ---------------------------------------------------------------- 抠图
def _segment_request(files_ok_msg: str = "未收到图片"):
    if "file" not in request.files:
        return None, jsonify({"error": files_ok_msg}), 400
    file = request.files["file"]
    if not file.filename or not allowed_file(file.filename):
        return None, jsonify({"error": "仅支持 png/jpg/jpeg/bmp/webp 格式"}), 400

    source = load_image(file)
    model = request.form.get("model", config.DEFAULT_MODEL)
    result = engine.segment(
        source,
        model=model,
        alpha_matting=_bool(request.form.get("alpha_matting", "0")),
        remove_small_ratio=float(request.form.get("remove_small", 0.02)),
        edge_shift=int(float(request.form.get("edge_shift", 0))),
        feather=float(request.form.get("feather", 1.0)),
    )

    job = Job(
        job_id=uuid.uuid4().hex[:12],
        source=source,
        cutout=result.cutout,
        mask=result.mask,
        meta={
            "created": time.time(),
            "model": result.model,
            "device": result.device,
            "elapsed_ms": result.elapsed_ms,
            "stage_ms": result.stage_ms,
        },
    )
    job.save("source.png", source)
    job.save("cutout.png", result.cutout)
    job.save("mask.png", result.mask)
    job.save("preview_mask.png", fit_within(result.mask.convert("RGB")))
    _register(job)
    return job, None, None


@app.post("/api/segment")
def api_segment():
    job, err, code = _segment_request()
    if err is not None:
        return err, code

    previews = _store_previews(job)
    return jsonify(
        {
            "job_id": job.job_id,
            "previews": previews,
            "stats": {
                "device": job.meta["device"],
                "model": job.meta["model"],
                "elapsed_ms": job.meta["elapsed_ms"],
                "stage_ms": job.meta["stage_ms"],
                "size": list(job.source.size),
                "subject_ratio": round(
                    float((job.mask.point(lambda p: 255 if p > 30 else 0).histogram()[255])
                          / (job.mask.width * job.mask.height)), 4),
            },
        }
    )


# ---------------------------------------------------------------- 背景替换
def _background_from_form(job: Job):
    kind = request.form.get("bg_kind", "transparent")
    option = request.form.get("bg_option")
    strength = float(request.form.get("blur_strength", 18))
    custom = None
    if kind == "image" and "bg_file" in request.files and request.files["bg_file"].filename:
        custom = load_image(request.files["bg_file"])
    return build_background(
        job.cutout.size, kind, option, custom=custom, source=job.source, blur_strength=strength
    )


@app.post("/api/render")
def api_render():
    job_id = request.form.get("job_id") or (request.json or {}).get("job_id")
    job = JOBS.get(job_id)
    if job is None:
        return jsonify({"error": "任务已过期，请重新上传图片"}), 404

    bg = _background_from_form(job)
    result = compose(job.cutout, bg)
    name = f"render_{int(time.time())}.png"
    job.save(name, result)

    preview = fit_within(result.convert("RGBA") if bg is None else result)
    prev_name = f"preview_{name}"
    job.save(prev_name, preview)
    return jsonify(
        {
            "url": _file_url(job.job_id, _bust(prev_name)),
            "download": _file_url(job.job_id, name),
            "transparent": bg is None,
        }
    )


# ---------------------------------------------------------------- 证件照
@app.post("/api/idphoto")
def api_idphoto():
    payload = request.get_json(silent=True) or {}
    job = JOBS.get(payload.get("job_id"))
    if job is None:
        return jsonify({"error": "任务已过期，请重新上传图片"}), 404

    spec = payload.get("spec", config.DEFAULT_ID_SPEC)
    color = payload.get("color", "blue")
    head_ratio = float(payload.get("head_ratio", config.DEFAULT_HEAD_RATIO))
    top_margin = float(payload.get("top_margin", 0.08))

    bg = build_background(config.ID_PHOTO_SPECS[spec]["px"], "solid", color)
    info = compose_id_photo(job.cutout, spec, bg, head_ratio=head_ratio, top_margin=top_margin)
    name = f"idphoto_{spec}_{int(time.time())}.jpg"
    job.save(name, info.image, fmt="JPEG", dpi=(config.ID_PHOTO_DPI, config.ID_PHOTO_DPI))

    preview = fit_within(info.image, 900)
    prev_name = f"preview_{name[:-4]}.png"
    job.save(prev_name, preview)

    return jsonify(
        {
            "url": _file_url(job.job_id, _bust(prev_name)),
            "download": _file_url(job.job_id, name),
            "spec": config.ID_PHOTO_SPECS[spec]["label"],
            "size": list(info.image.size),
            "dpi": config.ID_PHOTO_DPI,
            **info.to_dict(),
        }
    )


# ---------------------------------------------------------------- 批量处理
@app.post("/api/batch")
def api_batch():
    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "未收到图片"}), 400
    if len(files) > config.MAX_BATCH_FILES:
        return jsonify({"error": f"单次最多 {config.MAX_BATCH_FILES} 张"}), 400

    model = request.form.get("model", config.DEFAULT_MODEL)
    kind = request.form.get("bg_kind", "transparent")
    option = request.form.get("bg_option")
    alpha_matting = _bool(request.form.get("alpha_matting", "0"))

    batch_id = "batch_" + uuid.uuid4().hex[:10]
    batch_dir = ensure_dir(os.path.join(config.OUTPUT_DIR, batch_id))
    items, entries = [], []
    t0 = time.perf_counter()

    for idx, file in enumerate(files):
        if not file.filename or not allowed_file(file.filename):
            continue
        try:
            source = load_image(file)
            result = engine.segment(source, model=model, alpha_matting=alpha_matting)
            bg = build_background(result.cutout.size, kind, option, source=source)
            out = compose(result.cutout, bg)
            out = out.convert("RGB") if bg is not None else out

            stem = os.path.splitext(os.path.basename(file.filename))[0][:24] or f"img{idx}"
            name = f"{idx:02d}_{stem}.png"
            path = os.path.join(batch_dir, name)
            out.save(path, "PNG")
            entries.append((path, name))
            items.append(
                {
                    "name": file.filename,
                    "url": f"/files/{batch_id}/{name}",
                    "elapsed_ms": result.elapsed_ms,
                    "device": result.device,
                }
            )
        except Exception as exc:  # noqa: BLE001 单张失败不中断整批
            items.append({"name": file.filename, "error": str(exc)})

    zip_name = "cutout_batch.zip"
    zip_path = os.path.join(batch_dir, zip_name)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path, name in entries:
            zf.write(path, name)
        if kind == "transparent":
            readme = "本压缩包为透明背景 PNG，可直接用于设计稿\n"
            zf.writestr("说明.txt", readme)

    return jsonify(
        {
            "batch_id": batch_id,
            "items": items,
            "zip": f"/files/{batch_id}/{zip_name}",
            "total_ms": round((time.perf_counter() - t0) * 1000, 1),
            "count": len(items),
        }
    )


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "文件超过 32MB 限制"}), 413


@app.errorhandler(Exception)
def on_error(exc: Exception):
    from werkzeug.exceptions import HTTPException

    if isinstance(exc, HTTPException):
        return exc  # 404 之类的正常 HTTP 错误原样返回
    import traceback

    traceback.print_exc()
    return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500


if __name__ == "__main__":
    print("=" * 56)
    print(" CutOut Studio  |  rembg 智能抠图与证件照工作台")
    print("=" * 56)
    try:
        print(f" 推理设备: {engine.device_of(config.DEFAULT_MODEL)}")
    except Exception as exc:  # noqa: BLE001
        print(f" 模型加载失败: {exc}")
        print(" 请先执行: python scripts/download_models.py")
    print(f" 输出目录: {config.OUTPUT_DIR}")
    print(" 访问地址: http://127.0.0.1:5000")
    print("=" * 56)
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
