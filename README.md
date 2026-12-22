# CutOut Studio · 基于 rembg 的智能抠图与证件照工作台

在开源项目 [rembg](https://github.com/danielgatis/rembg)（U²-Net / ISNet 系列显著性目标分割）的基础上，扩展实现的一套**可交互的智能抠图应用**：不只输出透明 PNG，还提供可控的边缘后处理、背景替换、**证件照自动构图**与批量出图能力。

> 计算机视觉课程设计 · 图像分割方向
> 原项目仅提供「输入图片 → 输出透明 PNG」的命令行/库接口，本项目在其上完成了 4 个具有实际使用价值的功能扩展。

![界面预览](report/screenshots/02_cutout.png)

## 一、功能特性

| 功能 | 说明 | 相对原项目的扩展 |
| --- | --- | --- |
| 多模型抠图 | u2net / isnet-general-use / u2net_human_seg / u2netp 一键切换 | 原项目需手动改命令行参数，这里做了统一调度与热缓存 |
| 边缘可控后处理 | 边缘收缩/外扩、羽化半径、碎片剔除强度三档可调，另支持 Alpha Matting | rembg 仅有一个布尔开关 `post_process_mask` |
| 背景替换 | 透明 / 纯色 / 线性渐变（6 套预设）/ 原图景深虚化 / 自定义上传 | 原项目只能指定一个纯色 `bgcolor` |
| **证件照生成** | 10 种规格（一寸~五寸、美签、日签）、自动人脸定位、头部占比与留白可调、300dpi 输出 | 原项目完全没有的能力，为本项目核心扩展 |
| 批量处理 | 多图上传、逐张统计耗时、打包 ZIP 下载 | 原项目需自己写脚本循环 |
| Web 交互界面 | 拖拽上传、前后对比滑块、实时参数调节、结果对比 | 原项目只有 CLI |

## 二、效果预览

| 抠图结果（前后对比） | 背景替换 |
| --- | --- |
| ![](report/screenshots/02_cutout.png) | ![](report/screenshots/03_background.png) |

| 证件照一键生成 | 批量处理 |
| --- | --- |
| ![](report/screenshots/04_idphoto.png) | ![](report/screenshots/05_batch.png) |

## 三、环境配置

- 测试环境：Windows 11 · Python 3.10.11 · NVIDIA RTX 4050 Laptop 6GB（驱动 CUDA 12.7）
- 推理后端：ONNX Runtime 1.23.2（CUDA EP，不可用时自动回退 CPU）

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 下载模型权重（默认从 HuggingFace 镜像拉取，避免 GitHub 直连失败）
python scripts/download_models.py

# 3. 启动 Web 服务
python app.py
# 浏览器打开 http://127.0.0.1:5000
```

如果没有 GPU，把 `requirements.txt` 里的 `onnxruntime-gpu` 换成 `onnxruntime`，并删除 `nvidia-*` 三行即可，代码会自动使用 CPU。

### 命令行用法

```bash
# 批量抠图 + 渐变背景 + 生成一寸照
python scripts/run_examples.py --input samples --out outputs/demo \
    --model u2net --bg gradient:ocean --idphoto one_inch --id-color blue

# CPU / GPU、各模型耗时对比
python scripts/benchmark.py --input samples/portrait_2.jpg --runs 5
```

## 四、项目结构

```
.
├── app.py                  # Flask 后端：上传、抠图、合成、批量、下载
├── config.py               # 模型清单 / 证件照规格库 / 背景预设
├── core
│   ├── engine.py           # 抠图引擎：ONNX Runtime 调度 + 掩码三级后处理
│   ├── background.py       # 纯色 / 渐变 / 虚化 / 自定义背景生成与合成
│   ├── idphoto.py          # YuNet 人脸检测 + 证件照几何构图
│   └── utils.py            # 图像读写、缩放、编码
├── static
│   ├── css/style.css       # 界面样式
│   └── js/app.js           # 前端交互逻辑
├── templates/index.html    # 单页界面
├── scripts
│   ├── download_models.py  # 模型权重下载（含镜像回退）
│   ├── run_examples.py     # 命令行演示
│   └── benchmark.py        # 性能测试
├── samples/                # 演示图片
├── report/                 # 实验报告与运行截图
└── requirements.txt
```

## 五、HTTP 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/meta` | 模型、证件照规格、背景预设、当前推理设备 |
| POST | `/api/segment` | multipart：`file` + 模型与后处理参数，返回任务 ID 与预览图 |
| POST | `/api/render` | multipart：`job_id` + 背景参数，返回换背景成品 |
| POST | `/api/idphoto` | JSON：`job_id` + 规格 + 底色 + 构图参数，返回 300dpi 证件照 |
| POST | `/api/batch` | multipart：多张 `files`，返回结果列表与 ZIP |
| GET | `/files/<job_id>/<name>` | 读取产物文件 |

## 六、性能数据

测试图 900×1350，每组重复 5 次取均值（详见 `python scripts/benchmark.py`）：

| 模型 | 设备 | 纯抠图 (ms) | +Alpha Matting (ms) |
| --- | --- | --- | --- |
| u2net | GPU (CUDA) | 69.9 | 1905.1 |
| u2net | CPU | 301.2 | 2283.6 |
| isnet-general-use | GPU (CUDA) | 199.1 | 3578.7 |
| isnet-general-use | CPU | 887.2 | 4562.9 |
| u2net_human_seg | GPU (CUDA) | 71.0 | 1350.2 |
| u2net_human_seg | CPU | 322.1 | 1551.2 |
| u2netp | GPU (CUDA) | 58.9 | 4653.7 |
| u2netp | CPU | 174.5 | 5009.8 |

GPU 推理相比 CPU 提速约 3~4.5 倍；开启 Alpha Matting 后 pymatting 的图割求解在 CPU 上完成，成为主要耗时项。

## 七、踩坑记录（详见实验报告）

1. rembg 官方权重从 GitHub Releases 下载，国内直连失败 → 改为 HuggingFace 镜像 + 代理双源回退。
2. OpenCV 4.11+ / 5.x 的 ONNX 导入器无法解析 YuNet 人脸模型 → 锁定 `opencv-python==4.10.0.84`。
3. onnxruntime CUDA EP 报 `Could not locate cudnn_engines_tensor_ir64_9.dll` → pip 安装的 `nvidia-*` 库不在 PATH，需手动注入。
4. OpenCV 在 Windows 下打不开含中文的路径 → 模型文件自动复制到纯英文目录再加载。

## 八、致谢与参考

- [rembg](https://github.com/danielgatis/rembg)：抠图推理与 Alpha Matting 实现
- [U²-Net](https://github.com/xuebinqin/U-2-Net)、[IS-Net](https://github.com/xuebinqin/DIS)：分割网络
- [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)：人脸检测
- [PyMatting](https://github.com/pymatting/pymatting)：alpha 估计与前景估计
