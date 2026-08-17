# FlashVSR 视频超分服务

这是当前 `192.168.111.24` 上运行的 **FlashVSR v1.1 Tiny-Long 常驻视频超分服务** 的可重部署版本。

> 这份仓库只保存服务代码、部署模板和文档；**不保存模型权重、Python 虚拟环境、输入视频、输出视频、任务日志和任何 API Key**。模型权重约数 GB，不应该提交到 GitHub/GitLab。

## 1. 能做什么

FlashVSR 接收一个低清视频，使用常驻 GPU 的扩散式视频超分模型逐帧增强，再保留原视频的音频轨道，输出 MP4。

当前部署特点：

- 模型：`FlashVSR-v1.1-Tiny-Long`
- 运行方式：常驻模型，重复任务不重新加载权重
- 推理：单步流式视频超分，服务端串行执行 GPU 任务
- 编码：优先 NVIDIA `h264_nvenc`，失败时回退到 `libx264`
- 输出：保持原视频 FPS、时长和音频；输出尺寸按模型要求向下取整到 128 的倍数
- 前端：通过 H3 前端 `http://192.168.111.24:18300` 调用
- 内部服务：FlashVSR 只监听 `127.0.0.1:18302`，不直接暴露公网

上游项目和模型说明：

- 上游代码：[OpenImagingLab/FlashVSR](https://github.com/OpenImagingLab/FlashVSR)
- 上游模型：[JunhaoZhuang/FlashVSR-v1.1](https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1)
- 上游稀疏注意力：[mit-han-lab/Block-Sparse-Attention](https://github.com/mit-han-lab/Block-Sparse-Attention)

## 2. 服务架构

```text
浏览器
  │
  │  http://192.168.111.24:18300
  ▼
MiniMax H3 Frontend
  │  /api/flashvsr/*
  ▼
FlashVSR Worker 127.0.0.1:18302
  │
  ├── 常驻 FlashVSR-v1.1-Tiny-Long
  ├── 单 GPU 队列 + /run/lock/ltx-h3-gpu.lock
  ├── ffmpeg / NVENC 输入预处理和 MP4 输出
  └── 可选地与 H3 18290 / ComfyUI 18189 做任务串行协调

MiniMax H3 Gateway 127.0.0.1:18290
ComfyUI          127.0.0.1:18189
```

### GPU 协调规则

H3、LTX 和 FlashVSR 共用同一张 GPU。**不能让多个模型同时进行采样**，否则容易出现 CUDA OOM 或互相抢显存。

Worker 使用同一个文件锁：

```text
/run/lock/ltx-h3-gpu.lock
```

因此所有超分任务会进入单 GPU 队列。当前服务器的安全策略是：

- `FLASHVSR_MAX_TARGET_PIXELS=4500000`
- 普通 2K 任务保留 H3 常驻，不做无意义的卸载/重载
- 超过安全阈值的任务直接拒绝，避免 54 GiB 主机内存下触发系统 OOM
- 代码保留了高分辨率任务与 H3 释放/恢复的协调钩子；如果提高上限，必须先做显存、主机内存和恢复时间测试

## 3. 推荐输出档位

### 3.1 当前前端档位

| 前端按钮 | 典型用途 | 说明 |
|---|---|---|
| `近实时增强` | 需要较快预览 | 约 1.4K 级输出，速度最快 |
| `极速 1.8K` | 短视频快速交付 | 约 1792×1024 级输出 |
| `快速 2K` | 默认推荐 | 约 2048×1152 级输出，质量和速度平衡 |
| `高质 2×` | 保持放大 2 倍 | 例如 1344×768 → 2688×1536 |
| `高质 4×` | 低分辨率素材 | 适合较小输入；高分辨率输入可能被拒绝 |

服务 API 也支持 `scale=1.0` 到 `scale=4.0`。输出宽高的计算方式是：

```python
scaled_width = round(input_width * scale)
scaled_height = round(input_height * scale)
target_width = (scaled_width // 128) * 128
target_height = (scaled_height // 128) * 128
```

例如：

```text
576×1024 + scale=2 → 1152×2048
1344×768 + scale=2 → 2688×1536
1920×1088 + scale=2 → 3840×2176（当前 4.5M 像素保护会拒绝）
```

### 3.2 为什么不是随便输出 4K

FlashVSR 的显存和主机内存都会随 **目标分辨率、帧数、视频长度** 增长。当前服务器只有约 54 GiB 主机内存，4K 级输出在预处理、latent、解码、编码同时存在时可能触发：

```text
CUDA out of memory
Cannot allocate ... GiB
```

所以前端会在提交前计算目标尺寸，超过安全像素上限时提示改用 `快速 2K` 或 `极速 1.8K`。不要通过删掉保护直接长期跑 4K；如果确实需要 4K，建议单独机器、分段处理或降低并发。

## 4. 服务器目录

生产机目录约定如下：

```text
/agent-data/flashvsr/
├── .venv/                         # Python 3.11 虚拟环境，不进 Git
├── FlashVSR/                     # 上游代码，不进本仓库也可重新 clone
├── Block-Sparse-Attention/       # 稀疏注意力编译目录
├── models/
│   └── FlashVSR-v1.1/
│       ├── LQ_proj_in.ckpt
│       ├── TCDecoder.ckpt
│       ├── Wan2.1_VAE.pth
│       └── diffusion_pytorch_model_streaming_dmd.safetensors
├── service/
│   ├── flashvsr_worker.py
│   ├── flashvsr_engine.py
│   ├── run_flashvsr.py
│   └── requirements.flashvsr-runtime.txt
├── deployment/
├── inputs/                       # 临时上传视频
├── outputs/                      # 超分 MP4
├── jobs/                         # 任务 JSON 状态
└── logs/
    ├── worker.log
    └── jobs/
```

本仓库对应的可提交文件：

```text
service/flashvsr_worker.py
service/flashvsr_engine.py
service/run_flashvsr.py
service/requirements.flashvsr-runtime.txt
deployment/flashvsr-worker.service.example
scripts/deploy.sh
scripts/check_install.sh
README.md
.gitignore
```

## 5. 从零部署

以下命令以 Ubuntu、root 用户、`/agent-data/flashvsr` 为例。不要把模型权重提交到仓库。

### 5.1 系统依赖

```bash
apt-get update
apt-get install -y git git-lfs ffmpeg libgl1 libglib2.0-0 build-essential ninja-build

git lfs install
ffmpeg -hide_banner -encoders | grep -E 'h264_nvenc|hevc_nvenc'
ffprobe -version | head -n 1
nvidia-smi
```

`h264_nvenc` 可用时使用 NVENC 编码；如果没有 NVENC，服务会自动回退到 `libx264`，但编码速度会慢很多。

### 5.2 准备上游代码

```bash
mkdir -p /agent-data/flashvsr
cd /agent-data/flashvsr

git clone https://github.com/OpenImagingLab/FlashVSR FlashVSR

git clone https://github.com/mit-han-lab/Block-Sparse-Attention Block-Sparse-Attention
```

上游 README 建议 Python `3.11.13`。当前已验证的服务器运行时是 Python `3.11.x`、PyTorch `2.13.0+cu132`，GPU 为 NVIDIA RTX PRO 6000 Blackwell Workstation Edition。重新部署时，应以目标机器实际驱动和 CUDA 运行时为准，不要盲目复制当前机器的 `.venv`。

### 5.3 创建虚拟环境并安装依赖

```bash
python3.11 -m venv /agent-data/flashvsr/.venv
source /agent-data/flashvsr/.venv/bin/activate

python -m pip install -U pip setuptools wheel
python -m pip install -e /agent-data/flashvsr/FlashVSR
python -m pip install -r /path/to/flashvsr-service/service/requirements.flashvsr-runtime.txt

# Block-Sparse-Attention 编译可能占用较多内存，建议单独执行
cd /agent-data/flashvsr/Block-Sparse-Attention
python -m pip install packaging ninja
python setup.py install
```

如果仓库已 clone 到 `/agent-data/flashvsr-service`，最后一条依赖路径改成：

```bash
python -m pip install -r /agent-data/flashvsr-service/service/requirements.flashvsr-runtime.txt
```

验证 Python/CUDA：

```bash
/agent-data/flashvsr/.venv/bin/python - <<'PY'
import sys, torch
print("python:", sys.version)
print("torch:", torch.__version__)
print("torch cuda:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
PY
```

### 5.4 下载模型权重

推荐使用上游 `v1.1` 模型：

```bash
mkdir -p /agent-data/flashvsr/models
cd /agent-data/flashvsr/models

git lfs clone https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1 FlashVSR-v1.1
```

最终至少应存在：

```text
/agent-data/flashvsr/models/FlashVSR-v1.1/LQ_proj_in.ckpt
/agent-data/flashvsr/models/FlashVSR-v1.1/TCDecoder.ckpt
/agent-data/flashvsr/models/FlashVSR-v1.1/Wan2.1_VAE.pth
/agent-data/flashvsr/models/FlashVSR-v1.1/diffusion_pytorch_model_streaming_dmd.safetensors
```

检查权重是否真的下载而不是 Git LFS pointer：

```bash
find /agent-data/flashvsr/models/FlashVSR-v1.1 -maxdepth 1 -type f -printf '%f %s bytes\n' | sort
head -n 1 /agent-data/flashvsr/models/FlashVSR-v1.1/diffusion_pytorch_model_streaming_dmd.safetensors
```

如果大文件只有几十或几百字节，说明仍是 LFS pointer，需要重新执行：

```bash
cd /agent-data/flashvsr/models/FlashVSR-v1.1
git lfs pull
```

### 5.5 安装服务代码和 systemd

在 Git 仓库目录执行：

```bash
cd /path/to/flashvsr-service
bash scripts/deploy.sh
```

如果不使用脚本，等价操作是：

```bash
install -d /agent-data/flashvsr/service /agent-data/flashvsr/logs/jobs
install -m 0644 service/flashvsr_worker.py /agent-data/flashvsr/service/
install -m 0644 service/flashvsr_engine.py /agent-data/flashvsr/service/
install -m 0755 service/run_flashvsr.py /agent-data/flashvsr/service/
install -m 0644 service/requirements.flashvsr-runtime.txt /agent-data/flashvsr/service/
install -m 0644 deployment/flashvsr-worker.service.example /etc/systemd/system/flashvsr-worker.service

systemctl daemon-reload
systemctl enable --now flashvsr-worker.service
```

检查服务：

```bash
systemctl status flashvsr-worker.service --no-pager
curl -fsS http://127.0.0.1:18302/health | python -m json.tool
journalctl -u flashvsr-worker.service -n 100 --no-pager
```

正常健康信息类似：

```json
{
  "status": "ok",
  "service": "flashvsr",
  "model": "FlashVSR-v1.1-Tiny-Long",
  "mode": "resident",
  "resident": true,
  "active": 0,
  "queued": 0,
  "max_queue": 8,
  "scales": [1.0, 4.0]
}
```

## 6. 直接调用内部 API

内部 API 只绑定本机，适合调试。生产环境建议从前端 `18300` 调用，不要把 `18302` 暴露给外网。

### 6.1 准备输入视频

Worker 本身是私有任务执行器，不提供公开上传接口。生产环境使用前端的
`POST /api/flashvsr/assets/video`（见第 7 节）。如果需要在服务器上直接调试，先把视频复制成
`32 位十六进制 ID.mp4` 放进输入目录：

```bash
ASSET_ID=$(python -c 'import uuid; print(uuid.uuid4().hex)')
SOURCE_JOB_ID=$(python -c 'import uuid; print(uuid.uuid4().hex)')
cp /path/to/input.mp4 "/agent-data/flashvsr/inputs/${ASSET_ID}.mp4"
```

### 6.2 创建超分任务

```bash
JOB_JSON=$(curl -fsS -X POST \
  -H 'Content-Type: application/json' \
  -d "{\"source_file\":\"${ASSET_ID}.mp4\",\"source_provider\":\"upload\",\"source_job_id\":\"${SOURCE_JOB_ID}\",\"scale\":2}" \
  http://127.0.0.1:18302/jobs)

echo "$JOB_JSON" | python -m json.tool
JOB_ID=$(echo "$JOB_JSON" | python -c 'import json,sys; print(json.load(sys.stdin)["job_id"])')
```

如果是前端上传的视频，推荐使用前端路由（见下一节），因为前端会负责资产 ID、扩展名、路径安全和结果流式传输。

### 6.3 查询、取消和下载

```bash
curl -fsS http://127.0.0.1:18302/jobs/$JOB_ID | python -m json.tool

# 取消尚未完成的任务
curl -fsS -X POST http://127.0.0.1:18302/jobs/$JOB_ID/cancel | python -m json.tool

# 下载完成的视频
curl -fL http://127.0.0.1:18302/jobs/$JOB_ID/download \
  -o /tmp/flashvsr_upscaled.mp4
```

## 7. 从 H3 前端使用

打开：

```text
http://192.168.111.24:18300
```

### 7.1 上传原视频超分

1. 进入前端的超分区域。
2. 上传 MP4/MOV 等视频。
3. 选择 `近实时增强`、`极速 1.8K`、`快速 2K` 或 `高质 2×`。
4. 确认预计输出尺寸和内存提示。
5. 提交任务，等待状态从 `排队` → `运行` → `完成`。
6. 使用 `下载 MP4` 获取结果；浏览器无法直接预览时仍可下载后用本地播放器播放。

### 7.2 H3 生成后自动超分

前端可以对已经完成的 H3 R2V/FL2VA 任务追加 FlashVSR：

```text
H3 任务完成 → 点击“快速 2K/高质 2×” → FlashVSR 排队 → 下载超分结果
```

对应前端 API：

```text
POST /api/flashvsr/jobs/from-h3/{provider}/{h3_job_id}
Content-Type: application/json

{"scale": 2}
```

### 7.3 前端 API 路由

```text
POST   /api/flashvsr/assets/video
DELETE /api/flashvsr/assets/video/{asset_id}
POST   /api/flashvsr/jobs/from-upload/{asset_id}
POST   /api/flashvsr/jobs/from-h3/{provider}/{h3_job_id}
GET    /api/flashvsr/jobs/{job_id}
POST   /api/flashvsr/jobs/{job_id}/cancel
GET    /api/flashvsr/jobs/{job_id}/content
GET    /api/flashvsr/jobs/{job_id}/download
```

示例：

```bash
UPLOAD_JSON=$(curl -fsS -X POST \
  -F 'file=@input.mp4' \
  http://192.168.111.24:18300/api/flashvsr/assets/video)
ASSET_ID=$(echo "$UPLOAD_JSON" | python -c 'import json,sys; print(json.load(sys.stdin)["asset_id"])')

JOB_JSON=$(curl -fsS -X POST \
  -H 'Content-Type: application/json' \
  -d '{"scale":2}' \
  "http://192.168.111.24:18300/api/flashvsr/jobs/from-upload/$ASSET_ID")
JOB_ID=$(echo "$JOB_JSON" | python -c 'import json,sys; print(json.load(sys.stdin)["job_id"])')

watch -n 2 "curl -fsS http://192.168.111.24:18300/api/flashvsr/jobs/$JOB_ID"
curl -fL "http://192.168.111.24:18300/api/flashvsr/jobs/$JOB_ID/download" -o output_flashvsr.mp4
```

## 8. 实测速度和资源

以下是当前 `192.168.111.24` 的实测参考，不是固定 SLA：

| 输入 | 输出 | 视频时长 | 处理耗时 |
|---|---|---:|---:|
| 576×1024 | 1152×2048 | 15 秒 | 约 48 秒 |
| 576×1024 | 1152×2048 | 12 秒 | 约 35 秒 |
| 1920×1088 | 2048×1152 | 约 15 秒 | 约 50 秒 |

备注：

- 常驻模型启动/加载约 4–7 秒；后续任务不重复加载完整权重。
- 速度受输入帧数、目标分辨率、队列等待、NVENC 可用性和 H3 是否占用 GPU 影响。
- “实时”是上游模型在特定硬件/分辨率下的目标；当前这台服务器的实际端到端速度仍以任务记录为准。
- 扩大分辨率并不一定更快；目标像素、latent 和解码缓存会明显增加显存/内存。

查看当前 GPU：

```bash
watch -n 1 nvidia-smi
```

查看任务耗时和峰值记录：

```bash
find /agent-data/flashvsr/jobs -maxdepth 1 -type f -name '*.json' -print | sort | tail
find /agent-data/flashvsr/logs/jobs -maxdepth 1 -type f -print | sort | tail
```

## 9. 维护、备份和清理磁盘

### 9.1 先备份配置和代码

```bash
systemctl cat flashvsr-worker.service > /root/flashvsr-worker.service.backup.txt
mkdir -p /root/flashvsr-backup
cp -a /agent-data/flashvsr/service /root/flashvsr-backup/service-$(date +%Y%m%d-%H%M%S)
```

### 9.2 安全清理运行产物

确认没有任务运行后再执行：

```bash
systemctl stop flashvsr-worker.service

# 只清理任务产物和日志，不删除模型/虚拟环境
find /agent-data/flashvsr/outputs -type f -mtime +7 -delete
find /agent-data/flashvsr/inputs -type f -mtime +2 -delete
find /agent-data/flashvsr/jobs -type f -mtime +14 -delete
find /agent-data/flashvsr/logs/jobs -type f -mtime +14 -delete

systemctl start flashvsr-worker.service
```

查看占用：

```bash
du -h -d 1 /agent-data/flashvsr | sort -h
```

不要直接删除以下目录：

```text
/agent-data/flashvsr/models
/agent-data/flashvsr/.venv
/agent-data/flashvsr/FlashVSR
/agent-data/flashvsr/Block-Sparse-Attention
```

它们分别是模型、运行时和上游代码；删除后需要重新下载/编译。

### 9.3 更新服务代码

```bash
cd /path/to/flashvsr-service
git pull --ff-only
bash scripts/deploy.sh
systemctl restart flashvsr-worker.service
curl -fsS http://127.0.0.1:18302/health
```

`deploy.sh` 不会删除模型、输入、输出和任务记录。

## 10. 故障排查

### 服务启动后马上退出

```bash
systemctl status flashvsr-worker.service --no-pager
journalctl -u flashvsr-worker.service -n 200 --no-pager
```

常见原因：模型文件是 LFS pointer、缺少 `diffsynth`、Block-Sparse-Attention 未编译、CUDA/PyTorch 不匹配。

### `CUDA out of memory`

按以下顺序处理：

1. 改用 `快速 2K` 或 `极速 1.8K`。
2. 缩短视频，先分段超分再拼接。
3. 确认 H3/LTX 没有正在采样：`nvidia-smi`。
4. 等前一个任务完成，不要手动并发执行脚本。
5. 不要直接把 `FLASHVSR_MAX_TARGET_PIXELS` 调大。

### 主机内存不足或系统卡死

这通常不是单纯显存问题，而是输入帧、解码缓存、模型缓存和输出编码同时占用主机内存。优先降低目标像素、分段处理并清理旧输出。

### `h264_nvenc` 不可用

```bash
ffmpeg -hide_banner -encoders | grep nvenc
```

如果驱动/容器没有 NVENC，手动使用 CPU 编码测试：

```bash
FLASHVSR_ENCODER=libx264 systemctl restart flashvsr-worker.service
```

CPU 编码会明显变慢，确认环境后再恢复 `nvenc`。

### 浏览器预览失败

预览失败不代表任务失败。先检查：

```bash
curl -I http://192.168.111.24:18300/api/flashvsr/jobs/<JOB_ID>/content
curl -fL http://192.168.111.24:18300/api/flashvsr/jobs/<JOB_ID>/download -o result.mp4
ffprobe -v error -show_format -show_streams result.mp4
```

前端使用了下载接口作为兜底；下载后用 VLC、IINA 或 ffplay 检查文件。

## 11. Git 发布边界

允许提交：

```text
service/
deployment/
scripts/
README.md
.gitignore
```

禁止提交：

```text
.venv/
models/
inputs/
outputs/
jobs/
logs/
*.mp4
*.mov
*.mkv
*.safetensors
*.ckpt
*.pth
*.bin
.env
*secret*
*token*
```

如果需要保存模型版本，提交下载地址、版本号、文件校验和，不要提交权重本身。

## 12. 许可证和再部署说明

本仓库中的服务包装代码用于当前自有部署；FlashVSR、Block-Sparse-Attention 和模型权重分别遵循各自上游许可证和使用条款。重新发布前请保留上游版权/许可证文件，并确认模型权重的使用范围。

完整迁移顺序：

```text
1. clone 本仓库
2. 安装系统依赖和 Python/CUDA 环境
3. clone 上游 FlashVSR 和 Block-Sparse-Attention
4. 下载 FlashVSR-v1.1 权重
5. 执行 scripts/check_install.sh
6. 执行 scripts/deploy.sh
7. curl 检查 18302 /health
8. 从前端提交一次 1024×576 或更小的冒烟任务
```
