# EasyAnimate 阿里云 DSW A10 部署全记录

> 环境：阿里云 DSW A10 24G | NVIDIA Driver 550.54.15 | CUDA 12.4 | Python 3.12
> 模型：EasyAnimateV3-XL-2-InP-512x512（文生视频/图生视频）

---

## 一、一键安装脚本（下次启动直接运行）

```bash
# ===== 1. 系统底层依赖 =====
apt update && apt install -y libpng16-16

# ===== 2. 清理旧缓存，防止版本碎片 =====
pip cache purge
pip uninstall -y diffusers transformers huggingface-hub peft accelerate apex transformer-engine 2>/dev/null

# ===== 3. 核心依赖（版本锁死，严禁单独升级） =====
pip install torch==2.4.0 torchvision==0.19.0 --force-reinstall \
  -i http://mirrors.cloud.aliyuncs.com/pypi/simple/ --trusted-host mirrors.cloud.aliyuncs.com

pip install diffusers==0.28.2 transformers==4.37.2 huggingface-hub==0.20.3 \
  peft==0.9.0 accelerate==0.28.0 \
  --force-reinstall -i http://mirrors.cloud.aliyuncs.com/pypi/simple/ \
  --trusted-host mirrors.cloud.aliyuncs.com

# ===== 4. EasyAnimate 其他依赖（不含torch/transformers等已装库） =====
pip install opencv-python-headless numpy sentencepiece ftfy xformers \
  einops safetensors timm tomesd decord omegaconf imageio[ffmpeg] \
  albumentations tensorboard gradio==3.41.2 \
  -i http://mirrors.cloud.aliyuncs.com/pypi/simple/ \
  --trusted-host mirrors.cloud.aliyuncs.com

# ===== 5. 环境变量 =====
export PYTHONPATH=""
export HF_ENDPOINT="https://mirror.cloud.aliyuncs.com/huggingface"
export HF_HUB_OFFLINE=1

# ===== 6. 验证 =====
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| Torch:', torch.__version__)"
python -c "from diffusers import StableDiffusionPipeline; print('diffusers OK')"

# ===== 7. 生成视频 =====
cd /mnt/workspace/EasyAnimate
python predict_cat_walk.py
```

---

## 二、连环报错复盘

### 报错 1：NumPy 二进制 ABI 不兼容

**现象**：
```
ValueError: numpy.dtype size changed, may indicate binary incompatibility
```
**根因**：scipy/xformers 等 C 扩展库用 NumPy 1.x 编译，环境装了 NumPy 2.x。

**修复**：
```bash
pip install "numpy<2,>=1.22.4"
```

---

### 报错 2：libpng 动态库缺失

**现象**：
```
ImportError: libpng16-ef62451c.so.16.44.0: cannot open shared object file
```
**根因**：opencv-python 依赖系统 libpng，DSW 镜像未预装。

**修复**：
```bash
apt update && apt install -y libpng16-16
pip install opencv-python-headless --force-reinstall
```

---

### 报错 3：huggingface_hub 接口变更

**现象**：
```
from huggingface_hub import cached_download  # 已移除
cannot import name 'LocalEntryNotFoundError' from 'huggingface_hub.errors'
```
**根因**：新版 huggingface_hub 移除了 `cached_download`，将 `LocalEntryNotFoundError` 重命名为 `LocalTokenNotFoundError`。旧版 peft/diffusers 调用了已移除接口。

**修复**：
```bash
pip install huggingface-hub==0.20.3 peft==0.9.0 --force-reinstall
```

---

### 报错 4：CUDA Driver 版本不匹配

**现象**：
```
CUDA initialization: The NVIDIA driver on your system is too old
```
**根因**：DSW 环境 CUDA Driver = 12.4，但 pip 安装了需要 CUDA 13 的 torch 2.12.0。

**修复**：
```bash
pip install torch==2.4.0 torchvision==0.19.0 --force-reinstall
```

---

### 报错 5：transformer_engine 符号未定义

**现象**：
```
undefined symbol: _ZN3c104cuda29c10_cuda_check_implementationEiPKcS2_jb
```
**根因**：accelerate 自动依赖 transformer_engine，但该库用高版本 torch 编译，与 torch 2.4 不兼容。

**修复**：
```bash
pip uninstall -y transformer-engine
```

---

### 报错 6：apex fused_layer_norm 符号未定义

**现象**：
```
fused_layer_norm_cuda.so: undefined symbol: _ZNK3c1010TensorImpl15incref_pyobjectEv
```
**根因**：apex 编译版本与 torch 2.4 ABI 不兼容。

**修复**：
```bash
pip uninstall -y apex
rm -rf /usr/local/lib/python3.12/site-packages/apex /usr/local/lib/python3.12/site-packages/fused_layer_norm_cuda*
```

---

### 报错 7：py_deps 全局路径污染（关键！）

**现象**：pydantic、sentencepiece、cv2 等包不断从 `/mnt/workspace/py_deps/` 加载旧版本。

**根因**：DSW 镜像将 `/mnt/workspace/py_deps` 写死在 PYTHONPATH 环境变量中，优先级高于系统 site-packages。

**修复**：
```bash
export PYTHONPATH=""
```

---

## 三、版本锁死对照表

| 包名 | 锁定版本 | 说明 |
|------|---------|------|
| torch | 2.4.0+cu121 | 匹配 CUDA 12.4 Driver |
| torchvision | 0.19.0 | 与 torch 2.4.0 配套 |
| diffusers | 0.28.2 | EasyAnimate requirements 指定 |
| transformers | 4.37.2 | 与 diffusers 0.28.2 兼容 |
| huggingface-hub | 0.20.3 | 保留旧 API 接口 |
| peft | 0.9.0 | 适配 diffusers 0.28.2 |
| accelerate | 0.28.0 | 无 transformer_engine 依赖的版本 |
| numpy | 1.26.4 | C 扩展兼容，<2.0 |
| gradio | 3.41.2 | EasyAnimate requirements 指定 |

---

## 四、避坑规范

### 4.1 安装规范

1. **必须使用阿里云内网源**：`-i http://mirrors.cloud.aliyuncs.com/pypi/simple/ --trusted-host mirrors.cloud.aliyuncs.com`
2. **禁止分批零散安装**：依赖之间有严格的版本链约束，分批安装会导致版本碎片化
3. **使用 `--force-reinstall`**：覆盖旧版本残留，防止缓存冲突
4. **避免 `pip install` 升级已有包**：torch/transformers 等会连带升级 huggingface-hub 等高危依赖

### 4.2 PYTHONPATH 规范

- DSW 镜像的 `/mnt/workspace/py_deps` 目录包含大量与系统 site-packages 冲突的旧包
- 每次启动必须执行 `export PYTHONPATH=""` 或在脚本开头清理
- 建议将此命令写入 `~/.bashrc` 或 `activate_opencode.sh`

### 4.3 CUDA / Torch 规范

- **先检查**：`nvidia-smi` 查看 CUDA Driver 版本
- **再选择**：安装对应 CUDA 版本的 torch（CUDA 12.4 Driver → torch 2.4.0+cu121）
- **不要**直接用 `pip install torch`，它会拉最新版，要求 CUDA 13+
- **不要**信任 `requirements.txt` 中的 `torch>=2.2.0`，它不保证 CUDA 兼容性

### 4.4 模型加载规范

- 先确认模型文件已下载到 `models/Diffusion_Transformer/EasyAnimateV3-XL-2-InP-512x512/`
- 设置 `HF_HUB_OFFLINE=1` 禁止外网下载权重
- 使用 `/mnt/workspace/EasyAnimate/config/easyanimate_video_slicevae_motion_module_v3.yaml` 配置

### 4.5 显存管理（A10 24G）

- `video_length` 建议 ≤ 49 帧（约2秒），144帧会 OOM
- 使用 `pipeline.enable_model_cpu_offload()` 降低显存占用
- 采样步数 `num_inference_steps=25` 效果与速度平衡点

---

## 五、启动方式

### 5.1 命令行文生视频

```bash
cd /mnt/workspace/EasyAnimate
export PYTHONPATH=""
python predict_cat_walk.py
```

### 5.2 WebUI 界面

```bash
cd /mnt/workspace/EasyAnimate
export PYTHONPATH=""
python app.py --server 0.0.0.0 --server-port 7860
```

### 5.3 自定义 prompt

编辑 `predict_cat_walk.py` 中的 `prompt` 和 `video_length` 变量，或参考 `predict_t2v.py` 修改。

---

## 六、验证命令

```bash
# CUDA 可用
python -c "import torch; print(torch.cuda.is_available(), torch.__version__)"

# diffusers 导入
python -c "from diffusers import StableDiffusionPipeline; print('OK')"

# 模型加载
python -c "from easyanimate.models.transformer3d import Transformer3DModel; print('OK')"

# 生成视频
cd /mnt/workspace/EasyAnimate && python predict_cat_walk.py
```
