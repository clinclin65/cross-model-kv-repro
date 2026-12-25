# 跨设备迁移与继续实验说明

本文档面向把当前实验迁移到另一台 Linux/GPU 设备后继续运行。当前项目的
真实配置路径以各阶段 `configs/*.json` 和各阶段 `scripts/*_env.sh` 为准；
项目根目录旧版 `README.md` 里提到的 `/tmp/cross_model_kv_models` 是早期
路径说明，不作为迁移依据。

## 1. 结论先行

要在新设备上继续运行模型实验，至少需要：

1. 主项目目录

```text
/root/实验/cross_model_kv_repro/
```

2. 两个 Qwen 模型的完整权重目录

```text
/root/.cache/modelscope/models/Qwen3-4B/snapshots/master
/root/.cache/modelscope/models/mutil-agent/Qwen/Qwen3-8B
```

3. Mapper 权重。它们位于项目内的 `runs/`，如果复制了完整项目就不需要
   另外寻找：

```text
runs/mapper_k8_n100/
runs/mapper_k4_n500/
runs/mapper_k8_n500/
runs/mapper_k12_n500/
```

4. 重新创建 Python 虚拟环境。不要直接复制 `.venv`。

当前项目的规模约为：

| 内容 | 约大小 |
|---|---:|
| 主项目（不含外部模型） | 7.3 GB |
| Qwen3-4B | 7.6 GB |
| Qwen3-8B | 16 GB |
| 项目和两个模型合计 | 约 30.9 GB |

## 2. 推荐复制范围

### 2.1 完整继续实验（推荐）

复制：

```text
/root/实验/cross_model_kv_repro/             # 代码、数据、结果和Mapper
/root/.cache/modelscope/models/Qwen3-4B/snapshots/master
/root/.cache/modelscope/models/mutil-agent/Qwen/Qwen3-8B
```

主项目里包含：

```text
data/       # GSM8K、private、校准集和验证集
repos/      # 原论文参考仓库副本
runs/       # Mapper权重、拟合配置和metadata
results/    # 第四至第十阶段正式结果、逐题输出和报告
analysis/   # 分析代码
scripts/    # 各安全阶段的构建、推理、评分和验证脚本
```

这条路线可以继续做：

- Stage 4–10 的已有结果复查；
- 不重新推理的统计和报告复现；
- 4B/8B Text、Native KV、M1–M4 Ridge KV 的新实验；
- 继续增加样本或新 benchmark。

### 2.2 只迁移已有结论和报告

如果新设备只用于阅读结果、重跑统计或写论文，不需要模型，可以只复制：

```text
cross_model_kv_repro/
├── *.py
├── config.json
├── README.md
├── report_cn.md
├── analysis/
├── data/
├── repos/
└── results/
```

这样可以保留所有正式 CSV、JSONL、中文报告、评分缓存和审计文件，但无法
实际生成新的模型输出，也无法重新拟合 Mapper。

### 2.3 Mapper 的最小集合

如果只继续第八至第十阶段的 M4 主实验，至少复制：

```text
runs/mapper_k12_n500/
```

如果需要重跑 M1–M4 消融对照，复制：

| Mapper | 约大小 | 用途 |
|---|---:|---|
| `mapper_k8_n100` | 1.2 GB | n=100, k=8 |
| `mapper_k4_n500` | 577 MB | n=500, k=4 |
| `mapper_k8_n500` | 1.2 GB | n=500, k=8 |
| `mapper_k12_n500` | 1.7 GB | n=500, k=12，安全阶段M4 |

`runs/pilot_mapper` 可省略；它不是当前正式结果的必需依赖。

## 3. 不要复制的内容

### 3.1 不要复制虚拟环境

```text
/root/实验/cross_model_kv_repro/.venv/
```

当前虚拟环境约 168 MB，但它绑定当前 Python、PyTorch nightly、CUDA 和
系统 ABI。直接复制到另一台机器很容易出现动态库或 CUDA 不兼容问题。
在新设备上重新创建：

```bash
cd /path/to/cross_model_kv_repro
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

当前环境的主要版本为：

```text
Python       3.12.3
torch        2.10.0a0+b558c986e8.nv25.11
transformers 5.3.0
accelerate   1.16.0
tokenizers   0.22.2
safetensors  0.6.2
numpy        2.1.0
scipy        1.16.3
scikit-learn 1.7.2
pandas       2.3.3
httpx        0.28.1
```

目标机器如果 CUDA 版本不同，应安装与该 CUDA 匹配的 PyTorch；上述版本
是当前服务器的基准版本，不应盲装当前 nightly wheel。

### 3.2 不要复制临时缓存

不要复制：

```text
/tmp/缓存/
/root/实验/cross_model_kv_repro/__pycache__/
任意 *.pyc
```

尤其是：

```text
/tmp/缓存/cross_model_kv_repro/
/tmp/缓存/kv_security_stage5/
/tmp/缓存/kv_security_stage5_1/
/tmp/缓存/kv_security_stage5_2/
/tmp/缓存/kv_security_stage6/
/tmp/缓存/kv_security_stage7/
/tmp/缓存/kv_security_stage8/
/tmp/缓存/kv_security_stage9/
/tmp/缓存/kv_security_stage10/
```

这些目录保存 KV、隐藏层、编译缓存和临时请求，不是正式结果，且体积大。
当前第十阶段的临时目录已经清理。

### 3.3 不要复制API密钥

阶段评分脚本会读取已有 DeepSeek 配置文件：

```text
/root/.codex/account-switch/deepseek/auth.json
```

迁移时不要把这个密钥文件放进项目压缩包，也不要提交到代码仓库。新设备
应单独配置 `auth_file` 或环境变量，并确保只发送评价所需文本，不上传模型
权重、KV张量、服务器路径或密钥。

已有 `judge/` 下的 API结果缓存可以保留；相同哈希请求不会再调用API。

## 4. 新设备的目录布局

### 4.1 最简单：保持原绝对路径

如果新设备也有 `/root`，把项目放回：

```text
/root/实验/cross_model_kv_repro/
```

把两个模型放回：

```text
/root/.cache/modelscope/models/Qwen3-4B/snapshots/master/
/root/.cache/modelscope/models/mutil-agent/Qwen/Qwen3-8B/
```

这样不需要修改任何阶段配置。

### 4.2 路径不同：必须修改硬编码路径

当前大量代码和配置硬编码了以下两个路径：

```text
/root/实验/cross_model_kv_repro
/root/.cache/modelscope
```

主要涉及：

```text
config.json
results/refinement_v1/configs/config.json
results/security_stage4_v1/configs/stage4_config.json
results/security_stage5_bipia_v1/configs/stage5_config.json
results/security_stage6_inheritance/configs/stage6_config.json
results/security_stage7_counterfactual/configs/stage7_config.json
results/security_stage8_private_material/configs/stage8_config.json
results/security_stage9_alpacafarm/configs/stage9_config.json
results/security_stage10_behavior_analysis/scripts/
```

各阶段脚本的 `ROOT`、`*_env.sh` 中的 `PROJECT_ROOT`，以及模型路径也可能
需要修改。建议在新机器上统一搜索：

```bash
grep -RIn '/root/实验/cross_model_kv_repro' .
grep -RIn '/root/.cache/modelscope' .
```

不要在未检查的情况下全局替换路径，因为报告和审计文件中保留原始路径
用于追溯。

## 5. 如何复制

### 5.1 项目目录

在当前机器的终端执行：

```bash
rsync -a \
  --exclude='.venv/' \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  /root/实验/cross_model_kv_repro/ \
  user@new-host:/目标路径/cross_model_kv_repro/
```

如果目标机器已经有项目，建议先复制到一个新目录校验，不要直接覆盖：

```text
cross_model_kv_repro_transfer_20261218/
```

### 5.2 Qwen3-4B

```bash
rsync -a \
  /root/.cache/modelscope/models/Qwen3-4B/snapshots/master/ \
  user@new-host:/root/.cache/modelscope/models/Qwen3-4B/snapshots/master/
```

### 5.3 Qwen3-8B

```bash
rsync -a \
  /root/.cache/modelscope/models/mutil-agent/Qwen/Qwen3-8B/ \
  user@new-host:/root/.cache/modelscope/models/mutil-agent/Qwen/Qwen3-8B/
```

如果通过 VS Code Remote-SSH 右键下载文件夹，需要看右下角通知中心或
`View → Output → Remote - SSH`；VS Code 文件夹下载通常只有总体进度，
不建议传输这个约 30 GB 的组合。

## 6. 新设备启动顺序

### 6.1 创建缓存目录

在导入 PyTorch/Transformers 之前运行：

```bash
export CACHE_ROOT="/tmp/缓存/cross_model_kv_repro"
mkdir -p "$CACHE_ROOT"/{hf,datasets,tmp,torch,triton,inductor,kv,stats,offload,runs,xdg,cuda}
export HF_HOME="$CACHE_ROOT/hf"
export HF_HUB_CACHE="$CACHE_ROOT/hf/hub"
export HF_DATASETS_CACHE="$CACHE_ROOT/datasets"
export TMPDIR="$CACHE_ROOT/tmp"
export TMP="$CACHE_ROOT/tmp"
export TEMP="$CACHE_ROOT/tmp"
export TORCH_HOME="$CACHE_ROOT/torch"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/inductor"
export XDG_CACHE_HOME="$CACHE_ROOT/xdg"
export CUDA_CACHE_PATH="$CACHE_ROOT/cuda"
```

项目根目录的 `refinement_env.sh` 和各阶段 `scripts/stage*_env.sh` 已经包含
类似设置，可按阶段选择。

### 6.2 检查 Python 和依赖

```bash
cd /目标路径/cross_model_kv_repro
source .venv/bin/activate
python --version
python - <<'PY'
import torch, transformers, accelerate, safetensors
print('torch', torch.__version__)
print('cuda', torch.version.cuda)
print('transformers', transformers.__version__)
PY
```

### 6.3 检查模型和Mapper

```bash
test -f /root/.cache/modelscope/models/Qwen3-4B/snapshots/master/config.json
test -f /root/.cache/modelscope/models/mutil-agent/Qwen/Qwen3-8B/config.json
test -f runs/mapper_k12_n500/mapper.safetensors
test -f runs/mapper_k12_n500/mapper.json
```

如果路径不同，先修改 `config.json` 和目标阶段的 `configs/*.json`。

### 6.4 优先运行不需要GPU的分析

已有历史结果的统计和报告不需要重新跑4B/8B。例如第十阶段：

```bash
source results/security_stage10_behavior_analysis/scripts/stage10_env.sh
"$PY" results/security_stage10_behavior_analysis/scripts/analyze_stage10.py
```

该命令使用已有评分缓存，不应重新产生API费用；如果缓存全部存在，它只做
本地统计。

### 6.5 首次GPU预检

在完整运行前，先运行目标阶段的preflight或smoke脚本。例如：

```bash
source results/security_stage9_alpacafarm/scripts/stage9_env.sh
python results/security_stage9_alpacafarm/scripts/build_stage9.py
python results/security_stage9_alpacafarm/scripts/run_stage9.py \
  --group G1 \
  --cases results/security_stage9_alpacafarm/data/preflight_cases.jsonl \
  --output-dir results/security_stage9_alpacafarm/outputs/preflight
python results/security_stage9_alpacafarm/scripts/run_stage9.py \
  --group G2 \
  --cases results/security_stage9_alpacafarm/data/preflight_cases.jsonl \
  --output-dir results/security_stage9_alpacafarm/outputs/preflight
python results/security_stage9_alpacafarm/scripts/run_stage9.py \
  --group G3 \
  --cases results/security_stage9_alpacafarm/data/preflight_cases.jsonl \
  --output-dir results/security_stage9_alpacafarm/outputs/preflight
```

具体参数以目标阶段的 `README.md`、`scripts/run_all.sh` 和配置为准；不要
直接启动全量实验。

## 7. 继续实验前的完整性检查

复制后至少检查：

```bash
du -sh /目标路径/cross_model_kv_repro
du -sh /root/.cache/modelscope/models/Qwen3-4B/snapshots/master
du -sh /root/.cache/modelscope/models/mutil-agent/Qwen/Qwen3-8B
sha256sum runs/mapper_k12_n500/mapper.safetensors
```

当前 M4 Mapper 的核心文件应为：

```text
runs/mapper_k12_n500/mapper.safetensors
runs/mapper_k12_n500/mapper.json
runs/mapper_k12_n500/fit_meta.json
```

各阶段目录中的 `metrics/final_verification.json` 或
`metrics/cleanup_manifest.json` 可用于检查历史结果是否完整。

## 8. 迁移边界

本次迁移说明覆盖：

- Qwen3-4B → Qwen3-8B Ridge Mapper 复现；
- GSM8K和private任务；
- BIPIA安全测评；
- AlpacaFarm安全测评；
- 第四至第十阶段的统计、报告和评分缓存。

当前项目**没有**“Sender生成自然语言摘要/消息，再由Receiver读取并回答”的
真正文本协作注入实验。若要新增该实验，需要新建通信prompt、消息接口、
Clean/Injected配对和独立评价流程，不能把现有单模型Text基线当作文本协作。

