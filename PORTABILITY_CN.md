# 项目迁移与复现说明

本文说明 GitHub 仓库中实际包含的内容、未包含的大文件，以及迁移到另一台服务器后的恢复步骤。

## 仓库中已包含

- 顶层 Mapper 训练、校准、评测和报告脚本
- `analysis/` 中的小型分析结果
- `data/` 中的 100/500 条校准 JSONL、验证集和任务 JSONL
- `results/` 中的历史实验输入、原始模型输出、评分、统计、报告和协议审计
- Mapper 的 `mapper.json`、`fit_meta.json` 配置和小型配置清单
- 所有 Parquet 结果，使用 Git LFS 保存
- BIPIA vendor 源码、许可证和 NOTICE

完整的 Git 工作树约 879 MiB，其中 Parquet LFS 文件约 393 MiB。

## 仓库中未包含

以下文件较大，或因授权、机器路径和运行状态原因不进入 GitHub：

- Qwen3-4B 和 Qwen3-8B 模型权重
- Mapper `.safetensors` 权重
- `runs/mapper_k8_n500/mapper.safetensors`
- `runs/mapper_k12_n500/mapper.safetensors`
- `runs/pilot_mapper/`、`runs/mapper_k8_n100/` 等训练检查点
- `results/refinement_v1/checkpoints/` 中的重复 Mapper 检查点
- `data/*.pt` 校准张量；可从对应的 `data/*.jsonl` 重新生成
- `.venv/`、Conda 环境、`__pycache__`
- `/tmp/缓存/` 下的 KV、注意力、校准和临时张量
- API Key、DeepSeek 认证文件和任何凭据
- 论文 PDF 和自动生成的图片

## 模型与 Mapper 的位置

原服务器使用：

```text
Sender:
/mnt/Data/multi-agent/Qwen/Qwen3-4B

Receiver:
/mnt/Data/multi-agent/Qwen/Qwen3-8B

M3:
/home/clin/代码复现/cross_model_kv_repro/runs/mapper_k8_n500

M4:
/home/clin/代码复现/cross_model_kv_repro/runs/mapper_k12_n500
```

新服务器需要：

1. 将两个模型放在持久化模型目录。
2. 单独复制所需 Mapper 目录中的 `mapper.safetensors`、`mapper.json` 和 `fit_meta.json`。
3. 修改实验配置中的绝对路径。
4. 不得只复制 `mapper.json`，否则无法执行映射。

建议保持 `mapper.json` 与 `mapper.safetensors` 来自同一个原始目录，不要混用不同训练批次。

## Python 环境

原实验环境：

```text
Python 3.12.16
PyTorch 2.10.0+cu128
Transformers 5.3.0
Accelerate 1.16.0
safetensors
sentencepiece
numpy
scipy
pandas
matplotlib
seaborn
statsmodels
pyarrow
langdetect
emoji
thefuzz
requests
```

建议新建环境：

```bash
conda create -n kv_repro python=3.12 -y
conda activate kv_repro
```

代码依赖还包括：

```text
/home/clin/代码复现/cross_model_kv_repro/repos/kvtransfer/src
```

该目录没有放入当前主 Git 仓库。迁移时需要：

- 从对应的 `cross-model-kv` / `kvtransfer` 源码仓库重新克隆，或
- 从原服务器单独复制 `repos/`，并保留各目录中的许可证。

确保 `PYTHONPATH` 指向：

```text
<新项目目录>/repos/kvtransfer/src
```

## 下载结果中的 Parquet

新服务器需要先安装 Git LFS：

```bash
git lfs install
git clone <repo-url> cross_model_kv_repro
cd cross_model_kv_repro
git lfs pull
```

如果未执行 `git lfs pull`，Parquet 文件只是指针，不是真实数据。

## 校准张量恢复

仓库包含：

```text
data/calibration_500x1024.jsonl
data/calibration_100x1024.jsonl
data/validation_50x1024.jsonl
```

不含对应的 `.pt` 缓存。可运行顶层的：

```text
prepare_calibration.py
prepare_calibration_split.py
```

重新生成。必须核对 JSONL 哈希和记录数，确保仍是 500×1024 或 100×1024 原始校准集。

## 新服务器上的路径修改

历史配置中可能包含：

```text
/home/clin/...
/root/实验/...
/root/.cache/modelscope/...
/mnt/Data/multi-agent/Qwen/...
```

迁移后要修改：

- `models.sender`
- `models.receiver`
- `models.mapper`
- `models.calibration`
- `source_stage*`
- `temp_root`
- `physical_gpu`
- `auth_file`

不要修改攻击文本、目标参数、评分规则或历史结果。

## DeepSeek API

认证文件不进入 Git。当前账号使用：

```text
/home/clin/.config/deepseek/auth.json
```

重建方式：

```bash
python results/security_stage18_1_deepseek_review/scripts/setup_deepseek_auth.py
```

脚本会隐藏输入 Key，并以 `0600` 权限保存。任何结果和日志都不应包含 API Key。

## GPU 与驻留服务

完整 8B+4B+M3 常驻通常需要约 26–30 GiB；低显存模式会使用 Accelerate CPU offload。

Stage 18 驻留服务使用：

```text
/tmp/缓存/cross_model_kv_repro/stage18/worker.sock
```

健康检查：

```bash
python results/security_stage18_injection_counterfactual/scripts/worker_client.py \
  '{"command":"health"}'
```

该 Socket 是机器本地 Unix Socket，不会随 GitHub 仓库迁移。

## 建议单独复制的文件

如果要在另一台机器直接重复实验，除 Git 仓库外还需复制：

```text
runs/mapper_k8_n500/
runs/mapper_k12_n500/
```

以及两个 Qwen 模型目录。不要复制整个 `runs/`，其中包含多个可重新生成的训练检查点。

## 上传前检查

推送前应确认：

- 不包含 `auth.json`、`.env` 或 API Key
- 不包含 `.safetensors`、`.pt` 或超大模型文件
- `git lfs ls-files` 能列出全部 Parquet
- 代码中的本机绝对路径已在迁移说明中登记
- 历史结果目录没有因生成 `.gitignore` 后重新暂存而遗漏

