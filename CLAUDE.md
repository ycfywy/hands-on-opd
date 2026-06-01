# CLAUDE.md

本文件为 Claude / CodeBuddy 等 AI 助手在本仓库工作时提供指引。

## 项目简介

**Hands-on-opd** 是一个教学导向的 **On-Policy Distillation（在线策略蒸馏，OPD）** 最小实现。
核心思想：让 *学生* 模型自己采样轨迹（on-policy），再用 *教师* 模型对学生生成的每个
token 打分，学生通过最小化逐 token 的 reverse KL 向教师分布对齐。

文档：
- 概念原理：`docs/01-on-policy-distillation.md`
- 代码逐块解读：`docs/02-code-walkthrough.md`

## 运行环境

- Python 环境（务必使用，不要用系统 Python）：
  `/root/aigame/dannyyan/miniconda3/envs/llm/bin/python`
- 关键依赖（已安装）：`torch 2.9.1`、`transformers 5.3.0`、`trl 1.4.0`、
  `peft 0.19.1`、`accelerate`、`datasets`、`vllm`。
- 硬件：单卡 **NVIDIA H20（约 97GB 显存，常被共享占用，注意实际可用量）**。

## 目录结构

```
Hands-on-opd/
├── README.md                 # 导航页
├── CLAUDE.md                 # 本文件
├── requirements.txt          # 关键依赖版本记录
├── opd/                      # 核心包
│   ├── config.py             # OPDConfig：全部超参数与两种运行模式
│   ├── data.py               # prompt 数据（内置示例 + 可选 HF 数据集）
│   ├── losses.py             # on_policy_distillation_loss：reverse/forward/jsd 散度
│   └── trainer.py            # OPDTrainer：采样→教师打分→KL→反传
├── scripts/                  # 训练与测试脚本（在项目根目录运行）
│   ├── train_opd.py          # 从零实现版训练入口（CLI）
│   ├── train_trl_gkd.py      # 基于 TRL GKDTrainer 的对照实现
│   └── run_smoke.sh          # 端到端冒烟测试（单测 + 4 步蒸馏）
├── models/                   # 本地模型软链接（请勿提交到版本库）
│   ├── Qwen2.5-0.5B-Instruct -> /root/aigame/dannyyan/tiny-verl/models/...
│   ├── Qwen2.5-1.5B-Instruct -> /root/aigame/dannyyan/tiny-verl/models/...
│   └── Qwen2.5-7B-Instruct   -> /root/aigame/dannyyan/tiny-verl/models/...
├── docs/                     # 文档
│   ├── 01-on-policy-distillation.md
│   └── 02-code-walkthrough.md
└── tests/
    └── test_losses.py        # 不加载大模型的逻辑冒烟测试
```

## 约定

- **脚本统一放 `scripts/`**，且**在项目根目录运行**（脚本顶部已用 `sys.path` 处理
  好 `import opd`）。新增训练/测试脚本请放到此目录。
- **模型统一用 `models/` 软链接**引用，脚本里用 `models/<name>` 相对路径或绝对路径。
  新增模型请用 `ln -sfn <真实路径> models/<name>`，不要把权重拷进仓库。
- **文档统一放 `docs/`**，根 `README.md` 仅作导航。
- **单元测试放 `tests/`**，逻辑改动后先跑 `tests/test_losses.py`。

## 两种运行模式（OPDConfig）

- `shared_base=True`（默认，省显存）：只加载一份 base 权重当 *教师*，
  在其上挂 LoRA adapter 当 *学生*。教师 = `student.disable_adapter()` 下的 base。
  ⚠️ 若 teacher==student==未微调 base，初始 reverse KL ≡ 0（LoRA 的 B 零初始化），
  **没有学习信号**，仅适合「学生已 SFT 偏离 base」或「教师是更强检查点」的场景。
- `shared_base=False`：分别加载独立的 `teacher_model` 与 `student_model`，
  教师冻结、学生可训练（可选 LoRA）。适合「大教师 → 小学生」标准蒸馏，**演示首选**。
  约束：教师与学生**词表必须一致**（Qwen2.5 全系列共享词表）。

## 关键实现细节（修改时务必保持正确）

- **on-policy 采样**：rollout 必须来自 *学生当前策略*（启用 adapter 的 `student.generate`）。
- **shift 对齐**：位置 `j-1` 的 logits 预测 token `j`；损失只在 completion token 上计算，
  对应 `loss_mask_full[:, 1:]` 与 `logits[:, :-1]`。
- **completion mask**：截到（含）第一个 EOS，构造方式
  `(eos_cumsum - is_eos.long()) == 0`，逻辑见 `tests/test_losses.py::test_eos_mask_logic`。
- **教师无梯度**：教师 forward 必须在 `torch.no_grad()` 内；shared_base 下用
  `with student.disable_adapter():`。
- **左 padding**：generate 用 `padding_side="left"`。
- **散度精度**：算 KL 前 logits 先 `.float()`，避免 bf16 数值噪声。
- **散度方向**：OPD 默认 `reverse` KL（mode-seeking）；`forward` 为传统蒸馏；
  `jsd` 对应 GKD 风格。

## 常用命令（均在项目根目录执行）

```bash
PY=/root/aigame/dannyyan/miniconda3/envs/llm/bin/python

# 1) 逻辑测试（不加载大模型，秒级）
$PY tests/test_losses.py

# 2) 端到端蒸馏：大教师 → 小学生（真实学习信号，推荐）
$PY scripts/train_opd.py --no_shared_base \
    --teacher_model models/Qwen2.5-1.5B-Instruct \
    --student_model models/Qwen2.5-0.5B-Instruct \
    --use_lora --attn_implementation sdpa

# 3) 一键冒烟测试
bash scripts/run_smoke.sh

# 4) TRL GKD 对照
$PY scripts/train_trl_gkd.py
```

## 注意事项 / 已知约束

- **模型权重**：HF 缓存里的 `Qwen/Qwen3.5-9B` 不完整（只有 `refs/main`，无权重快照），
  离线无法加载。请使用 `models/` 下软链接的本地模型，或自行补全权重。
- **显存**：full-vocab softmax 在 `[B, T, V]` 上开销较大（Qwen 词表约 15 万）。
  显存紧张时优先调小 `batch_size`、`max_new_tokens`，或减小模型 / 用更小的学生。
- **注意力实现**：本环境 `flash_attention_2` 与当前 torch 版本可能不兼容，
  实测用 `--attn_implementation sdpa` 稳定可跑（`OPDConfig.attn_implementation` 默认值
  仍为 `flash_attention_2`，按需覆盖）。
- 修改损失或 mask 逻辑后，务必先跑 `tests/test_losses.py` 验证。

## 代码风格

- 注释、文档与日志使用中文；保持模块职责单一、函数短小。
- 新增功能尽量加到 `opd/` 包内并补充对应测试。
