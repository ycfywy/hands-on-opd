# Hands-on OPD

从零实现、可运行、教学导向的 **On-Policy Distillation（在线策略蒸馏）** 最小代码库。

> 核心思想：让 *学生* 模型自己采样轨迹（on-policy），再用 *教师* 模型对学生生成的
> 每个 token 打分，学生通过最小化逐 token 的 reverse KL 向教师分布对齐。

## 目录结构

```
Hands-on-opd/
├── README.md                 # 本导航页
├── CLAUDE.md                 # AI 协作指引
├── requirements.txt
├── opd/                      # 核心包
│   ├── config.py             # OPDConfig：超参与两种运行模式
│   ├── data.py               # prompt 数据（内置 + 可选 HF 数据集）
│   ├── losses.py             # 逐 token 散度（reverse/forward/jsd）
│   └── trainer.py            # OPDTrainer：采样→打分→KL→反传
├── scripts/                  # 训练与测试脚本
│   ├── train_opd.py          # 从零实现训练入口（CLI）
│   ├── train_trl_gkd.py      # 基于 TRL GKDTrainer 的对照实现
│   └── run_smoke.sh          # 端到端冒烟测试
├── models/                   # 本地模型软链接（不纳入版本管理）
│   ├── Qwen2.5-0.5B-Instruct -> ...
│   ├── Qwen2.5-1.5B-Instruct -> ...
│   └── Qwen2.5-7B-Instruct   -> ...
├── docs/                     # 文档
│   ├── 01-on-policy-distillation.md   # 概念原理介绍
│   └── 02-code-walkthrough.md         # 代码逐块解读
└── tests/
    └── test_losses.py        # 损失/mask/shift 逻辑单测
```

## 快速开始

```bash
PY=/root/aigame/dannyyan/miniconda3/envs/llm/bin/python

# 1) 逻辑单测（秒级，不加载大模型）
$PY tests/test_losses.py

# 2) 端到端蒸馏：大教师 → 小学生（真实学习信号，推荐）
$PY scripts/train_opd.py --no_shared_base \
    --teacher_model models/Qwen2.5-1.5B-Instruct \
    --student_model models/Qwen2.5-0.5B-Instruct \
    --use_lora --attn_implementation sdpa

# 3) 一键冒烟测试（单测 + 4 步蒸馏）
bash scripts/run_smoke.sh
```

## 文档

- 概念与原理：[`docs/01-on-policy-distillation.md`](docs/01-on-policy-distillation.md)
- 代码逐块解读：[`docs/02-code-walkthrough.md`](docs/02-code-walkthrough.md)
- 协作约定与环境：[`CLAUDE.md`](CLAUDE.md)
