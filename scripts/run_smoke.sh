#!/usr/bin/env bash
# 端到端冒烟测试：逻辑单测 + 真实蒸馏 4 步（1.5B 教师 → 0.5B 学生）。
# 用法（在任意目录）：bash scripts/run_smoke.sh
set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/root/aigame/dannyyan/miniconda3/envs/llm/bin/python
cd "$ROOT"

echo "==> [1/2] 逻辑单测（不加载大模型）"
"$PY" tests/test_losses.py

echo "==> [2/2] 端到端蒸馏（4 步，1.5B → 0.5B）"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" scripts/train_opd.py \
  --no_shared_base \
  --teacher_model models/Qwen2.5-1.5B-Instruct \
  --student_model models/Qwen2.5-0.5B-Instruct \
  --use_lora --attn_implementation sdpa \
  --num_steps 4 --batch_size 2 --max_prompt_len 64 --max_new_tokens 32 \
  --warmup_steps 1 --save_dir outputs/smoke

echo "==> 冒烟测试通过"
