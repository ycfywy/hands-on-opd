"""基于 TRL ``GKDTrainer`` 的 On-Policy Distillation 对照实现（在项目根运行）。

TRL 的 GKD（Generalized Knowledge Distillation）本质就是 on-policy distillation：
训练时按 ``lmbda`` 概率用学生自采样的数据，并用广义 JSD 对齐教师分布。

与 ``scripts/train_opd.py``（from-scratch）相比，这里把采样 / 打分 / 损失都交给 TRL，
适合作为「生产可用」的对照。运行：

    python scripts/train_trl_gkd.py
"""

from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GKDConfig, GKDTrainer

from opd.data import _BUILTIN_PROMPTS

# 默认用 models/ 下软链接的本地模型（大教师 → 小学生）。
TEACHER = os.path.join(_ROOT, "models/Qwen2.5-1.5B-Instruct")
STUDENT = os.path.join(_ROOT, "models/Qwen2.5-0.5B-Instruct")


def build_dataset(tokenizer) -> Dataset:
    rows = [
        {"messages": [{"role": "user", "content": p}]} for p in _BUILTIN_PROMPTS
    ]
    return Dataset.from_list(rows)


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(STUDENT)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    student = AutoModelForCausalLM.from_pretrained(STUDENT, dtype="bfloat16")
    teacher = AutoModelForCausalLM.from_pretrained(TEACHER, dtype="bfloat16")

    config = GKDConfig(
        output_dir="outputs/trl-gkd",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        max_steps=50,
        learning_rate=1e-5,
        logging_steps=1,
        # GKD 关键超参：
        lmbda=1.0,   # 1.0 = 全程 on-policy（用学生自采样数据）
        beta=0.5,    # 广义 JSD 的插值系数；0=forward KL, 1=reverse KL
        temperature=1.0,
        max_new_tokens=128,
        bf16=True,
        # 用 LoRA 训练学生以省显存：
        use_peft=True,
        lora_r=16,
        lora_alpha=32,
        lora_target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    train_ds = build_dataset(tokenizer)

    trainer = GKDTrainer(
        model=student,
        teacher_model=teacher,
        args=config,
        train_dataset=train_ds,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(config.output_dir)


if __name__ == "__main__":
    main()
