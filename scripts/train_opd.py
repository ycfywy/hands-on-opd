"""从零实现版 On-Policy Distillation 训练入口（在项目根目录运行）。

示例（独立教师/学生，真实学习信号，推荐）：
    python scripts/train_opd.py --no_shared_base \\
        --teacher_model models/Qwen2.5-1.5B-Instruct \\
        --student_model models/Qwen2.5-0.5B-Instruct \\
        --use_lora --attn_implementation sdpa

共享 base + LoRA（同源，初始无学习信号，原因见 docs/02-code-walkthrough.md）：
    python scripts/train_opd.py \\
        --teacher_model models/Qwen2.5-0.5B-Instruct --attn_implementation sdpa
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys

# 允许从项目根以 scripts/ 路径运行：把项目根加入 import 搜索路径。
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from opd import OPDConfig, OPDTrainer


def parse_args() -> OPDConfig:
    cfg = OPDConfig()
    p = argparse.ArgumentParser(description="On-Policy Distillation 训练")
    for f in dataclasses.fields(OPDConfig):
        name = f.name
        default = getattr(cfg, name)
        if f.type == "bool" or isinstance(default, bool):
            # 布尔字段提供 --flag / --no_flag 两种形式。
            p.add_argument(f"--{name}", dest=name, action="store_true")
            p.add_argument(f"--no_{name}", dest=name, action="store_false")
            p.set_defaults(**{name: default})
        elif isinstance(default, list):
            p.add_argument(f"--{name}", nargs="+", default=default)
        else:
            argtype = type(default) if default is not None else str
            p.add_argument(f"--{name}", type=argtype, default=default)

    ns = p.parse_args()
    return OPDConfig(**vars(ns))


def main() -> None:
    cfg = parse_args()
    print("配置:", cfg, flush=True)
    trainer = OPDTrainer(cfg)
    trainer.train()


if __name__ == "__main__":
    main()
