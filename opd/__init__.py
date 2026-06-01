"""Hands-on On-Policy Distillation (OPD).

一个从零实现的、教学导向的「在线策略蒸馏」最小代码库。

核心思想：
    1. 学生模型自己采样轨迹（on-policy）。
    2. 教师模型对学生轨迹逐 token 打分。
    3. 学生最小化逐 token 的 reverse KL，向教师分布对齐。
"""

from .config import OPDConfig
from .losses import on_policy_distillation_loss
from .trainer import OPDTrainer

__all__ = ["OPDConfig", "on_policy_distillation_loss", "OPDTrainer"]
