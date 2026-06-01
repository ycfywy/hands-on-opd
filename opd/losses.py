"""蒸馏损失：逐 token 的分布散度。

On-Policy Distillation 的核心是在 *学生自己采样* 的轨迹上，
对每个 completion token 计算学生分布与教师分布之间的散度。

支持三种散度：
    - reverse:  KL(student || teacher) —— mode-seeking，OPD 默认。
    - forward:  KL(teacher || student) —— mass-covering，传统蒸馏。
    - jsd:      广义 Jensen-Shannon（GKD 风格），由 jsd_beta 插值。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def on_policy_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    loss_mask: torch.Tensor,
    kl_temperature: float = 1.0,
    kl_type: str = "reverse",
    jsd_beta: float = 0.5,
) -> torch.Tensor:
    """计算逐 token 蒸馏损失。

    约定：传入的 logits 与 mask 已经做过 shift 对齐，
    即三者在「被预测的目标 token」这一维度上一一对应。

    Args:
        student_logits: ``[B, T, V]``，需要梯度（学生分布）。
        teacher_logits: ``[B, T, V]``，无梯度（教师分布，应在 no_grad 下得到）。
        loss_mask: ``[B, T]``，1 表示该位置（completion token）计入损失。
        kl_temperature: 计算散度前对 logits 施加的温度。
        kl_type: "reverse" / "forward" / "jsd"。
        jsd_beta: 仅 kl_type="jsd" 时生效的混合系数。

    Returns:
        标量损失（在所有有效 token 上取平均）。
    """
    s = student_logits.float() / kl_temperature
    t = teacher_logits.float() / kl_temperature

    log_p = F.log_softmax(s, dim=-1)  # 学生 log 概率
    log_q = F.log_softmax(t, dim=-1)  # 教师 log 概率

    if kl_type == "reverse":
        # KL(student || teacher) = sum_v p * (log p - log q)
        p = log_p.exp()
        per_token = (p * (log_p - log_q)).sum(dim=-1)
    elif kl_type == "forward":
        # KL(teacher || student) = sum_v q * (log q - log p)
        q = log_q.exp()
        per_token = (q * (log_q - log_p)).sum(dim=-1)
    elif kl_type == "jsd":
        # 广义 JSD：m = beta*p + (1-beta)*q
        p = log_p.exp()
        q = log_q.exp()
        m = jsd_beta * p + (1.0 - jsd_beta) * q
        log_m = m.clamp_min(1e-12).log()
        kl_pm = (p * (log_p - log_m)).sum(dim=-1)
        kl_qm = (q * (log_q - log_m)).sum(dim=-1)
        per_token = jsd_beta * kl_pm + (1.0 - jsd_beta) * kl_qm
    else:  # pragma: no cover - 已在 config 校验
        raise ValueError(f"未知的 kl_type: {kl_type}")

    per_token = per_token * loss_mask
    denom = loss_mask.sum().clamp_min(1.0)
    return per_token.sum() / denom
