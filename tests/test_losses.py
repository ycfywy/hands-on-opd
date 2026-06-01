"""不加载大模型的轻量冒烟测试：验证损失函数与 mask/shift 逻辑的正确性。

运行：
    python tests/test_losses.py
全部断言通过会打印 "ALL TESTS PASSED"。
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from opd.losses import on_policy_distillation_loss


def test_identical_distributions_zero_loss():
    """学生与教师 logits 完全相同 -> 各种散度都应为 0。"""
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 32)
    mask = torch.ones(2, 5)
    for kl_type in ("reverse", "forward", "jsd"):
        loss = on_policy_distillation_loss(
            logits.clone(), logits.clone(), mask, kl_type=kl_type
        )
        assert loss.abs().item() < 1e-5, f"{kl_type} 非零: {loss.item()}"


def test_reverse_kl_nonnegative_and_grad():
    """reverse KL >= 0，且对学生 logits 可回传梯度。"""
    torch.manual_seed(1)
    student = torch.randn(2, 4, 16, requires_grad=True)
    teacher = torch.randn(2, 4, 16)
    mask = torch.ones(2, 4)
    loss = on_policy_distillation_loss(student, teacher, mask, kl_type="reverse")
    assert loss.item() >= -1e-6
    loss.backward()
    assert student.grad is not None and student.grad.abs().sum() > 0


def test_mask_excludes_tokens():
    """被 mask 掉的位置不应影响损失。"""
    torch.manual_seed(2)
    student = torch.randn(1, 6, 16)
    teacher = torch.randn(1, 6, 16)
    full_mask = torch.ones(1, 6)
    half_mask = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]])

    loss_full = on_policy_distillation_loss(student, teacher, full_mask)
    loss_half = on_policy_distillation_loss(student, teacher, half_mask)
    # 改动被 mask 区域的 logits，不应改变 half_mask 下的损失。
    student2 = student.clone()
    student2[:, 3:, :] += 10.0
    loss_half2 = on_policy_distillation_loss(student2, teacher, half_mask)
    assert torch.allclose(loss_half, loss_half2, atol=1e-5)
    assert not torch.allclose(loss_full, loss_half)


def test_eos_mask_logic():
    """复现 trainer 里的 completion mask 构造：截到第一个 eos（含）。"""
    eos_id = 7
    new_tokens = torch.tensor(
        [
            [1, 2, 7, 9, 9],  # 第一个 eos 在第 2 位 -> 有效 [1,1,1,0,0]
            [3, 4, 5, 6, 7],  # eos 在最后 -> 全有效
        ]
    )
    is_eos = new_tokens == eos_id
    eos_cumsum = is_eos.cumsum(dim=1)
    valid_new = (eos_cumsum - is_eos.long()) == 0
    expected = torch.tensor(
        [[True, True, True, False, False], [True, True, True, True, True]]
    )
    assert torch.equal(valid_new, expected), valid_new


def main():
    test_identical_distributions_zero_loss()
    test_reverse_kl_nonnegative_and_grad()
    test_mask_excludes_tokens()
    test_eos_mask_logic()
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
