"""On-Policy Distillation 的配置定义。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class OPDConfig:
    """在线策略蒸馏的全部超参数。

    两种运行模式：

    - ``shared_base=True``（默认，省显存）：
      只加载一份 base 权重作为 *教师*，再在其上挂 LoRA adapter 作为 *学生*。
      教师 = 关闭 adapter 的 base；学生 = 启用 adapter 的 base。
      适合单卡、teacher/student 同源的「自蒸馏」式实验。

    - ``shared_base=False``：
      分别加载独立的 ``teacher_model`` 与 ``student_model`` 两套权重，
      teacher 冻结、student 可训练（可选 LoRA）。
      适合「大教师 -> 小学生」的标准蒸馏。
    """

    # ---- 模型 ----
    teacher_model: str = "Qwen/Qwen3.5-9B"
    student_model: Optional[str] = None  # None 时：shared_base 复用 teacher；非共享时必须指定
    shared_base: bool = True

    # ---- LoRA（学生侧）----
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )

    # ---- 采样（on-policy rollout）----
    max_prompt_len: int = 256
    max_new_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 1.0

    # ---- 蒸馏损失 ----
    kl_temperature: float = 1.0  # 计算 KL 时对 logits 的温度
    # KL 方向：reverse=KL(student||teacher)（默认，mode-seeking）；
    #          forward=KL(teacher||student)；jsd=两者的广义混合（GKD 风格）。
    kl_type: str = "reverse"
    jsd_beta: float = 0.5  # 仅 kl_type="jsd" 时生效

    # ---- 训练 ----
    lr: float = 1e-5
    weight_decay: float = 0.0
    batch_size: int = 2
    grad_accum: int = 1
    num_steps: int = 100
    max_grad_norm: float = 1.0
    warmup_steps: int = 5

    # ---- 数据 ----
    dataset_name: Optional[str] = None  # None 时使用内置示例 prompts
    dataset_split: str = "train"
    prompt_field: str = "prompt"

    # ---- 运行时 ----
    dtype: str = "bfloat16"
    device: str = "cuda"
    seed: int = 42
    attn_implementation: str = "flash_attention_2"

    # ---- 日志与保存 ----
    log_every: int = 1
    save_every: int = 0  # 0 表示不中途保存
    save_dir: str = "outputs"

    def __post_init__(self) -> None:
        if not self.shared_base and self.student_model is None:
            raise ValueError(
                "shared_base=False 时必须显式指定 student_model。"
            )
        if self.kl_type not in {"reverse", "forward", "jsd"}:
            raise ValueError(f"未知的 kl_type: {self.kl_type}")
