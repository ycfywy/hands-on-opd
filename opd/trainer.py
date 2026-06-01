"""On-Policy Distillation 训练器。

训练一步的完整流程：

    1. 学生模型（启用 LoRA adapter）在 prompt 上 **采样** 生成 completion —— on-policy rollout。
    2. 用 **同一份权重关闭 adapter**（shared_base 模式）或 **独立教师模型** 对该轨迹逐 token 打分。
    3. 在 completion token 上计算 reverse KL，反向传播，仅更新学生（LoRA）参数。
"""

from __future__ import annotations

import os
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from .config import OPDConfig
from .data import prompt_batches
from .losses import on_policy_distillation_loss

_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


class OPDTrainer:
    def __init__(self, cfg: OPDConfig):
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        self.dtype = _DTYPES[cfg.dtype]
        self.device = torch.device(cfg.device)

        self._build_tokenizer()
        self._build_models()
        self._build_optim()

    # ------------------------------------------------------------------ #
    # 构建
    # ------------------------------------------------------------------ #
    def _build_tokenizer(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.cfg.teacher_model, padding_side="left"
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _load_model(self, name: str):
        return AutoModelForCausalLM.from_pretrained(
            name,
            dtype=self.dtype,
            attn_implementation=self.cfg.attn_implementation,
        ).to(self.device)

    def _build_models(self) -> None:
        cfg = self.cfg
        if cfg.shared_base:
            # 只加载一份权重：base 当教师，base + LoRA adapter 当学生。
            base = self._load_model(cfg.teacher_model)
            from peft import LoraConfig, get_peft_model

            lora_cfg = LoraConfig(
                r=cfg.lora_r,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=cfg.lora_dropout,
                target_modules=cfg.lora_target_modules,
                task_type="CAUSAL_LM",
            )
            self.student = get_peft_model(base, lora_cfg)
            self.teacher = None  # 教师 = 学生关闭 adapter 后的 base
            self.student.print_trainable_parameters()
        else:
            # 独立的教师 / 学生两套权重。
            self.teacher = self._load_model(cfg.teacher_model)
            self.teacher.eval()
            self.teacher.requires_grad_(False)

            student = self._load_model(cfg.student_model)
            if cfg.use_lora:
                from peft import LoraConfig, get_peft_model

                lora_cfg = LoraConfig(
                    r=cfg.lora_r,
                    lora_alpha=cfg.lora_alpha,
                    lora_dropout=cfg.lora_dropout,
                    target_modules=cfg.lora_target_modules,
                    task_type="CAUSAL_LM",
                )
                student = get_peft_model(student, lora_cfg)
                student.print_trainable_parameters()
            self.student = student

    def _build_optim(self) -> None:
        params = [p for p in self.student.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            params, lr=self.cfg.lr, weight_decay=self.cfg.weight_decay
        )
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.cfg.warmup_steps,
            num_training_steps=self.cfg.num_steps,
        )

    # ------------------------------------------------------------------ #
    # 单步逻辑
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _rollout(self, prompts):
        """学生采样生成轨迹（on-policy）。返回拼接后的 ids / mask。"""
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.cfg.max_prompt_len,
        ).to(self.device)
        prompt_len = enc.input_ids.shape[1]

        self.student.eval()
        gen = self.student.generate(
            input_ids=enc.input_ids,
            attention_mask=enc.attention_mask,
            do_sample=True,
            temperature=self.cfg.temperature,
            top_p=self.cfg.top_p,
            max_new_tokens=self.cfg.max_new_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        self.student.train()

        new_tokens = gen[:, prompt_len:]
        eos_id = self.tokenizer.eos_token_id
        is_eos = new_tokens == eos_id
        eos_cumsum = is_eos.cumsum(dim=1)
        # 有效直到（含）第一个 eos：eos 之前 cumsum=0；第一个 eos 处 cumsum=1 且 is_eos=1。
        valid_new = (eos_cumsum - is_eos.long()) == 0

        # 完整序列的 attention mask 与 completion 损失 mask。
        attn_full = torch.cat([enc.attention_mask, valid_new.long()], dim=1)
        loss_mask_full = torch.cat(
            [torch.zeros_like(enc.attention_mask), valid_new.long()], dim=1
        )
        return gen, attn_full, loss_mask_full.float()

    def _teacher_logits(self, input_ids, attention_mask):
        with torch.no_grad():
            if self.cfg.shared_base:
                # 关闭 adapter -> 得到 base（教师）分布。
                with self.student.disable_adapter():
                    out = self.student(
                        input_ids=input_ids, attention_mask=attention_mask
                    )
            else:
                out = self.teacher(
                    input_ids=input_ids, attention_mask=attention_mask
                )
        return out.logits

    def train_step(self, prompts) -> float:
        full_ids, attn_full, loss_mask_full = self._rollout(prompts)

        # 教师分布（无梯度）。
        teacher_logits = self._teacher_logits(full_ids, attn_full)
        # 学生分布（有梯度，启用 adapter）。
        student_logits = self.student(
            input_ids=full_ids, attention_mask=attn_full
        ).logits

        # shift 对齐：位置 j-1 的 logits 预测 token j。
        loss = on_policy_distillation_loss(
            student_logits=student_logits[:, :-1, :],
            teacher_logits=teacher_logits[:, :-1, :],
            loss_mask=loss_mask_full[:, 1:],
            kl_temperature=self.cfg.kl_temperature,
            kl_type=self.cfg.kl_type,
            jsd_beta=self.cfg.jsd_beta,
        )
        return loss

    # ------------------------------------------------------------------ #
    # 主循环
    # ------------------------------------------------------------------ #
    def train(self) -> None:
        cfg = self.cfg
        batches = prompt_batches(cfg, self.tokenizer)
        self.student.train()
        self.optimizer.zero_grad()

        running = 0.0
        for step in range(1, cfg.num_steps + 1):
            for micro in range(cfg.grad_accum):
                prompts = next(batches)
                loss = self.train_step(prompts) / cfg.grad_accum
                loss.backward()
                running += loss.item()

            torch.nn.utils.clip_grad_norm_(
                [p for p in self.student.parameters() if p.requires_grad],
                cfg.max_grad_norm,
            )
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad()

            if step % cfg.log_every == 0:
                lr = self.scheduler.get_last_lr()[0]
                print(
                    f"[step {step:>4}/{cfg.num_steps}] "
                    f"loss={running:.4f} lr={lr:.2e}",
                    flush=True,
                )
            running = 0.0

            if cfg.save_every and step % cfg.save_every == 0:
                self.save(os.path.join(cfg.save_dir, f"step-{step}"))

        self.save(os.path.join(cfg.save_dir, "final"))

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        self.student.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        print(f"已保存到 {path}", flush=True)
