# OPD 代码逐块解读

本文逐块解读 `Hands-on-opd` 的实现，把「在线策略蒸馏」的每一步对应到具体代码。
建议配合 [`01-on-policy-distillation.md`](01-on-policy-distillation.md) 的概念部分一起阅读。

---

## 0. 整体数据流

一次 `train_step` 的数据流如下：

```
prompts
   │  tokenizer(left padding)
   ▼
prompt_ids ──► student.generate (启用 LoRA, 采样)  ──►  full_ids = [prompt | completion]
   │                                                         │
   │                                       ┌─────────────────┴─────────────────┐
   │                                       ▼                                   ▼
   │                          teacher forward (no_grad)            student forward (有梯度)
   │                          teacher_logits [B,L,V]               student_logits [B,L,V]
   │                                       └─────────────┬─────────────────────┘
   │                                                     ▼
   │                      shift 对齐 + completion mask → reverse KL（逐 token）
   ▼                                                     │
loss_mask（只在 completion 上）◄───────────────────────────┘
                                                         ▼
                                                  loss.backward() → 只更新学生 (LoRA)
```

关键不变量：

1. **采样来自学生当前策略**（on-policy）；
2. **教师无梯度**；
3. **损失只在 completion token 上**，且 logits 与 token 经过 shift 对齐。

---

## 1. `opd/config.py` —— 配置与两种模式

```python
@dataclass
class OPDConfig:
    teacher_model: str = "Qwen/Qwen3.5-9B"
    student_model: Optional[str] = None
    shared_base: bool = True
    ...
    kl_type: str = "reverse"   # reverse / forward / jsd
    kl_temperature: float = 1.0
```

两种运行模式由 `shared_base` 切换：

- **`shared_base=True`（省显存）**：只加载一份 base 权重，base 本身当教师，
  在其上挂 LoRA adapter 当学生。`student_model` 留空即可。
- **`shared_base=False`**：分别加载独立的 `teacher_model` 与 `student_model`，
  教师冻结、学生可训练。`__post_init__` 会强制要求显式给出 `student_model`：

```python
def __post_init__(self) -> None:
    if not self.shared_base and self.student_model is None:
        raise ValueError("shared_base=False 时必须显式指定 student_model。")
    if self.kl_type not in {"reverse", "forward", "jsd"}:
        raise ValueError(f"未知的 kl_type: {self.kl_type}")
```

`kl_type` 决定散度方向，`kl_temperature` 在计算散度前对 logits 做平滑。

---

## 2. `opd/data.py` —— prompt 批次

### 2.1 chat template 包装

模型是 instruct 模型时，必须用其 chat template 把 prompt 包成对话格式，
否则采样出的分布与真实使用场景不符：

```python
def _format_chat(tokenizer, prompt: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": prompt}]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return prompt
```

`add_generation_prompt=True` 会在末尾补上 assistant 起始标记，让模型从这里开始续写。

### 2.2 无限批次生成器

```python
def prompt_batches(cfg, tokenizer):
    prompts = load_prompts(cfg)
    formatted = [_format_chat(tokenizer, p) for p in prompts]
    cycler = itertools.cycle(formatted)
    while True:
        batch = list(itertools.islice(cycler, cfg.batch_size))
        yield batch
```

用 `itertools.cycle` 无限循环，训练循环按 `num_steps` 控制何时停止。
默认数据集是内置的十几条中文数学/推理 prompt，便于离线快速跑通；
指定 `dataset_name` 时改从 HuggingFace Datasets 加载。

---

## 3. `opd/losses.py` —— 逐 token 散度（核心）

OPD 的损失是在 *学生采样轨迹* 上，对每个 completion token 计算分布散度。

### 3.1 三种散度的数学形式

记学生分布 $p = \pi_\theta(\cdot\mid x_{<t})$，教师分布 $q = \pi_{teacher}(\cdot\mid x_{<t})$：

- **reverse KL（OPD 默认，mode-seeking）**
  $$D_{KL}(p\,\|\,q) = \sum_v p_v\,(\log p_v - \log q_v)$$
- **forward KL（传统蒸馏，mass-covering）**
  $$D_{KL}(q\,\|\,p) = \sum_v q_v\,(\log q_v - \log p_v)$$
- **广义 JSD（GKD 风格）**，令 $m = \beta p + (1-\beta) q$：
  $$\beta\,D_{KL}(p\,\|\,m) + (1-\beta)\,D_{KL}(q\,\|\,m)$$

> 为什么 OPD 偏好 reverse KL？它具有 **mode-seeking** 特性：学生倾向于把概率质量
> 集中到教师的某个高概率「模式」上，从而学到确定、可复现的行为，而不是把概率
> 摊薄到教师所有可能性上（后者是 forward KL 的 mass-covering 行为）。

### 3.2 实现要点

```python
s = student_logits.float() / kl_temperature
t = teacher_logits.float() / kl_temperature
log_p = F.log_softmax(s, dim=-1)
log_q = F.log_softmax(t, dim=-1)

if kl_type == "reverse":
    p = log_p.exp()
    per_token = (p * (log_p - log_q)).sum(dim=-1)   # [B, T]
```

三个工程细节：

1. **`.float()` 提升精度**：logits 通常是 bf16，softmax / KL 在 bf16 下数值不稳，
   先转 float32 再算，避免误差累积（也是为何同源模式下残差表现为 `~1e-3` 噪声）。
2. **用 log-softmax 而非 softmax 再取 log**：数值更稳定。
3. **mask 与归一化**：
   ```python
   per_token = per_token * loss_mask
   denom = loss_mask.sum().clamp_min(1.0)
   return per_token.sum() / denom
   ```
   只对 completion token 求和，再除以有效 token 数得到平均损失；`clamp_min(1.0)`
   防止整个 batch 没有有效 token 时除零。

---

## 4. `opd/trainer.py` —— 训练器（最关键）

### 4.1 模型构建：一份权重当两个模型

`shared_base=True` 时的关键技巧——只加载一份权重：

```python
base = self._load_model(cfg.teacher_model)
lora_cfg = LoraConfig(r=..., target_modules=..., task_type="CAUSAL_LM")
self.student = get_peft_model(base, lora_cfg)  # base + adapter = 学生
self.teacher = None                            # 教师 = 学生关闭 adapter 后的 base
```

PEFT 的 LoRA 把可训练增量挂在 base 上，`B` 矩阵零初始化，所以**初始时启用/关闭
adapter 输出完全一致**。这正是「同源自蒸馏初始 loss≈0」的根因（见 §6）。

`shared_base=False` 时则加载两套独立权重，并冻结教师：

```python
self.teacher = self._load_model(cfg.teacher_model)
self.teacher.eval()
self.teacher.requires_grad_(False)   # 教师不参与梯度
student = self._load_model(cfg.student_model)
if cfg.use_lora:
    student = get_peft_model(student, lora_cfg)
```

> 注意：独立模式下教师与学生可以是不同大小，但**词表（vocab）必须一致**，
> 否则 `student_logits` 与 `teacher_logits` 的最后一维对不齐，无法逐 token 算 KL。
> Qwen2.5 全系列共享同一 tokenizer / vocab，因此可以 1.5B → 0.5B 蒸馏。

### 4.2 `_rollout`：on-policy 采样 + completion mask

```python
@torch.no_grad()
def _rollout(self, prompts):
    enc = self.tokenizer(prompts, padding=True, truncation=True,
                         max_length=self.cfg.max_prompt_len, ...)
    prompt_len = enc.input_ids.shape[1]

    self.student.eval()
    gen = self.student.generate(
        input_ids=enc.input_ids, attention_mask=enc.attention_mask,
        do_sample=True, temperature=..., top_p=..., max_new_tokens=...,
    )
    self.student.train()
```

- 采样必须用**学生（启用 adapter）**，这才是 on-policy。
- `padding_side="left"`（在 `_build_tokenizer` 设置），保证所有 prompt 右对齐，
  新生成 token 紧跟在固定的 `prompt_len` 之后，便于后续切片。
- 整个采样在 `@torch.no_grad()` 下，不保留计算图。

**completion mask 构造**（只保留到第一个 EOS，含）：

```python
new_tokens = gen[:, prompt_len:]
is_eos = new_tokens == eos_id
eos_cumsum = is_eos.cumsum(dim=1)
valid_new = (eos_cumsum - is_eos.long()) == 0
```

逐位置分析这个表达式：

| 位置类型 | `is_eos` | `eos_cumsum` | `cumsum - is_eos` | 是否有效 |
|---|---|---|---|---|
| 第一个 EOS 之前 | 0 | 0 | 0 | ✅ |
| 第一个 EOS 本身 | 1 | 1 | 0 | ✅（含 EOS） |
| 第一个 EOS 之后 | 0 | ≥1 | ≥1 | ❌ |

这段逻辑在 `tests/test_losses.py::test_eos_mask_logic` 中有专门断言。

最后拼出完整序列的两个 mask：

```python
attn_full = torch.cat([enc.attention_mask, valid_new.long()], dim=1)
loss_mask_full = torch.cat([torch.zeros_like(enc.attention_mask),
                            valid_new.long()], dim=1)
```

- `attn_full`：forward 时的 attention mask（prompt 有效区 + completion 有效区）。
- `loss_mask_full`：损失只在 completion 上，所以 prompt 部分全 0。

### 4.3 `_teacher_logits`：无梯度打分

```python
def _teacher_logits(self, input_ids, attention_mask):
    with torch.no_grad():
        if self.cfg.shared_base:
            with self.student.disable_adapter():   # 关闭 adapter → base = 教师
                out = self.student(input_ids=input_ids, attention_mask=attention_mask)
        else:
            out = self.teacher(input_ids=input_ids, attention_mask=attention_mask)
    return out.logits
```

`with self.student.disable_adapter():` 是 PEFT 提供的上下文管理器，在块内临时关闭
LoRA，于是同一个对象就表现为 base（教师）。配合 `torch.no_grad()` 保证教师不产生梯度。

### 4.4 `train_step`：shift 对齐是关键

```python
full_ids, attn_full, loss_mask_full = self._rollout(prompts)
teacher_logits = self._teacher_logits(full_ids, attn_full)        # 无梯度
student_logits = self.student(input_ids=full_ids,
                              attention_mask=attn_full).logits     # 有梯度

loss = on_policy_distillation_loss(
    student_logits=student_logits[:, :-1, :],
    teacher_logits=teacher_logits[:, :-1, :],
    loss_mask=loss_mask_full[:, 1:],
    ...
)
```

**为什么要 shift？** 因果语言模型中，位置 `j-1` 的 logits 预测的是 token `j` 的分布。
所以：

- 取 `logits[:, :-1, :]` —— 去掉最后一个位置（它预测的是序列之外的 token）；
- 取 `loss_mask_full[:, 1:]` —— mask 向左移一位，对齐到「被预测的 token」。

这样 `student_logits[:, :-1]` 与 `loss_mask_full[:, 1:]` 在「预测 completion token」
这件事上一一对应，损失只落在学生真正生成的 token 上。

### 4.5 `train`：主循环

```python
for step in range(1, cfg.num_steps + 1):
    for micro in range(cfg.grad_accum):
        prompts = next(batches)
        loss = self.train_step(prompts) / cfg.grad_accum
        loss.backward()
    torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
    self.optimizer.step()
    self.scheduler.step()
    self.optimizer.zero_grad()
```

- **梯度累积**：内层循环累加 `grad_accum` 个 micro-batch 的梯度，loss 预先除以
  `grad_accum` 保证等效于大 batch 的平均。
- **梯度裁剪**：`clip_grad_norm_` 防止梯度爆炸。
- **只优化学生**：优化器在 `_build_optim` 里只收集 `requires_grad=True` 的参数
  （即 LoRA 参数），教师权重不动。
- **cosine 调度 + warmup**：`get_cosine_schedule_with_warmup`。

---

## 5. `scripts/train_opd.py` —— CLI 入口

用 `dataclasses.fields` 自动把 `OPDConfig` 的每个字段映射成命令行参数，
布尔字段额外提供 `--flag` / `--no_flag` 两种形式：

```python
for f in dataclasses.fields(OPDConfig):
    if isinstance(default, bool):
        p.add_argument(f"--{name}", dest=name, action="store_true")
        p.add_argument(f"--no_{name}", dest=name, action="store_false")
        p.set_defaults(**{name: default})
    elif isinstance(default, list):
        p.add_argument(f"--{name}", nargs="+", default=default)
    else:
        p.add_argument(f"--{name}", type=type(default) if default is not None else str,
                       default=default)
```

文件顶部用 `sys.path.insert(...)` 把项目根加入搜索路径，使得从 `scripts/` 子目录
运行也能 `import opd`。

---

## 6. 一个真实坑：同源模式初始无学习信号

实测 `shared_base=True` 且 teacher==student==未微调 base 时：

```
[step 1/3] loss=0.0000
[step 2/3] loss=0.0000
[step 3/3] loss=0.0010   # 仅 bf16 数值噪声
```

**原因**：LoRA 的 `B` 矩阵零初始化 → 初始 student ≡ teacher → reverse KL ≡ 0 →
梯度为 0 → adapter 不更新 → 永远 0。这是同源自蒸馏的固有退化。

**对比**：独立的更强教师（1.5B → 0.5B）立刻有真实信号：

```
[step 1/4] loss=0.4083
[step 2/4] loss=0.2492
[step 3/4] loss=0.3645
[step 4/4] loss=0.2902   # 整体下降，蒸馏生效
```

**结论**：`shared_base` 模式只适用于「学生已被 SFT 偏离 base」或「教师是更强检查点」
的场景；演示 OPD 真正威力请用独立的更强教师。

---

## 7. 如何扩展

- **换数据集**：`--dataset_name gsm8k --prompt_field question`。
- **换散度**：`--kl_type jsd --jsd_beta 0.5` 复现 GKD 风格。
- **加评测**：在 `OPDTrainer` 外包一层，蒸馏前后各跑一遍测试集对比指标。
- **显存优化**：减小 `batch_size` / `max_new_tokens`；full-vocab softmax 是主要开销
  （Qwen 词表约 15 万），必要时可对词表维度做分块计算。
