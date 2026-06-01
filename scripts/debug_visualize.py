"""可视化 OPD 每一步的 ids / mask / logits / KL 运算过程。

用最小的 0.5B 模型跑 1 个 prompt，把关键中间变量全部打印出来，
让你「看见」on-policy distillation 到底在对什么数据做什么计算。

运行（在项目根目录）：
    python scripts/debug_visualize.py

输出会很详细——这正是目的。
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

# ═══════════════════════════════════════════════════════════════
# 配置：用小模型、短序列，方便在终端看全
# ═══════════════════════════════════════════════════════════════
TEACHER = "models/Qwen2.5-1.5B-Instruct"
STUDENT = "models/Qwen2.5-0.5B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32

# 只用 1 条 prompt，生成 8 个 token —— 便于打印观察
PROMPTS = ["请解释什么是知识蒸馏。"]
MAX_NEW_TOKENS = 8
TEMPERATURE = 2.0
BETA = 0.5

torch.manual_seed(42)


def sep(title: str):
    print(f"\n{'═' * 60}")
    print(f"  {title}")
    print(f"{'═' * 60}")


# ═══════════════════════════════════════════════════════════════
# 加载模型
# ═══════════════════════════════════════════════════════════════
sep("0. 加载模型与 tokenizer")
tokenizer = AutoTokenizer.from_pretrained(STUDENT, padding_side="left")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
print(f"pad_token_id = {tokenizer.pad_token_id}")
print(f"eos_token_id = {tokenizer.eos_token_id}")
print(f"vocab_size   = {tokenizer.vocab_size}")

teacher = AutoModelForCausalLM.from_pretrained(
    TEACHER, dtype=DTYPE, attn_implementation="sdpa"
).to(DEVICE).eval()
for p in teacher.parameters():
    p.requires_grad = False

student = AutoModelForCausalLM.from_pretrained(
    STUDENT, dtype=DTYPE, attn_implementation="sdpa"
).to(DEVICE)

print(f"教师: {TEACHER}")
print(f"学生: {STUDENT}")

# ═══════════════════════════════════════════════════════════════
# Step 1: Prompt 编码
# ═══════════════════════════════════════════════════════════════
sep("1. Prompt 编码")
# 用 chat template 包装（instruct 模型必须这样）
messages = [[{"role": "user", "content": p}] for p in PROMPTS]
formatted = [
    tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
    for m in messages
]
print("原始 prompt:", PROMPTS[0])
print()
print("经过 chat template 后的完整文本:")
print(repr(formatted[0]))

enc = tokenizer(
    formatted, return_tensors="pt", padding=True, truncation=True, max_length=128
).to(DEVICE)
prompt_ids = enc["input_ids"]
prompt_attn = enc["attention_mask"]
prompt_len = prompt_ids.shape[1]

print(f"\nprompt_ids shape: {prompt_ids.shape}  (batch=1, seq_len={prompt_len})")
print(f"prompt_ids:\n  {prompt_ids[0].tolist()}")
print(f"\n逐 token 解码:")
for i, tid in enumerate(prompt_ids[0].tolist()):
    print(f"  位置 {i:>2}: id={tid:>6}  ->  {repr(tokenizer.decode([tid]))}")

print(f"\nprompt_attention_mask:\n  {prompt_attn[0].tolist()}")

# ═══════════════════════════════════════════════════════════════
# Step 2: 学生 on-policy 采样（rollout）
# ═══════════════════════════════════════════════════════════════
sep("2. 学生 on-policy 采样 (generate)")
student.eval()
with torch.no_grad():
    gen_out = student.generate(
        input_ids=prompt_ids,
        attention_mask=prompt_attn,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=True,
        temperature=1.0,
        top_p=0.95,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
student.train()

rollout_ids = gen_out  # [B, prompt_len + generated_len]
total_len = rollout_ids.shape[1]
gen_len = total_len - prompt_len

print(f"rollout_ids shape: {rollout_ids.shape}  (prompt={prompt_len} + generated={gen_len})")
print(f"rollout_ids:\n  {rollout_ids[0].tolist()}")
print(f"\n新生成的 token（on-policy 轨迹）:")
for i in range(prompt_len, total_len):
    tid = rollout_ids[0, i].item()
    print(f"  位置 {i:>2}: id={tid:>6}  ->  {repr(tokenizer.decode([tid]))}")

print(f"\n完整解码: {tokenizer.decode(rollout_ids[0], skip_special_tokens=False)}")

# ═══════════════════════════════════════════════════════════════
# Step 3: 构造 attention mask 与 response mask
# ═══════════════════════════════════════════════════════════════
sep("3. 构造 rollout_attention_mask 与 response_mask")

rollout_attn = (rollout_ids != tokenizer.pad_token_id).long()
print(f"rollout_attention_mask (pad 位=0，有效位=1):\n  {rollout_attn[0].tolist()}")

# response_mask: completion 区域为 True
response_mask = torch.zeros(rollout_ids.shape, dtype=torch.bool, device=DEVICE)
response_mask[0, prompt_len:] = True
print(f"\nresponse_mask (只在 completion 区域为 True):\n  {response_mask[0].long().tolist()}")
print(f"  {''.join(['P'] * prompt_len + ['C'] * gen_len)}  (P=prompt, C=completion)")

# ═══════════════════════════════════════════════════════════════
# Step 4: 教师与学生对同一 rollout forward
# ═══════════════════════════════════════════════════════════════
sep("4. 教师与学生看到 *相同* 的 rollout_ids + attention_mask")
print("关键点：教师看到的前缀与学生完全一致！")
print(f"  教师 input_ids = rollout_ids = 学生采样的轨迹")
print(f"  教师 attention  = rollout_attention_mask = 同一份 mask")
print(f"  →  教师在每个位置看到的「历史」与学生完全相同")
print(f"  →  唯一区别：教师用自己更强的参数来预测下一 token 的分布")

with torch.no_grad():
    teacher_out = teacher(input_ids=rollout_ids, attention_mask=rollout_attn)
    teacher_logits = teacher_out.logits.float()  # [B, L, V]

student_out = student(input_ids=rollout_ids, attention_mask=rollout_attn)
student_logits = student_out.logits.float()  # [B, L, V]

print(f"\nteacher_logits shape: {teacher_logits.shape}  (B, L={total_len}, V={teacher_logits.shape[-1]})")
print(f"student_logits shape: {student_logits.shape}")

# ═══════════════════════════════════════════════════════════════
# Step 5: shift 对齐 + loss_mask 构造
# ═══════════════════════════════════════════════════════════════
sep("5. Shift 对齐与 loss_mask")
print("因果 LM：位置 j-1 的 logits 预测 token j")
print("所以 response_mask 向左移一位（右边补 False）作为 loss_mask：")

loss_mask = torch.zeros_like(response_mask)
loss_mask[:, :-1] = response_mask[:, 1:]
loss_mask[:, -1] = False
loss_mask = loss_mask & rollout_attn.bool()

print(f"\nresponse_mask: {response_mask[0].long().tolist()}")
print(f"loss_mask    : {loss_mask[0].long().tolist()}")
print()
print("含义：")
for i in range(total_len):
    rm = response_mask[0, i].item()
    lm = loss_mask[0, i].item()
    role = "prompt" if i < prompt_len else "completion"
    if lm:
        pred_token = rollout_ids[0, i + 1].item() if i + 1 < total_len else -1
        print(
            f"  位置 {i:>2} [{role:>10}] loss_mask=1 "
            f"→ logits[{i}] 预测 token[{i+1}]={pred_token} "
            f"({repr(tokenizer.decode([pred_token]))})"
        )
    elif rm:
        print(f"  位置 {i:>2} [{role:>10}] loss_mask=0 (最后一位，shift 后被丢弃)")
    elif i == prompt_len - 1:
        print(
            f"  位置 {i:>2} [{'prompt':>10}] loss_mask={lm} "
            f"→ logits[{i}] 预测 token[{i+1}] (第一个 completion token)"
        )

# ═══════════════════════════════════════════════════════════════
# Step 6: 逐 token 分布与 KL 计算——详细打印
# ═══════════════════════════════════════════════════════════════
sep("6. 逐 token 的 softmax / log_softmax / KL 运算")

# 只看有 loss_mask=1 的位置
active_positions = loss_mask[0].nonzero(as_tuple=True)[0].tolist()
print(f"有效位置（loss_mask=1）: {active_positions}")
print(f"温度 T = {TEMPERATURE}")
print()

# 取 top-5 方便展示
TOP_K = 5

for pos in active_positions:
    target_token = rollout_ids[0, pos + 1].item()
    print(f"─── 位置 {pos}: logits[{pos}] 预测 token[{pos+1}] "
          f"= {target_token} ({repr(tokenizer.decode([target_token]))}) ───")

    s_logits_raw = student_logits[0, pos]  # [V]
    t_logits_raw = teacher_logits[0, pos]  # [V]

    # 温度缩放
    s_logits_T = s_logits_raw / TEMPERATURE
    t_logits_T = t_logits_raw / TEMPERATURE

    # softmax / log_softmax
    s_log_probs = F.log_softmax(s_logits_T, dim=-1)
    t_log_probs = F.log_softmax(t_logits_T, dim=-1)
    s_probs = s_log_probs.exp()
    t_probs = t_log_probs.exp()

    # Top-K by teacher probs
    top_t_vals, top_t_ids = t_probs.topk(TOP_K)
    print(f"\n  教师 top-{TOP_K} (温度={TEMPERATURE}):")
    print(f"  {'token_id':>8} {'token':>12} {'prob':>10} {'log_prob':>10}")
    for k in range(TOP_K):
        tid = top_t_ids[k].item()
        print(
            f"  {tid:>8} {repr(tokenizer.decode([tid])):>12} "
            f"{t_probs[tid].item():>10.6f} {t_log_probs[tid].item():>10.4f}"
        )

    # 学生在同样 top-K token 上的分布
    print(f"\n  学生在教师 top-{TOP_K} token 上的分布:")
    print(f"  {'token_id':>8} {'token':>12} {'prob':>10} {'log_prob':>10}")
    for k in range(TOP_K):
        tid = top_t_ids[k].item()
        print(
            f"  {tid:>8} {repr(tokenizer.decode([tid])):>12} "
            f"{s_probs[tid].item():>10.6f} {s_log_probs[tid].item():>10.4f}"
        )

    # 逐 vocab 的 KL 贡献
    forward_kl_vec = t_probs * (t_log_probs - s_log_probs)  # [V]
    reverse_kl_vec = s_probs * (s_log_probs - t_log_probs)  # [V]
    forward_kl_sum = forward_kl_vec.sum().item()
    reverse_kl_sum = reverse_kl_vec.sum().item()
    gkd_loss_unscaled = (1 - BETA) * forward_kl_sum + BETA * reverse_kl_sum
    gkd_loss_scaled = gkd_loss_unscaled * (TEMPERATURE ** 2)

    print(f"\n  forward KL = Σ q·(log q - log p) = {forward_kl_sum:.6f}")
    print(f"  reverse KL = Σ p·(log p - log q) = {reverse_kl_sum:.6f}")
    print(f"  GKD loss (未缩放) = (1-β)·fwd + β·rev = {gkd_loss_unscaled:.6f}")
    print(f"  GKD loss (×T²)    = {gkd_loss_scaled:.6f}")
    print()

# ═══════════════════════════════════════════════════════════════
# Step 7: 汇总——完整 batch 的最终 loss
# ═══════════════════════════════════════════════════════════════
sep("7. 汇总 batch loss")

s_logits_T = student_logits / TEMPERATURE
t_logits_T = teacher_logits / TEMPERATURE
s_log_p = F.log_softmax(s_logits_T, dim=-1)
t_log_p = F.log_softmax(t_logits_T, dim=-1)
s_p = s_log_p.exp()
t_p = t_log_p.exp()

fwd = (t_p * (t_log_p - s_log_p)).sum(dim=-1)  # [B, L]
rev = (s_p * (s_log_p - t_log_p)).sum(dim=-1)  # [B, L]
per_token_loss = ((1 - BETA) * fwd + BETA * rev) * loss_mask.float()

print(f"per_token_loss (每个位置的损失，非有效位=0):")
print(f"  {[f'{v:.4f}' for v in per_token_loss[0].tolist()]}")

denom = loss_mask.float().sum()
loss_unscaled = per_token_loss.sum() / denom
loss_scaled = loss_unscaled * (TEMPERATURE ** 2)

print(f"\n有效 token 数 = {denom.item():.0f}")
print(f"avg per_token_loss = {loss_unscaled.item():.6f}")
print(f"最终 loss (×T²={TEMPERATURE**2}) = {loss_scaled.item():.6f}")

# 反传验证
loss_scaled.backward()
grad_norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
print(f"梯度范数 (clip 前) = {grad_norm.item():.4f}")
print("\n✅ 完整 OPD 一步可视化结束")
