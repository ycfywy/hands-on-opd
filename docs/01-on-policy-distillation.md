# On-Policy Distillation（在线策略蒸馏）

> Hands-on OPD —— 从概念到实践，理解大模型后训练中的「在线策略蒸馏」。

## 1. 一句话概述

**On-Policy Distillation（OPD，在线策略蒸馏）** 是一种大模型后训练方法：
让**学生模型自己采样**生成轨迹，再用一个更强的**教师模型对学生生成的每一个 token 打分**，
学生通过最小化与教师分布之间的 KL 散度来学习。

它把两件好事结合在了一起：

- **On-policy（在线）的相关性**：在学生模型「自己真实会遇到的状态分布」上训练，避免分布偏移（distribution shift / exposure bias）。
- **Distillation（蒸馏）的密集监督**：教师在每个 token 上给出完整的概率分布作为「密集奖励」，而不是像 RL 那样整段只有一个稀疏的标量奖励。

---

## 2. 背景：后训练的两个坐标轴

现代大模型训练通常分为三段：

| 阶段 | 目标 | 典型方法 |
| --- | --- | --- |
| Pre-training | 学习语言、常识、推理基础 | 海量语料自监督 |
| Mid-training | 注入领域知识 | 领域语料继续训练 |
| Post-training | 引出特定行为（对话、推理、对齐） | SFT / RL / Distillation |

后训练方法可以沿两个坐标轴划分：

- **数据来源是不是「自己生成」的？**
  - **On-policy**：从模型自身采样学习（如 RL）。
  - **Off-policy**：从外部固定目标学习（如 SFT、传统蒸馏）。
- **监督信号是稠密还是稀疏？**
  - **稠密**：每个 token 都有反馈（如蒸馏的分布监督）。
  - **稀疏**：整条序列只有一个标量奖励（如 RLHF 的 reward）。

把这两个坐标轴交叉，就能看清各方法的位置：

| | 稀疏奖励 | 稠密监督 |
| --- | --- | --- |
| **On-policy** | RL / RLHF | **On-Policy Distillation** ✅ |
| **Off-policy** | —— | SFT / Off-Policy Distillation |

OPD 正好落在「**自己采样 + 稠密监督**」这个最理想的象限。

---

## 3. Off-policy vs On-policy 蒸馏

### Off-policy distillation（传统蒸馏）
- 教师先生成一批轨迹，固定成数据集。
- 学生在**教师的轨迹**上做监督学习（最小化交叉熵 / forward KL）。
- 问题：学生在推理时会进入「教师轨迹里没出现过」的状态，一旦走偏就没人纠正，误差累积（compounding error）。

### On-policy distillation（在线蒸馏）
- 学生**先自己采样**生成轨迹 $x \sim \pi_\theta$。
- 教师对学生生成的轨迹**逐 token 打分**，给出参考分布 $\pi_{teacher}$。
- 学生在**自己的轨迹**上对齐教师分布。
- 优点：训练状态分布 = 真实推理状态分布，谁走偏就纠正谁。

---

## 4. 工作原理与损失函数

核心是在学生自己采样的轨迹上，最小化**逐 token 的反向 KL 散度（reverse KL）**：

$$
\mathcal{L}(\theta) = \mathbb{E}_{x \sim \pi_\theta}\left[ \sum_{t} D_{KL}\big(\pi_\theta(\cdot \mid x_{<t}) \,\|\, \pi_{teacher}(\cdot \mid x_{<t})\big) \right]
$$

要点：

1. **采样来自学生**：期望 $\mathbb{E}_{x \sim \pi_\theta}$ 是在学生策略下取的 —— 这就是「on-policy」。
2. **使用 reverse KL**：$D_{KL}(\pi_\theta \,\|\, \pi_{teacher})$ 具有 **mode-seeking（寻峰）** 特性，
   鼓励学生收敛到教师的某个具体、确定的行为，而不是把概率摊平到所有可能性上。
3. **逐 token 稠密信号**：每个 token 位置都贡献一个 KL 项，监督密度远高于 RL 的单一标量奖励。

---

## 5. 与其它方法的对比

| 方法 | 数据来源 | 监督信号 | 样本效率 | 分布偏移问题 |
| --- | --- | --- | --- | --- |
| SFT | 外部固定数据 | 稠密（交叉熵） | 高 | 严重（exposure bias） |
| Off-policy Distillation | 教师生成数据 | 稠密（KL） | 高 | 有 |
| RL / RLHF | 自己采样 | 稀疏（标量 reward） | 低 | 无 |
| **On-Policy Distillation** | **自己采样** | **稠密（逐 token KL）** | **高** | **无** |

> 直觉：RL 像「考完一整张卷子才告诉你总分」，而 OPD 像「每写一个字都有老师在旁边纠正」。

---

## 6. 典型应用场景

- **推理能力蒸馏**：把大教师模型的数学 / 代码推理能力压缩到小学生模型。
- **个性化助手**：在保持通用能力的同时贴近特定风格或角色。
- **持续学习 / 抗遗忘**：注入新领域知识时，用旧模型当教师约束行为，缓解灾难性遗忘（catastrophic forgetting）。
- **小模型对齐**：用对齐良好的大模型作为教师，低成本对齐小模型。

---

## 7. 动手实践要点（伪代码）

```python
for step in range(num_steps):
    # 1) 学生自己采样轨迹（on-policy）
    prompts = sample_prompts(batch_size)
    trajectories = student.generate(prompts)        # x ~ pi_theta

    # 2) 教师对学生轨迹逐 token 打分（不更新教师）
    with torch.no_grad():
        teacher_logprobs = teacher.score(trajectories)   # pi_teacher(·|x_<t)

    # 3) 计算学生在自身轨迹上的分布
    student_logprobs = student.score(trajectories)        # pi_theta(·|x_<t)

    # 4) 逐 token reverse KL 损失
    loss = reverse_kl(student_logprobs, teacher_logprobs).mean()

    # 5) 更新学生
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

实践注意事项：

- 教师与学生最好共享 **tokenizer / 词表**，否则逐 token 对齐会很麻烦。
- 教师全程 **冻结、no_grad**，只做评分。
- 采样温度、序列长度、KL 是否带温度系数都会显著影响效果。
- 可以与 SFT「冷启动」结合：先 SFT 让学生有基本能力，再用 OPD 精修。

---

## 8. 已验证的运行结果

本仓库已在单卡环境上跑通（Qwen2.5 系列，共享词表）：

```text
# 大教师 → 小学生（独立模式，真实学习信号）
teacher = Qwen2.5-1.5B-Instruct,  student = Qwen2.5-0.5B-Instruct + LoRA
[step 1/4] loss=0.4083
[step 2/4] loss=0.2492
[step 3/4] loss=0.3645
[step 4/4] loss=0.2902   # reverse KL 整体下降，蒸馏生效
```

### ⚠️ 关于 `shared_base` 同源模式的重要提醒

当 `shared_base=True` 且 teacher 与 student 来自**同一份未微调的 base** 时，
由于 LoRA 的 `B` 矩阵零初始化，训练初始 student 与 teacher 输出**完全一致**，
reverse KL 恒为 0（实测 `loss≈0.0000`，仅余 bf16 数值噪声），**没有学习信号**。

因此 `shared_base` 模式只适用于：

- student 已被 SFT / 其它训练偏离了 base（用旧 base 当教师做抗遗忘约束）；
- 或教师是「同架构但更强」的检查点。

要演示 OPD 的真正威力，请用**独立的、更强的教师**（`shared_base=False`）。

---

## 9. 参考资料

- Thinking Machines Lab, *On-Policy Distillation*（2025）。
- Hinton et al., *Distilling the Knowledge in a Neural Network*（2015）—— 知识蒸馏奠基工作。
- DAgger / 序列决策中的分布偏移相关研究 —— 解释为何 on-policy 数据重要。

---

> 📌 本文档为 `Hands-on-opd` 项目的概念入门。后续可在此基础上补充可运行的训练脚本、数据集与评测。
