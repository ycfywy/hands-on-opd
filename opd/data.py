"""数据加载：构造用于 on-policy 采样的 prompt 批次。

默认提供一组内置的数学/推理 prompt，便于离线快速跑通；
也支持通过 ``dataset_name`` 从 HuggingFace Datasets 加载。
"""

from __future__ import annotations

import itertools
from typing import Iterator, List

from .config import OPDConfig

# 内置示例 prompts（无需联网即可跑通 demo）。
_BUILTIN_PROMPTS: List[str] = [
    "用简单的语言解释什么是梯度下降。",
    "一个长方形的长是 8 厘米，宽是 5 厘米，它的面积是多少？请给出推理过程。",
    "把下面这句话翻译成英文：今天天气很好，我想去公园散步。",
    "写一个 Python 函数，判断一个整数是否是质数。",
    "小明有 12 个苹果，分给 3 个朋友，每人分得一样多，每人几个？",
    "解释一下「过拟合」是什么，以及如何缓解。",
    "列出三种常见的排序算法，并简述各自的时间复杂度。",
    "如果今天是星期三，那么 100 天后是星期几？请给出推理。",
    "用一句话总结牛顿第二定律。",
    "写一首关于秋天的四行小诗。",
    "解释 HTTP 和 HTTPS 的主要区别。",
    "计算 (3 + 5) * 2 - 4 的结果，并展示每一步。",
    "什么是递归？请举一个简单的例子。",
    "把列表 [3, 1, 4, 1, 5, 9, 2, 6] 从小到大排序，给出结果。",
    "简述监督学习与无监督学习的区别。",
    "一辆车以 60 km/h 行驶 2.5 小时，行驶了多少公里？",
]


def _format_chat(tokenizer, prompt: str) -> str:
    """尽量用模型自带的 chat template 包装 prompt。"""
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": prompt}]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return prompt


def load_prompts(cfg: OPDConfig) -> List[str]:
    """返回原始 prompt 字符串列表。"""
    if cfg.dataset_name is None:
        return list(_BUILTIN_PROMPTS)

    from datasets import load_dataset

    ds = load_dataset(cfg.dataset_name, split=cfg.dataset_split)
    field = cfg.prompt_field
    if field not in ds.column_names:
        raise KeyError(
            f"数据集 {cfg.dataset_name} 中找不到字段 '{field}'，"
            f"可用字段: {ds.column_names}"
        )
    return [str(x) for x in ds[field]]


def prompt_batches(
    cfg: OPDConfig, tokenizer
) -> Iterator[List[str]]:
    """无限循环地产出经过 chat template 包装的 prompt 批次。"""
    prompts = load_prompts(cfg)
    formatted = [_format_chat(tokenizer, p) for p in prompts]

    cycler = itertools.cycle(formatted)
    while True:
        batch = list(itertools.islice(cycler, cfg.batch_size))
        yield batch
