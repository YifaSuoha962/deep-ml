import torch
from collections import Counter


def pass_at_1(responses_correct: torch.Tensor) -> float:
    """Return the fraction of correct responses."""
    n = responses_correct.numel()
    if n == 0:
        raise ValueError("responses_correct must not be empty")

    # 布尔张量求和得到正确样本数，再除以总样本数。
    return responses_correct.sum().item() / n


def majority_voting(responses: list[str]) -> str:
    """Return the most frequent answer, breaking ties by first appearance."""
    if not responses:
        raise ValueError("responses must not be empty")

    # Counter.most_common 在频次相同时按首次出现顺序排列。
    counts = Counter(responses)
    answer, _ = counts.most_common(1)[0]
    return answer


def pass_at_k(n: int, c: int, k: int) -> float:
    """Estimate the probability of at least one correct response in k draws."""
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Expected 1 <= k <= n and 0 <= c <= n")

    # 不可能出现一次所有答案全错的情况，即每次抽样必有正确答案
    wrong = n - c
    if wrong < k:
        return 1.0

    # 不放回抽取 k 个样本，逐次累乘全抽错的概率。
    all_wrong_prob = 1.0
    for i in range(k):
        all_wrong_prob *= (wrong - i) / (n - i)

    # 至少一次正确的概率等于 1 减去全错的概率。
    return 1.0 - all_wrong_prob