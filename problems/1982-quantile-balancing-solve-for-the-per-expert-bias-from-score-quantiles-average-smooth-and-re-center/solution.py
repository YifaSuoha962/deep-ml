import numpy as np


def qb_route(scores, beta, k):
    """Route one micro-batch and compute its local balancing bias."""
    scores = np.asarray(scores, dtype=float)
    num_tokens, num_experts = scores.shape

    if not 1 <= k < num_experts:
        raise ValueError("k must satisfy 1 <= k < number of experts")
    if num_tokens == 0 or (num_tokens * k) % num_experts:
        raise ValueError("T must be positive and T * k must be divisible by N")

    capacity = num_tokens * k // num_experts

    # 按 s - beta 降序排列。稳定排序让同分专家按索引从小到大排列。
    adjusted_scores = scores - beta
    order = np.argsort(-adjusted_scores, axis=1, kind="stable")
    idx = order[:, :k]  # (T, k)

    # 每个 token 的门槛是第 k+1 名的分数。保留 (T, 1) 以便广播。
    cutoffs = np.take_along_axis(adjusted_scores, order[:, k:k + 1], axis=1)
    margins = scores - cutoffs  # (T, N)

    # 沿 token 轴降序排序，取索引 capacity，即第 capacity+1 大的值。
    beta_local = np.sort(margins, axis=0)[::-1][capacity]  # (N,)
    return idx, beta_local


def qb_train(steps, k, ema=0.0):
    """Update the routing bias once per global batch and report MaxVio."""
    result = {"global_maxvio": [], "micro_maxvio": [], "beta": []}
    if not steps:
        return result
    if not steps[0]:
        raise ValueError("global batches must contain at least one micro-batch")

    num_experts = np.asarray(steps[0][0]).shape[1]
    beta = np.zeros(num_experts, dtype=float)

    def maxvio(counts):
        return counts.max() / counts.mean() - 1.0

    for batch in steps:
        if not batch:
            raise ValueError("global batches must contain at least one micro-batch")

        global_counts = np.zeros(num_experts, dtype=np.int64)
        micro_vios = []
        local_betas = []

        # 同一个 global batch 内，所有 micro-batch 共用当前 beta。
        for scores in batch:
            idx, beta_local = qb_route(scores, beta, k)
            counts = np.bincount(idx.ravel(), minlength=num_experts)
            global_counts += counts
            micro_vios.append(maxvio(counts))
            local_betas.append(beta_local)

        # 全局指标先合计专家计数再求 MaxVio，微批指标先求 MaxVio 再取平均。
        result["global_maxvio"].append(round(float(maxvio(global_counts)), 4))
        result["micro_maxvio"].append(round(float(np.mean(micro_vios)), 4))

        # 汇总局部偏置，做 EMA 和去均值，供下一个 global batch 使用。
        mean_local_beta = np.mean(local_betas, axis=0)
        beta = ema * beta + (1.0 - ema) * mean_local_beta
        beta -= beta.mean()

    result["beta"] = (np.round(beta, 4) + 0.0).tolist()
    return result