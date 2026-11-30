import numpy as np


def token_rewards(score, logp_rl, logp_sft, beta=0.02):
    """Per-token rewards with the reward-model score on the final token."""
    log_ratio = np.asarray(logp_rl, dtype=float) - np.asarray(logp_sft, dtype=float)

    # 每个 token 加上对应的 KL 惩罚，最后一个 token 额外获得 RM 分数
    rewards = -beta * log_ratio
    rewards[-1] += score

    return np.round(rewards, 6).tolist()


def ppo_ptx_objective(scores, logp_rl, logp_sft, pretrain_logp,
                      beta=0.02, gamma=27.8):
    """Return the RL term, pretraining term, and combined objective."""
    # 每条回答先沿 token 求和，兼容不同长度的回答
    response_log_ratios = np.array([
        np.sum(np.asarray(rl, dtype=float) - np.asarray(sft, dtype=float))
        for rl, sft in zip(logp_rl, logp_sft)
    ])

    mean_log_ratio = float(np.mean(response_log_ratios))
    rl_term = float(np.mean(np.asarray(scores, dtype=float)
                            - beta * response_log_ratios))

    # 每条预训练序列先求总 log-likelihood，再对序列取平均
    ptx_term = (
        float(np.mean([np.sum(seq, dtype=float) for seq in pretrain_logp]))
        if len(pretrain_logp) > 0
        else 0.0
    )

    # 用未舍入的两项计算总目标，最后统一舍入
    objective = rl_term + gamma * ptx_term
    return {
        "mean_log_ratio": round(mean_log_ratio, 4),
        "rl_term": round(rl_term, 4),
        "ptx_term": round(ptx_term, 4),
        "objective": round(objective, 4),
    }


def rlhf_settings(iteration, n_episodes=256000):
    """Return InstructGPT's RLHF settings and learning-rate scale."""
    batch = 512
    minibatch = 64
    minibatches = batch // minibatch
    inner_epochs = 1
    iterations = n_episodes // batch
    pretrain_per_episode = 8

    # 第 0 轮从峰值学习率的 10% 开始，第 10 轮达到峰值
    lr_scale = 0.1 + 0.9 * min(iteration, 10) / 10

    return {
        "batch": batch,
        "minibatch": minibatch,
        "minibatches": minibatches,
        "inner_epochs": inner_epochs,
        "iterations": iterations,
        "gradient_steps": iterations * minibatches * inner_epochs,
        "beta": 0.02,
        "gamma": 27.8,
        "clip": 0.2,
        "ema_decay": 0.992,
        "pretrain_per_minibatch": pretrain_per_episode * minibatch,
        "pretrain_total": pretrain_per_episode * n_episodes,
        "lr_scale": round(lr_scale, 10),
    }


def ema_update(ema, params, decay=0.992):
    """Return the updated exponential moving average of the parameters."""
    # 逐元素混合旧 EMA 和当前参数
    old_ema = np.asarray(ema, dtype=float)
    current_params = np.asarray(params, dtype=float)
    updated = decay * old_ema + (1.0 - decay) * current_params
    return np.round(updated, 6).tolist()