import numpy as np

def transformer_encoder_layer(
    X: np.ndarray,
    weights: dict,
    num_heads: int,
    eps: float = 1e-5
) -> np.ndarray:
    """Transformer Encoder forward pass，采用残差相加后归一化的 Post-Norm 结构。"""
    batch_size, seq_len, d_model = X.shape
    if num_heads <= 0 or d_model % num_heads != 0:
        raise ValueError("num_heads must be positive and evenly divide d_model")

    d_head = d_model // num_heads

    def layer_norm(x, gamma, beta):
        # 每个 token 独立沿特征轴归一化，使用总体方差（ddof=0）
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True, ddof=0)
        return gamma * (x - mean) / np.sqrt(var + eps) + beta

    # 1. 查询、键、值投影：(B, T, d_model)
    Q = X @ weights['W_q']
    K = X @ weights['W_k']
    V = X @ weights['W_v']

    # 拆分多头：(B, T, H, d_head) -> (B, H, T, d_head)
    Q = Q.reshape(batch_size, seq_len, num_heads, d_head).transpose(0, 2, 1, 3)
    K = K.reshape(batch_size, seq_len, num_heads, d_head).transpose(0, 2, 1, 3)
    V = V.reshape(batch_size, seq_len, num_heads, d_head).transpose(0, 2, 1, 3)

    # 缩放点积：scores[b, h, i, j] = Q[b,h,i] · K[b,h,j] / sqrt(d_head)
    scores = (Q @ K.swapaxes(-1, -2)) / np.sqrt(d_head)

    # 沿 key 位置做稳定 softmax；Encoder 中每个位置可关注整个序列
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    exp_scores = np.exp(scores)
    attention_weights = exp_scores / np.sum(
        exp_scores, axis=-1, keepdims=True
    )

    # 按注意力权重汇总 V，拼回各头，再做输出投影
    head_outputs = attention_weights @ V                     # (B, H, T, d_head)
    concatenated = head_outputs.transpose(0, 2, 1, 3).reshape(
        batch_size, seq_len, d_model
    )
    attention_output = concatenated @ weights['W_o']

    # 2. 第一次 Add & Norm：Z = LayerNorm(X + Attention(X))
    Z = layer_norm(
        X + attention_output, weights['gamma1'], weights['beta1']
    )

    # 3. 逐位置前馈网络：FFN(Z) = ReLU(ZW1 + b1)W2 + b2
    hidden = np.maximum(0.0, Z @ weights['W1'] + weights['b1'])
    ffn_output = hidden @ weights['W2'] + weights['b2']

    # 4. 第二次 Add & Norm，输出形状为 (B, T, d_model)
    return layer_norm(
        Z + ffn_output, weights['gamma2'], weights['beta2']
    )