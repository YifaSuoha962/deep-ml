import numpy as np

def bincount(a: np.ndarray, n_bins: int) -> np.ndarray:
    """Count occurrences of 0..n_bins-1 in integer array a."""
    # 1. 生成桶编号并转成列向量，形状为 (n_bins, 1)
    bins = np.arange(n_bins)[:, None]

    # 2. 通过广播比较每个桶编号和每个输入元素
    # matches[k, j] 表示第 j 个元素是否等于 k，形状为 (n_bins, len(a))
    matches = bins == a[None, :]

    # 3. 按行求和，True 计为 1，False 计为 0
    # 指定整数类型，返回长度为 n_bins 的一维计数数组
    return matches.sum(axis=1, dtype=np.int64)