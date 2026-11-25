import torch

def mse(pred, target):
    """
    Compute mean squared error between pred and target.

    Args:
        pred (torch.Tensor): Predicted values.
        target (torch.Tensor): Ground-truth values (same shape as pred).

    Returns:
        float: Mean of squared differences.
    """
    # 逐元素计算预测误差，再平方
    squared_errors = (pred - target) ** 2

    # 对所有元素取平均，再将标量张量转为 Python float
    return torch.mean(squared_errors).item()
