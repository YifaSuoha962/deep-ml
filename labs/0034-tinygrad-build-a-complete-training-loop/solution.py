# --- cell 1 ---
from tinygrad import Tensor
from tinygrad.nn.state import get_parameters
from tinygrad.nn.optim import Adam


def train_model(model, X_train, y_train, X_val, y_val, epochs, batch_size, lr):
    """Train a tinygrad classifier and return per-epoch metrics."""
    optimizer = Adam(get_parameters(model), lr=lr)
    history = []
    n_samples = X_train.shape[0]
    n_batches = (n_samples + batch_size - 1) // batch_size
    val_labels = y_val.numpy()

    for epoch in range(1, epochs + 1):
        Tensor.training = True

        # 每轮生成新的排列，特征和标签使用同一组索引。
        permutation = Tensor.randperm(n_samples, device=X_train.device)
        epoch_loss = 0.0

        for start in range(0, n_samples, batch_size):
            # 切片会保留最后一个不足 batch_size 的批次。
            indices = permutation[start:start + batch_size]
            x_batch = X_train[indices]
            y_batch = y_train[indices.to(y_train.device)]

            # 清空上一批的梯度，再计算当前批次的损失和梯度。
            optimizer.zero_grad()
            logits = model(x_batch)
            loss = logits.sparse_categorical_crossentropy(y_batch)
            loss.backward()

            # 读取更新前的损失，然后用当前梯度更新参数。
            epoch_loss += float(loss.item())
            optimizer.step()

        # 切换到评估模式，用本轮更新后的模型计算验证指标。
        Tensor.training = False
        val_logits = model(X_val)
        val_loss = float(val_logits.sparse_categorical_crossentropy(y_val).item())
        predictions = val_logits.argmax(axis=1).numpy()
        val_accuracy = float((predictions == val_labels).mean())

        history.append({
            "epoch": epoch,
            "train_loss": epoch_loss / n_batches,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        })

    return history