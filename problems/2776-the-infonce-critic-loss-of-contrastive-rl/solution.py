import numpy as np


def infonce_critic_loss(F):
    """Return (loss, per_row) for the InfoNCE critic loss of a square matrix of critic values."""
    try:
        F = np.asarray(F, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("F must be a non-empty square matrix") from exc

    if F.ndim != 2 or F.shape[0] != F.shape[1] or F.shape[0] == 0:
        raise ValueError("F must be a non-empty square matrix")

    B = F.shape[0]

    # Stable log-sum-exp along each row.
    row_max = np.max(F, axis=1, keepdims=True)

    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        shifted = F - row_max
        log_denom = np.log(np.sum(np.exp(shifted), axis=1))

    per_row = log_denom + row_max[:, 0] - np.diag(F)
    loss = float(np.sum(per_row))

    return loss, per_row