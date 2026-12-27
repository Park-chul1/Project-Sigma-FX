from __future__ import annotations

import numpy as np


def make_scores(X: np.ndarray, f_pred: np.ndarray, tradable_mask: np.ndarray | None = None) -> np.ndarray:
    """Compute factor scores score[t,n] = X[t,n,:] @ f_pred[t,:]."""
    X = np.asarray(X, dtype=float)
    f_pred = np.asarray(f_pred, dtype=float)
    if X.ndim != 3:
        raise ValueError(f"X must be 3-D [T,N,K], got shape {X.shape}")
    if f_pred.ndim != 2:
        raise ValueError(f"f_pred must be 2-D [T,K], got shape {f_pred.shape}")
    T, N, K = X.shape
    if f_pred.shape != (T, K):
        raise ValueError(f"f_pred shape {f_pred.shape} must equal {(T, K)}")

    X_safe = np.where(np.isfinite(X), X, 0.0)
    f_safe = np.where(np.isfinite(f_pred), f_pred, 0.0)
    scores = np.einsum("tnk,tk->tn", X_safe, f_safe)

    valid_pred = np.isfinite(f_pred).any(axis=1)
    scores[~valid_pred, :] = np.nan

    if tradable_mask is not None:
        mask = np.asarray(tradable_mask, dtype=bool)
        if mask.shape != (T, N):
            raise ValueError(f"tradable_mask shape {mask.shape} must equal {(T, N)}")
        scores = np.where(mask, scores, np.nan)

    return scores
