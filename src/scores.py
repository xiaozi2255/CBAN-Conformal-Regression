import numpy as np

from src.conformal import attention_aware_sigma_eff


def absolute_residual_score(y, mu, sigma_eff=None):
    """Plain absolute residual (not normalized)."""
    return np.abs(y - mu)


def sigma_normalized_score(y, mu, sigma_diag):
    """Standard sigma-normalized score."""
    return np.abs(y - mu) / np.sqrt(sigma_diag)


def attention_aware_score(y, mu, sigma_diag, sigma_offdiag_ref, lam):
    """The proposed attention-aware score."""
    sigma_eff = attention_aware_sigma_eff(sigma_diag, sigma_offdiag_ref, lam)
    return np.abs(y - mu) / sigma_eff, sigma_eff
