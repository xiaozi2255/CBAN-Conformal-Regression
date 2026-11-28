import numpy as np


def attention_aware_sigma_eff(Sigma_diag, Sigma_offdiag_ref, lam):
    """
    Compute the effective standard deviation sigma_eff.

    Sigma_diag: shape (n,), diagonal predictive variance
    Sigma_offdiag_ref: shape (n, |D_ref|), absolute covariance with the reference set
    """
    mean_abs_off = np.mean(Sigma_offdiag_ref, axis=1)
    return np.sqrt(Sigma_diag + lam * mean_abs_off)


def compute_scores(y, mu, sigma_eff):
    """Symmetric absolute-residual normalized score."""
    return np.abs(y - mu) / sigma_eff


def conformal_quantile(scores, alpha):
    """Finite-sample corrected quantile."""
    n = len(scores)
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    return np.quantile(scores, q_level, method='higher')


def construct_interval(mu, sigma_eff, q_hat):
    return mu - q_hat * sigma_eff, mu + q_hat * sigma_eff
