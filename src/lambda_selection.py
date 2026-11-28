import numpy as np

from src.conformal import conformal_quantile, construct_interval
from src.metrics import mpiw, picp
from src.scores import attention_aware_score


def select_lambda(y_val, mu_val, var_val, offdiag_val, lambda_grid, alpha):
    best_lam = 0.0
    min_mpiw = float('inf')
    nominal = 1 - alpha

    for lam in lambda_grid:
        scores, sigma_eff = attention_aware_score(y_val, mu_val, var_val, offdiag_val, lam)
        q_hat = conformal_quantile(scores, alpha)
        lower, upper = construct_interval(mu_val, sigma_eff, q_hat)

        cov = picp(y_val, lower, upper)
        width = mpiw(lower, upper)

        # Constraint: validation coverage must not fall below the nominal
        # coverage (tolerance 0.01)
        if cov >= nominal - 0.01:
            if width < min_mpiw:
                min_mpiw = width
                best_lam = lam

    return best_lam
