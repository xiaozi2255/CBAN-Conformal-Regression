import numpy as np
from scipy.stats import norm


def picp(y, lower, upper):
    return np.mean((y >= lower) & (y <= upper))


def tail_miss_rates(y, lower, upper):
    return np.mean(y < lower), np.mean(y > upper)


def mpiw(lower, upper):
    return np.mean(upper - lower)


def decile_conditional_coverage(y, lower, upper, sigma_eff, n_bins=10):
    bins = np.quantile(sigma_eff, np.linspace(0, 1, n_bins + 1))
    bin_ids = np.digitize(sigma_eff, bins[1:-1])
    picp_b = []
    for b in range(n_bins):
        mask = bin_ids == b
        if mask.sum() > 0:
            picp_b.append(picp(y[mask], lower[mask], upper[mask]))
    picp_b = np.array(picp_b)
    delta_cond = np.max(np.abs(picp_b - 0.95))
    cce = np.mean(np.abs(picp_b - 0.95))
    return picp_b, delta_cond, cce


def crps_gaussian(y, mu, sigma):
    z = (y - mu) / sigma
    return np.mean(sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi)))
