"""
Evaluation metrics against the known truth (thesis Section 3.5).
"""
import numpy as np


def relative_error(S_mean, S_true):
    """
    Relative error (Eq. 3.8): RMS error of the posterior-mean settlement
    divided by the mean true settlement.
    """
    return float(np.sqrt(np.mean((S_mean - S_true) ** 2)) / np.mean(S_true))


def crps(S_samples, S_true):
    """
    Continuous Ranked Probability Score of the Monte Carlo ensemble (Eq. 3.9),

        CRPS(x) = E|S - S_true| - 0.5 E|S - S'|,

    with the expectations replaced by sample means, averaged over x.

    S_samples : (n_x, nb), S_true : (n_x,)
    """
    n = S_samples.shape[1]
    term1 = np.mean(np.abs(S_samples - S_true[:, None]), axis=1)
    # mean of |S_i - S_j| over all pairs, from the sorted samples
    s = np.sort(S_samples, axis=1)
    weights = 2 * np.arange(1, n + 1) - n - 1
    term2 = 2.0 * (s @ weights) / n ** 2
    return float(np.mean(term1 - 0.5 * term2))


def coverage_90(samples, truth, axis):
    """Fraction of grid points where the truth lies in the 5-95 % interval."""
    lo, hi = np.percentile(samples, [5, 95], axis=axis)
    return float(np.mean((truth >= lo) & (truth <= hi)))
