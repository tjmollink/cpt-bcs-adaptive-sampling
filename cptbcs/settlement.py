"""
Settlement model and Monte Carlo propagation (thesis Section 3.3).

Robertson (2009), fine-grained soils:
    Qtn = min(exp(lnQtn), 14), Qtn >= 1                        (Eq. 3.3)
    M   = alpha_M * q_net = Qtn^2 * sigma'_v0          [kPa]  (Eq. 3.4)
    S   = delta_P * sum_z dz / M(x, z)                 [m]    (Eq. 3.5)
"""
import numpy as np


def constrained_modulus(lnQt, sigma_eff):
    """M [kPa] for a field (n_z, n_x) or a stack of fields (n_z, n_x, nb)."""
    qtn = np.clip(np.exp(lnQt), 1.0, 14.0)
    s = sigma_eff.reshape((-1,) + (1,) * (lnQt.ndim - 1))
    return qtn ** 2 * s


def settlement(lnQt, sigma_eff, delta_P, dz):
    """Column-wise 1D settlement [m]; shape (n_x,) or (n_x, nb)."""
    M = constrained_modulus(lnQt, sigma_eff)
    return delta_P * np.sum(dz / M, axis=0)


def covm(S_samples):
    """
    COV_S (Eq. 3.6): half-width of the 90 % prediction interval divided by
    the posterior mean, averaged over x.
    S_samples : (n_x, nb)
    """
    p05, p95 = np.percentile(S_samples, [5, 95], axis=1)
    return float(np.mean((p95 - p05) / (2.0 * S_samples.mean(axis=1))))
