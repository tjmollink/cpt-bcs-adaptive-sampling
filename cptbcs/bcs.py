"""
MCMC-BCS reconstruction of the 2D ln(Qtn) field from CPT columns
(thesis Section 3.2).

The field is written in a truncated 2D DCT basis,
    f(z, x) = sum_{k1 < T1, k2 < T2} B1[z, k1] * B2[x, k2] * w[k2, k1],
and the posterior over w is sampled with the Kronecker Gibbs sampler.
"""
import numpy as np

from .mcmc import dct_basis, mcmc_sample_kron


def horizontal_truncation(n_cpt, mult):
    """T2 = round(n_CPT * mult), re-evaluated at every iteration (Eq. 3.2)."""
    return round(n_cpt * mult)


def run_bcs(cpts, z, x, T1, T2, nburn, lag, nb):
    """
    Posterior of ln(Qtn) on the full (z, x) grid.

    Returns
    -------
    samples : (n_z, n_x, nb) posterior realisations
    mean    : (n_z, n_x)     posterior mean
    std     : (n_z, n_x)     posterior standard deviation
    """
    A1 = dct_basis(len(z))[:, :T1]           # (n_z, T1)
    A2 = dct_basis(len(x))[:, :T2]           # (n_x, T2)

    cols = [c['j'] for c in cpts]            # grid column of each CPT
    Y = np.array([c['lnQt'] for c in cpts])  # (n_cpt, n_z)

    # Mean-centre the observations for numerical stability; added back below
    y_mean = float(Y.mean())
    W = mcmc_sample_kron(A1, A2[cols, :], Y - y_mean, nburn, lag, nb)

    # Rebuild each posterior field: (n_z x T1) @ (T1 x T2) @ (T2 x n_x) = (n_z x n_x)
    samples = np.stack([A1 @ W[:, :, s].T @ A2.T for s in range(nb)], axis=2) + y_mean
    return samples, samples.mean(axis=2), samples.std(axis=2)
