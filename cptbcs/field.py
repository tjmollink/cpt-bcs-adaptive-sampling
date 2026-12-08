"""
Synthetic ground truth (thesis Section 3.1).

A stationary 2D Gaussian random field on ln(Qtn) is simulated by circulant
embedding (Dietrich & Newsam, 1993) with the Vanmarcke exponential covariance

    rho(dz, dx) = exp(-2 * sqrt((dz/delta_v)^2 + (dx/delta_h)^2))      (Eq. 3.1)
"""
import numpy as np


def grf_2d(n_z, n_x, dz, dx, delta_v, delta_h, rng):
    """Zero-mean, unit-variance 2D GRF on an (n_z, n_x) grid."""
    lag_z = (np.arange(n_z) * dz)[:, None]
    lag_x = (np.arange(n_x) * dx)[None, :]
    c = np.exp(-2.0 * np.sqrt((lag_z / delta_v) ** 2 + (lag_x / delta_h) ** 2))

    # Embed the covariance in a symmetric circulant matrix, so it can be factorised with the FFT
    m_z, m_x = 2 * (n_z - 1), 2 * (n_x - 1)
    circ = np.zeros((m_z, m_x))
    circ[:n_z, :n_x] = c
    circ[n_z:, :n_x] = c[-2:0:-1, :]
    circ[:n_z, n_x:] = c[:, -2:0:-1]
    circ[n_z:, n_x:] = c[-2:0:-1, -2:0:-1]

    # The eigenvalues of the circulant matrix are its 2D FFT
    eig = np.maximum(np.real(np.fft.fft2(circ)), 0.0)
    noise = rng.standard_normal((m_z, m_x)) + 1j * rng.standard_normal((m_z, m_x))
    field = np.real(np.fft.ifft2(np.sqrt(eig) * noise)) * np.sqrt(m_z * m_x)
    return field[:n_z, :n_x]


def effective_stress(z, site):
    """sigma'_v0(z) in the clay layer below the saturated fill [kPa]."""
    s = (site['gamma_eff_overb'] * site['H_overburden']
         + (site['gamma_clay'] - site['gamma_w']) * z)
    return np.maximum(s, site['sigma_eff_min'])


def total_stress(z, site):
    """sigma_v0(z) [kPa]; only needed to back-compute q_t for plotting."""
    gamma_sat_overb = site['gamma_eff_overb'] + site['gamma_w']
    return gamma_sat_overb * site['H_overburden'] + site['gamma_clay'] * z


def qt_from_lnQt(lnQt, z, site):
    """q_t = Qtn * sigma'_v0 + sigma_v0 [kPa] (inverse of the Qtn normalisation)."""
    s_eff, s_tot = effective_stress(z, site), total_stress(z, site)
    shape = (-1,) + (1,) * (np.ndim(lnQt) - 1)
    return np.exp(lnQt) * s_eff.reshape(shape) + s_tot.reshape(shape)


def generate_field(seed, site):
    """
    One synthetic realisation.

    Returns a dict with
        x, z          : grid coordinates [m]
        lnQt          : (n_z, n_x) true ln(Qtn) field
        sigma_eff     : (n_z,) effective vertical stress [kPa]
    """
    z = np.arange(0.0, site['z_max'] + site['dz'] / 2, site['dz'])
    x = np.arange(0.0, site['x_max'] + site['dx'] / 2, site['dx'])
    # own generator, so every strategy sees the same field
    rng = np.random.default_rng(seed)
    g = grf_2d(len(z), len(x), site['dz'], site['dx'],
               site['delta_v'], site['delta_h'], rng)
    lnQt = site['mu_lnQt'] + site['sigma_lnQt'] * g

    return {'x': x, 'z': z, 'lnQt': lnQt,
            'sigma_eff': effective_stress(z, site), 'seed': seed}


def extract_cpts(field, x_positions):
    """
    Simulated CPTs (Section 3.1.2): the noiseless ln(Qtn) profile at the
    grid column nearest to each requested position.

    Returns a list of dicts with
        x, j           : horizontal position [m] and index in field['x']
        lnQt           : (n_z,) true ln(Qtn) profile at that location
    """
    cpts = []
    for x_req in x_positions:
        j = int(np.argmin(np.abs(field['x'] - x_req)))
        cpts.append({'x': float(field['x'][j]), 'j': j,
                     'lnQt': field['lnQt'][:, j].copy()})
    return cpts
