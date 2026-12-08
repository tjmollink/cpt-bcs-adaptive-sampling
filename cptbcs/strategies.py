"""
The four CPT placement strategies (thesis Section 3.4, Table 3.3).
Names in the report: random, widest gap (sequential_midpoint),
integrated uncertainty (integrated_variance), maximum uncertainty
(maximum_variance).

Every strategy has the same signature
    choose(S_std, x, existing_x, excl_m) -> index of the next CPT column
where S_std is the posterior settlement standard deviation sigma_S(x).
"""
import numpy as np


def _gaps(x, existing_x):
    """Gap boundaries including the domain edges."""
    return np.concatenate([[x[0]], np.sort(existing_x), [x[-1]]])


def _nearest(x, x0):
    return int(np.argmin(np.abs(x - x0)))


def _outside_exclusion(x, existing_x, excl_m):
    dist = np.min(np.abs(x[:, None] - np.asarray(existing_x)[None, :]), axis=1)
    return dist >= excl_m


def random(S_std, x, existing_x, excl_m):
    """Uniformly random location outside the exclusion zone."""
    return int(np.random.choice(np.where(_outside_exclusion(x, existing_x, excl_m))[0]))


def sequential_midpoint(S_std, x, existing_x, excl_m):
    """Midpoint of the widest gap; ties (within 1 m) broken at random."""
    b = _gaps(x, existing_x)
    width = np.diff(b)
    tied = np.where(width >= width.max() - 1.0)[0]
    i = int(np.random.choice(tied))
    return _nearest(x, 0.5 * (b[i] + b[i + 1]))


def integrated_variance(S_std, x, existing_x, excl_m):
    """Midpoint of the gap with the largest integral of sigma_S over the gap."""
    b = _gaps(x, existing_x)
    valid = np.isfinite(S_std) & (S_std > 0)

    best, best_i = -np.inf, 0
    for i in range(len(b) - 1):
        inside = (x > b[i]) & (x < b[i + 1]) & valid
        if inside.sum() < 2:
            continue
        integral = float(np.trapezoid(S_std[inside], x[inside]))
        if integral > best:
            best, best_i = integral, i

    lo, hi = b[best_i], b[best_i + 1]
    interior = np.where((x > lo) & (x < hi) & valid)[0]
    mid = 0.5 * (lo + hi)
    if len(interior):
        return int(interior[np.argmin(np.abs(x[interior] - mid))])
    return _nearest(x, mid)


def maximum_variance(S_std, x, existing_x, excl_m):
    """Location of the largest pointwise sigma_S outside the exclusion zone."""
    ok = _outside_exclusion(x, existing_x, excl_m) & np.isfinite(S_std) & (S_std > 0)
    return int(np.argmax(np.where(ok, S_std, -np.inf)))


STRATEGIES = {
    'random':              random,
    'sequential_midpoint': sequential_midpoint,
    'integrated_variance': integrated_variance,
    'maximum_variance':    maximum_variance,
}
