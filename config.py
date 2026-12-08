"""
All model and run parameters in one place.

SITE  -> thesis Table 3.1 (synthetic field, domain, geotechnical scenario)
RUN   -> thesis Table 3.2 + Section 3.4/3.5 (BCS inference, adaptive loop, batch)
"""

SITE = {
    # Spatial grid: 2D vertical cross-section of the soft clay layer
    'z_max': 10.0,    # m    domain depth (soft layer thickness)
    'dz':    0.10,    # m    vertical node spacing   -> 101 nodes
    'x_max': 250.0,   # m    domain length
    'dx':    1.0,     # m    horizontal node spacing -> 251 nodes

    # Gaussian random field on ln(Qtn)
    'mu_lnQt':    1.609,  # ln(5): median Qtn = 5 (soft NC / lightly OC clay)
    'sigma_lnQt': 0.198,  # log-space standard deviation (COV(Qtn) ~ 20 %)
    'delta_v':    1.5,    # m  vertical scale of fluctuation
    'delta_h':    60.0,   # m  horizontal scale of fluctuation

    # Geotechnical scenario: 7 m saturated sand fill over soft clay,
    # water table at ground surface (Dutch polder conditions)
    'H_overburden':     7.0,    # m
    'gamma_eff_overb':  9.19,   # kN/m3  effective unit weight of the fill (19 - 9.81)
    'gamma_clay':       18.0,   # kN/m3  saturated unit weight of the clay
    'gamma_w':          9.81,   # kN/m3
    'sigma_eff_min':    1.0,    # kPa    effective-stress floor

    # Loading
    'delta_P': 100.0,   # kPa  uniform surcharge
}

RUN = {
    # MCMC-BCS (Table 3.2)
    'T1':           75,     # vertical DCT modes retained (of 101)
    'T2_MULT':      1.5,    # horizontal truncation T2 = round(n_CPT * T2_MULT), Eq. 3.2
    'NB':           500,    # posterior samples kept
    'NBURN':        100,    # burn-in iterations
    'LAG':          10,     # thinning lag

    # Adaptive loop (Section 3.4)
    'N_INIT':       6,      # equally spaced initial CPTs
    'N_LOOP':       6,      # adaptive CPTs added (loop always runs all of them)
    'COVT':         0.10,   # COV_T, stored only; the loop does not stop on it
    'EXCL_M':       5.0,    # m  exclusion radius around existing CPTs
                            #    (random and maximum_variance)

    # Batch experiment (Section 3.5)
    'N_SEEDS':      20,
    'STRATEGIES':   ['sequential_midpoint', 'integrated_variance',
                     'maximum_variance', 'random'],
}
