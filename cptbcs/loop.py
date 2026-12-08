"""
The risk-informed adaptive CPT loop (thesis Section 3.4, Figure 3.1).

    initial CPTs -> [ BCS -> settlement posterior -> strategy picks next CPT ] x N_LOOP

At every iteration the posterior is compared with the held-out truth.
"""
import json

import numpy as np

from .bcs import horizontal_truncation, run_bcs
from .field import extract_cpts
from .metrics import coverage_90, crps, relative_error
from .settlement import covm, settlement
from .strategies import STRATEGIES


def true_settlement(field, site):
    """S_true(x) [m] from the full synthetic field (Section 3.3.2)."""
    return settlement(field['lnQt'], field['sigma_eff'], site['delta_P'], site['dz'])


def assess(cpts, field, S_true, run, site):
    """
    Reconstruct the field from the current CPTs, propagate to settlement
    and score the result against the truth.
    """
    # Adaptive truncation (Eq. 3.2) unless a fixed T2 is given (sensitivity run, Section 5.4)
    T2 = run.get('T2_FIXED') or horizontal_truncation(len(cpts), run['T2_MULT'])
    lnQt_samples, lnQt_mean, lnQt_std = run_bcs(
        cpts, field['z'], field['x'], run['T1'], T2,
        run['NBURN'], run['LAG'], run['NB'])

    # Monte Carlo propagation: every posterior realisation -> one S(x) profile
    S_samples = settlement(lnQt_samples, field['sigma_eff'], site['delta_P'], site['dz'])
    S_mean, S_std = S_samples.mean(axis=1), S_samples.std(axis=1)

    return {
        'S_samples': S_samples, 'S_mean': S_mean, 'S_std': S_std,
        'lnQt_mean': lnQt_mean, 'lnQt_std': lnQt_std,
        'COVM': covm(S_samples),
        'RE': relative_error(S_mean, S_true),
        'CRPS': crps(S_samples, S_true),
        'coverage_S': coverage_90(S_samples, S_true, axis=1),
        'coverage_lnQt': coverage_90(lnQt_samples, field['lnQt'], axis=2),
    }


def initial_state(field, run, site):
    """N_INIT equally spaced CPTs and their assessment (shared by all strategies)."""
    S_true = true_settlement(field, site)
    x_init = np.linspace(field['x'][0], field['x'][-1], run['N_INIT'])
    cpts = extract_cpts(field, x_init)
    return {'cpts': cpts, 'S_true': S_true,
            'state': assess(cpts, field, S_true, run, site)}


def run_adaptive(strategy, field, init, run, site, verbose=True):
    """
    Run the adaptive loop for one strategy from a shared initial state.

    Returns a list of per-iteration states (iteration 0 = initial CPTs) and
    the list of all CPTs in placement order.
    """
    choose = STRATEGIES[strategy]
    x = field['x']
    cpts = list(init['cpts'])
    states = [init['state']]

    for it in range(run['N_LOOP']):
        j = choose(states[-1]['S_std'], x, [c['x'] for c in cpts], run['EXCL_M'])
        cpts += extract_cpts(field, [x[j]])
        states.append(assess(cpts, field, init['S_true'], run, site))
        if verbose:
            s = states[-1]
            print(f'  [{strategy}] n={len(cpts):2d}  x={x[j]:6.1f} m  '
                  f'COV_S={s["COVM"]:.4f}  RE={s["RE"]:.4f}')
    return states, cpts


def to_record(strategy, field, init, states, cpts, run, site):
    """Flatten a run into arrays for np.savez_compressed (COVM_bcs is COV_S in the report)."""
    n_init = run['N_INIT']
    stack = lambda key, scale=1.0: np.stack([s[key] * scale for s in states], axis=-1)
    p05 = np.stack([np.percentile(s['S_samples'] * 1e3, 5, axis=1) for s in states], -1)
    p95 = np.stack([np.percentile(s['S_samples'] * 1e3, 95, axis=1) for s in states], -1)
    return {
        'strategy_name':  np.array(strategy),
        'seed':           np.array(field['seed']),
        'x_grid':         field['x'],
        'z_grid':         field['z'],
        'lnQt_true':      field['lnQt'],
        'S_true_mm':      init['S_true'] * 1e3,
        'cpt_x_init':     np.array([c['x'] for c in cpts[:n_init]]),
        'cpt_x_adaptive': np.array([c['x'] for c in cpts[n_init:]]),
        'n_cpts':         np.arange(n_init, n_init + len(states)),
        'next_x':         np.array([c['x'] for c in cpts[n_init:]]),  # = cpt_x_adaptive
        # per-iteration scalars
        'COVM_bcs':       np.array([s['COVM'] for s in states]),
        'RE_S':           np.array([s['RE'] for s in states]),
        'CRPS_mean':      np.array([s['CRPS'] for s in states]) * 1e3,      # mm
        'coverage_90':    np.array([s['coverage_S'] for s in states]),
        'coverage_lnQt':  np.array([s['coverage_lnQt'] for s in states]),
        # per-iteration profiles / fields (last axis = iteration)
        'S_mean_all':     stack('S_mean', 1e3),                             # mm
        'S_std_all':      stack('S_std', 1e3),                              # mm
        'S_p05_all':      p05,
        'S_p95_all':      p95,
        'lnQt_mu_all':    stack('lnQt_mean'),
        'lnQt_sd_all':    stack('lnQt_std'),
        'COVT':           np.array(run['COVT']),
        'run_json':       np.array(json.dumps(run)),
        'site_json':      np.array(json.dumps(site)),
    }
