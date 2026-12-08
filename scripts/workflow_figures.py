"""Small figures for the settlement workflow diagram in Section 3.3.

Repeats the initial BCS run (6 CPTs) of one site with the same random stream as
run_batch.py and saves three posterior realisations, their settlement profiles and
the settlement posterior to output/figures/ch3/.

Usage:  python scripts/workflow_figures.py [--seed 1]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import RUN, SITE  # noqa: E402
from cptbcs.bcs import horizontal_truncation, run_bcs  # noqa: E402
from cptbcs.field import extract_cpts, generate_field  # noqa: E402
from cptbcs.settlement import settlement  # noqa: E402

FIG = ROOT / 'output' / 'figures' / 'ch3'
BLUE, DARK, GREY = '#00A6D6', '#2C3E50', '#9A9A9A'


def main(seed):
    FIG.mkdir(parents=True, exist_ok=True)
    field = generate_field(seed, SITE)
    x, z = field['x'], field['z']
    x0 = np.linspace(x[0], x[-1], RUN['N_INIT'])
    cpts = extract_cpts(field, x0)

    np.random.seed([seed, 99])  # same stream as run_batch.py
    T2 = horizontal_truncation(len(cpts), RUN['T2_MULT'])
    lnQt, _, _ = run_bcs(cpts, z, x, RUN['T1'], T2, RUN['NBURN'], RUN['LAG'], RUN['NB'])
    S = settlement(lnQt, field['sigma_eff'], SITE['delta_P'], SITE['dz']) * 1e3          # (n_x, nb) mm
    S_true = settlement(field['lnQt'], field['sigma_eff'], SITE['delta_P'], SITE['dz']) * 1e3

    # compare with the stored batch result, if present
    stored = ROOT / 'results' / 'integrated_variance' / f'seed_{seed:03d}.npz'
    if stored.exists():
        dev = np.max(np.abs(S.mean(axis=1) - np.load(stored)['S_mean_all'][:, 0]))
        print(f'seed {seed}: max difference with stored result {dev:.2e} mm')

    qtn = np.exp(lnQt)
    vmin, vmax = np.percentile(qtn, [1, 99])
    ymax = max(S.max(), S_true.max()) * 1.05

    for k in (1, 2, 500):
        fig, ax = plt.subplots(figsize=(2.35, 0.88), dpi=220)
        ax.pcolormesh(x, z, qtn[:, :, k - 1], cmap='viridis', vmin=vmin, vmax=vmax, shading='auto')
        for c in x0:
            ax.axvline(c, color='white', lw=1.4, ls='--')
        ax.invert_yaxis(); ax.set_axis_off()
        fig.subplots_adjust(0, 0, 1, 1)
        fig.savefig(FIG / f'ch3_posterior-realisation-{k:03d}-field.png')
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(1.92, 0.79), dpi=220)
        ax.plot(x, S_true, color=DARK, lw=1.0, ls='--')
        ax.plot(x, S[:, k - 1], color=BLUE, lw=1.6)
        for c in x0[1:-1]:
            ax.axvline(c, color=GREY, lw=0.5, ls=':')
        ax.set_xlim(x[0], x[-1]); ax.set_ylim(0, ymax)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color('#D0D0D0'); sp.set_linewidth(0.6)
        fig.subplots_adjust(0, 0, 1, 1)
        fig.savefig(FIG / f'ch3_posterior-realisation-{k:03d}-settlement.png')
        plt.close(fig)

    p05, p95 = np.percentile(S, [5, 95], axis=1)
    fig, ax = plt.subplots(figsize=(4.18, 1.33), dpi=200)
    ax.fill_between(x, p05, p95, color=BLUE, alpha=0.25, lw=0)
    ax.plot(x, S.mean(axis=1), color=BLUE, lw=1.4)
    ax.plot(x, S_true, color=DARK, lw=1.0, ls='--')
    for c in x0[1:-1]:
        ax.axvline(c, color=GREY, lw=0.5, ls=':')
    ax.set_xlim(x[0], x[-1]); ax.set_ylim(0, ymax)
    ax.set_xticks(np.arange(0, 251, 50)); ax.set_yticks([])
    ax.tick_params(labelsize=7, length=2)
    for sp in ax.spines.values():
        sp.set_color('#606060'); sp.set_linewidth(0.8)
    fig.tight_layout(pad=0.2)
    fig.savefig(FIG / 'ch3_settlementbcs-workflow.png')
    plt.close(fig)
    print('written to', FIG)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    main(ap.parse_args().seed)
