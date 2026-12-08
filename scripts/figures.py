"""All data figures in the thesis report (Chapters 2 to 5).

Reads the batch results in results/, results_dh30/, results_dh120/, results_t2fix9/
and results_t2fix18/ and writes the figures to output/figures/ (or to OUTDIR).
Figures are drawn at the text width of the report (5.51 in).

Usage:  python scripts/figures.py [OUTDIR]
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from scipy import stats
from scipy.fft import dctn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import RUN, SITE  # noqa: E402
from cptbcs.field import effective_stress, generate_field, qt_from_lnQt  # noqa: E402
from cptbcs.settlement import constrained_modulus  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'output' / 'figures'
for sub in ('ch3', 'ch4', 'ch5'):
    (OUT / sub).mkdir(parents=True, exist_ok=True)

# Style
W = 5.51
STRATS = ['random', 'sequential_midpoint', 'integrated_variance', 'maximum_variance']
NAME = {'random': 'random', 'sequential_midpoint': 'widest gap',
        'integrated_variance': 'integrated uncertainty', 'maximum_variance': 'maximum uncertainty'}
COL = {'random': '#6F1D77', 'sequential_midpoint': '#0076C2',
       'integrated_variance': '#00B8C8', 'maximum_variance': '#0C2340'}
REF = 'integrated_variance'
BLUE, TRUTH, GREY, ACCENT, RED = '#0076C2', 'black', '#8C8C8C', '#E74C3C', '#C0392B'
plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'lines.linewidth': 1.4,
                     'axes.grid': True, 'grid.alpha': 0.3, 'grid.linewidth': 0.5,
                     'savefig.dpi': 300, 'figure.constrained_layout.use': True})
NLAB = 'Number of CPTs $n_\\mathrm{CPT}$'


def save(fig, rel):
    fig.savefig(OUT / rel, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print('wrote', rel)


def legend_below(fig, handles, labels=None, ncol=4):
    if labels is None:
        labels = [h.get_label() for h in handles]
    fig.legend(handles, labels, loc='outside lower center', ncol=ncol, frameon=False)


def load(folder, keys):
    out = {}
    for s in STRATS:
        runs = [np.load(f) for f in sorted((ROOT / folder / s).glob('seed_*.npz'))]
        out[s] = {k: np.array([r[k] for r in runs]) for k in keys}
    return out


def median_iqr(ax, n, v, color, label=None):
    ax.plot(n, np.median(v, 0), color=color, label=label)
    ax.fill_between(n, *np.percentile(v, [25, 75], 0), color=color, alpha=0.15, lw=0)


def strategy_handles():
    return [Line2D([0], [0], color=COL[s], label=NAME[s]) for s in STRATS]


# Data
KEYS = ['COVM_bcs', 'RE_S', 'CRPS_mean', 'coverage_90', 'coverage_lnQt', 'seed']
B = load('results', KEYS)
N = np.arange(RUN['N_INIT'], RUN['N_INIT'] + RUN['N_LOOP'] + 1)
re_final = B[REF]['RE_S'][:, -1]
i_rep = int(np.argmin(np.abs(re_final - np.median(re_final))))
SEED = int(B[REF]['seed'][i_rep])
feat = dict(np.load(ROOT / 'results' / REF / f'seed_{SEED:03d}.npz'))
x, z = feat['x_grid'], feat['z_grid']
cpt0 = feat['cpt_x_init']
S_true = feat['S_true_mm']
print('representative site: seed', SEED)


def existing(it):
    return np.sort(np.concatenate([cpt0, feat['cpt_x_adaptive'][:it]]))


def selected_gap(S_std, ex):
    b = np.unique(np.concatenate([[x[0]], ex, [x[-1]]]))
    integ = [np.trapezoid(S_std[(x > lo) & (x < hi)], x[(x > lo) & (x < hi)]) for lo, hi in zip(b[:-1], b[1:])]
    k = int(np.argmax(integ))
    return b[k], b[k + 1]


def field(ax, data, cmap, label, cpts, fig, **kw):
    pcm = ax.pcolormesh(x, z, data, cmap=cmap, shading='auto', rasterized=True, **kw)
    for c in cpts:
        ax.axvline(c, color='white' if cmap == 'viridis' else '#404040', lw=1.0, ls='--')
    ax.invert_yaxis()
    ax.set_xlabel('$x$ [m]')
    ax.set_ylabel('Depth $z$ [m]')
    ax.grid(False)
    fig.colorbar(pcm, ax=ax, label=label, pad=0.01)


def settlement_panel(ax, it, color=BLUE):
    ax.fill_between(x, feat['S_p05_all'][:, it], feat['S_p95_all'][:, it], color=color, alpha=0.25, lw=0)
    ax.plot(x, feat['S_mean_all'][:, it], color=color)
    ax.plot(x, S_true, color=TRUTH, lw=1.0, ls='--')
    for c in existing(it):
        ax.axvline(c, color=GREY, lw=0.6, ls=':')
    ax.set_ylim(bottom=0)


SET_HANDLES = [mpatches.Patch(color=BLUE, alpha=0.25, label='90 % prediction interval'),
               Line2D([0], [0], color=BLUE, label='Posterior mean $\\bar{S}$'),
               Line2D([0], [0], color=TRUTH, lw=1.0, ls='--', label='True settlement $S_\\mathrm{true}$'),
               Line2D([0], [0], color=GREY, lw=0.6, ls=':', label='CPT')]

# Chapter 3
fig, ax = plt.subplots(figsize=(W, 2.0))
field(ax, np.exp(feat['lnQt_true']), 'viridis', '$Q_{tn}$ [-]', cpt0, fig)
save(fig, 'ch3/ch3_qt-heatmap.png')

qt = qt_from_lnQt(feat['lnQt_true'], z, SITE) / 1000
fig, axes = plt.subplots(1, 6, figsize=(W, 2.6), sharey=True)
for ax, c in zip(axes, cpt0):
    j = int(np.argmin(np.abs(x - c)))
    ax.plot(qt[:, j], z, color=BLUE, lw=0.9)
    ax.set_title(f'$x$ = {x[j]:.0f} m', fontsize=8)
    ax.set_xlabel('$q_t$ [MPa]')
axes[0].invert_yaxis()
axes[0].set_ylabel('Depth $z$ [m]')
save(fig, 'ch3/ch3_cpt-samples.png')

Wd = dctn(feat['lnQt_true'] - feat['lnQt_true'].mean(), norm='ortho')
T2 = round(RUN['N_INIT'] * RUN['T2_MULT'])
energy = np.sum(Wd ** 2, axis=0) / np.sum(Wd ** 2)
eta = np.sum(Wd[:RUN['T1'], :T2] ** 2) / np.sum(Wd ** 2)
fig, ax = plt.subplots(figsize=(W, 2.2))
ax.bar(np.arange(T2), energy[:T2], color=BLUE, label=f'Retained ($T_2$ = {T2}, $\\eta$ = {eta * 100:.1f} %)')
ax.bar(np.arange(T2, 40), energy[T2:40], color=GREY, alpha=0.6, label='Discarded')
ax.axvline(T2 - 0.5, color=RED, lw=1.0, ls='--')
ax.set_xlabel('Horizontal DCT mode index'); ax.set_ylabel('Relative energy [-]')
ax.grid(True, axis='y'); ax.grid(False, axis='x')
legend_below(fig, *ax.get_legend_handles_labels(), ncol=2)
save(fig, 'ch3/ch3_dctenergy.png')
print(f'  eta = {eta:.4f}')

fig, ax = plt.subplots(figsize=(W, 2.0))
field(ax, np.exp(feat['lnQt_mu_all'][:, :, 0]), 'viridis', 'Posterior mean $Q_{tn}$ [-]', cpt0, fig)
save(fig, 'ch3/ch3_posterior-mean.png')
fig, ax = plt.subplots(figsize=(W, 2.0))
field(ax, feat['lnQt_sd_all'][:, :, 0], 'Reds', 'Posterior std. of $\\ln Q_{tn}$ [-]', cpt0, fig)
save(fig, 'ch3/ch3_posterior-std.png')

# 1/M field and true settlement with a shared x-axis; the colorbar gets its own column
M_true = constrained_modulus(feat['lnQt_true'], effective_stress(z, SITE))
fig = plt.figure(figsize=(W, 3.6))
gs = fig.add_gridspec(2, 2, width_ratios=[1, 0.025], height_ratios=[1.15, 1])
ax_f = fig.add_subplot(gs[0, 0])
ax_s = fig.add_subplot(gs[1, 0], sharex=ax_f)
cax = fig.add_subplot(gs[0, 1])
fig.add_subplot(gs[1, 1]).axis('off')
pcm = ax_f.pcolormesh(x, z, 1.0 / M_true, cmap='Reds', shading='auto', rasterized=True)
ax_f.invert_yaxis()
ax_f.set_ylabel('Depth $z$ [m]')
ax_f.grid(False)
ax_f.tick_params(labelbottom=False)
fig.colorbar(pcm, cax=cax, label='$1/M$ [kPa$^{-1}$]')
ax_s.plot(x, S_true, color=TRUTH, lw=1.2)
ax_s.set_xlim(x[0], x[-1])
ax_s.set_ylim(bottom=0)
ax_s.set_xlabel('$x$ [m]'); ax_s.set_ylabel('$S_\\mathrm{true}$ [mm]')
for a in (ax_f, ax_s):
    for c in cpt0:
        a.axvline(c, color='#404040', lw=0.8, ls='--')
fig.align_ylabels([ax_f, ax_s])
save(fig, 'ch3/ch3_true-settlement.png')

fig, ax = plt.subplots(figsize=(W, 2.2))
settlement_panel(ax, 0)
ax.set_xlabel('$x$ [m]'); ax.set_ylabel('Settlement $S$ [mm]')
legend_below(fig, SET_HANDLES)
save(fig, 'ch3/ch3_settlementbcs.png')

S_std0 = feat['S_std_all'][:, 0]
lo, hi = selected_gap(S_std0, cpt0)
nxt = feat['cpt_x_adaptive'][0]
fig, axes = plt.subplots(2, 1, figsize=(W, 3.6), sharex=True)
axes[0].plot(x, S_std0, color=BLUE)
axes[0].axvspan(lo, hi, color=ACCENT, alpha=0.20, lw=0)
axes[0].axvline(nxt, color=ACCENT, lw=1.5, ls='--')
for c in cpt0:
    axes[0].axvline(c, color=GREY, lw=0.6, ls=':')
axes[0].set_ylabel('$\\sigma_S$ [mm]'); axes[0].set_ylim(bottom=0)
settlement_panel(axes[1], 0)
axes[1].axvline(nxt, color=ACCENT, lw=1.5, ls='--')
axes[1].set_xlabel('$x$ [m]'); axes[1].set_ylabel('Settlement $S$ [mm]')
legend_below(fig, [mpatches.Patch(color=ACCENT, alpha=0.20, label='Selected gap'),
                   Line2D([0], [0], color=ACCENT, lw=1.5, ls='--', label='Next CPT'),
                   Line2D([0], [0], color=BLUE, label='$\\sigma_S$ / posterior mean $\\bar{S}$')] + SET_HANDLES[::2]
             + [SET_HANDLES[3]], ncol=3)
save(fig, 'ch3/ch3_adaptive-loop.png')

# Chapter 4
fig, axes = plt.subplots(3, 2, figsize=(W, 4.6), sharex=True, sharey='col')
for row, it in enumerate([0, 1, 2]):
    S_std = feat['S_std_all'][:, it]
    lo, hi = selected_gap(S_std, existing(it))
    nxt = feat['cpt_x_adaptive'][it]
    ax = axes[row, 0]
    ax.plot(x, S_std, color=BLUE)
    ax.axvspan(lo, hi, color=ACCENT, alpha=0.20, lw=0)
    ax.axvline(nxt, color=ACCENT, lw=1.2, ls='--')
    for c in existing(it):
        ax.axvline(c, color=GREY, lw=0.6, ls=':')
    ax.set_ylabel('$\\sigma_S$ [mm]'); ax.set_ylim(bottom=0)
    ax.set_title(f'$n_\\mathrm{{CPT}}$ = {N[it]}', loc='left', pad=5)
    settlement_panel(axes[row, 1], it)
    axes[row, 1].axvline(nxt, color=ACCENT, lw=1.2, ls='--')
    axes[row, 1].set_ylabel('$S$ [mm]')
for ax in axes[-1]:
    ax.set_xlabel('$x$ [m]')
legend_below(fig, [mpatches.Patch(color=ACCENT, alpha=0.20, label='Selected gap'),
                   Line2D([0], [0], color=ACCENT, lw=1.2, ls='--', label='Next CPT')] + SET_HANDLES, ncol=3)
save(fig, 'ch4/ch4_af_steps.png')

fig, axes = plt.subplots(2, 1, figsize=(W, 3.6), sharex=True)
for s in STRATS:
    i = int(np.where(B[s]['seed'] == SEED)[0][0])
    axes[0].plot(N, B[s]['COVM_bcs'][i], color=COL[s])
    axes[1].plot(N, B[s]['RE_S'][i], color=COL[s])
axes[0].set_ylabel('$\\mathrm{COV}_S$ [-]'); axes[1].set_ylabel('RE [-]'); axes[1].set_xlabel(NLAB)
legend_below(fig, strategy_handles())
save(fig, 'ch4/ch4_covmre.png')

fig, ax = plt.subplots(figsize=(W, 2.2))
median_iqr(ax, N, B[REF]['coverage_90'], BLUE, 'Settlement $S$')
median_iqr(ax, N, B[REF]['coverage_lnQt'], ACCENT, 'Soil field $\\ln Q_{tn}$')
ax.axhline(0.90, color=TRUTH, lw=0.8, ls='--', label='Target 0.90')
ax.set_xlabel(NLAB); ax.set_ylabel('Coverage [-]'); ax.set_ylim(0, 1.0)
legend_below(fig, *ax.get_legend_handles_labels(), ncol=3)
save(fig, 'ch4/ch4_coverage_comparison.png')

fig, ax = plt.subplots(figsize=(W, 2.2))
for traj in B[REF]['COVM_bcs']:
    ax.plot(N, traj, color=COL[REF], lw=0.7, alpha=0.5)
ax.plot(N, np.median(B[REF]['COVM_bcs'], 0), color=COL['maximum_variance'], lw=1.6)
ax.set_xlabel(NLAB); ax.set_ylabel('$\\mathrm{COV}_S$ [-]')
legend_below(fig, [Line2D([0], [0], color=COL[REF], lw=0.7, alpha=0.5, label='One site'),
                   Line2D([0], [0], color=COL['maximum_variance'], lw=1.6, label='Median of 20 sites')], ncol=2)
save(fig, 'ch4/ch4_covm_per_seed.png')

fig, axes = plt.subplots(2, 1, figsize=(W, 3.6), sharex=True)
for s in STRATS:
    median_iqr(axes[0], N, B[s]['COVM_bcs'], COL[s])
    median_iqr(axes[1], N, B[s]['RE_S'], COL[s])
axes[0].set_ylabel('$\\mathrm{COV}_S$ [-]'); axes[1].set_ylabel('RE [-]'); axes[1].set_xlabel(NLAB)
legend_below(fig, strategy_handles())
save(fig, 'ch4/ch4_aggregate.png')

for key, ylab, fname in [('coverage_90', 'Coverage [-]', 'ch4_aggregate_coverage.png'),
                         ('CRPS_mean', 'CRPS [mm]', 'ch4_aggregate_crps.png')]:
    fig, ax = plt.subplots(figsize=(W, 2.2))
    for s in STRATS:
        median_iqr(ax, N, B[s][key], COL[s])
    hs = strategy_handles()
    if key == 'coverage_90':
        ax.axhline(0.90, color=TRUTH, lw=0.8, ls='--')
        ax.set_ylim(0, 1.0)
        hs.append(Line2D([0], [0], color=TRUTH, lw=0.8, ls='--', label='Target 0.90'))
    ax.set_xlabel(NLAB); ax.set_ylabel(ylab)
    legend_below(fig, hs, ncol=3 if key == 'coverage_90' else 4)
    save(fig, f'ch4/{fname}')

fig, ax = plt.subplots(figsize=(W, 2.6))
for s in STRATS:
    ax.scatter(B[s]['COVM_bcs'].ravel(), B[s]['RE_S'].ravel(), color=COL[s], s=8, alpha=0.45, lw=0)
ax.set_xlabel('$\\mathrm{COV}_S$ [-]'); ax.set_ylabel('RE [-]')
legend_below(fig, [Line2D([0], [0], marker='o', ls='', color=COL[s], label=NAME[s]) for s in STRATS])
save(fig, 'ch4/ch4_covm_re_scatter.png')
rho = stats.spearmanr(np.concatenate([B[s]['COVM_bcs'].ravel() for s in STRATS]),
                      np.concatenate([B[s]['RE_S'].ravel() for s in STRATS]))[0]
print(f'  Spearman rho = {rho:.2f}')

DH = {30: 'results_dh30', 60: 'results', 120: 'results_dh120'}
spacing = SITE['x_max'] / (RUN['N_INIT'] - 1)
fig, axes = plt.subplots(3, 1, figsize=(W, 5.0), sharex=True)
fig.get_layout_engine().set(h_pad=0.08)
for ax, dh in zip(axes, DH):
    f = generate_field(SEED, {**SITE, 'delta_h': float(dh)})
    pcm = ax.pcolormesh(f['x'], f['z'], np.exp(f['lnQt']), cmap='viridis', vmin=3, vmax=8,
                        shading='auto', rasterized=True)
    for c in cpt0:
        ax.axvline(c, color='white', lw=1.0, ls='--')
    ax.invert_yaxis(); ax.grid(False); ax.set_ylabel('$z$ [m]')
    ax.set_title(f'(' + 'abc'[list(DH).index(dh)] + f') $\\delta_h$ = {dh} m '
                 f'($\\delta_h / \\Delta x_\\mathrm{{CPT}}$ = {dh / spacing:.1f})', loc='left', pad=5)
axes[-1].set_xlabel('$x$ [m]')
fig.colorbar(pcm, ax=axes, label='$Q_{tn}$ [-]', pad=0.01, shrink=0.8)
save(fig, 'ch4/ch4_dh_fields.png')

fig, axes = plt.subplots(1, 3, figsize=(W, 2.5), sharey=True)
for k, (ax, (dh, folder)) in enumerate(zip(axes, DH.items())):
    re = load(folder, ['RE_S'])
    for s in STRATS:
        median_iqr(ax, N, re[s]['RE_S'], COL[s])
    ax.set_title(f'({"abc"[k]}) $\\delta_h$ = {dh} m', loc='left', pad=5)
    ax.set_xticks(N[::2])
axes[0].set_ylabel('RE [-]'); axes[1].set_xlabel(NLAB)
legend_below(fig, strategy_handles())
save(fig, 'ch4/ch4_dh_re.png')

# Chapter 5
T2SETS = [('(a) Growing $T_2$', 'results'), ('(b) Fixed $T_2 = 9$', 'results_t2fix9'),
          ('(c) Fixed $T_2 = 18$', 'results_t2fix18')]
fig, axes = plt.subplots(1, 3, figsize=(W, 2.6), sharey=True)
for ax, (title, folder) in zip(axes, T2SETS):
    covm = load(folder, ['COVM_bcs'])[REF]['COVM_bcs']
    for traj in covm:
        ax.plot(N, traj, color=COL[REF], lw=0.6, alpha=0.5)
    ax.plot(N, np.median(covm, 0), color=COL['maximum_variance'], lw=1.6)
    ax.set_title(title, loc='left', pad=5)
    ax.set_xticks(N[::2])
axes[0].set_ylabel('$\\mathrm{COV}_S$ [-]'); axes[1].set_xlabel(NLAB)
legend_below(fig, [Line2D([0], [0], color=COL[REF], lw=0.6, alpha=0.5, label='One site'),
                   Line2D([0], [0], color=COL['maximum_variance'], lw=1.6, label='Median of 20 sites')], ncol=2)
save(fig, 'ch5/ch5_fixed_t2.png')

# Chapter 2 illustrations
# A signal as a sum of cosine components
xs = np.linspace(0, 1, 400)
comps = [(1, 1.0, 0.0), (2, 0.5, 0.0), (3, 0.5, 0.0)]          # (frequency index, amplitude, phase)
waves = [a * np.cos(np.pi * (2 * k - 1) * xs + p) for k, a, p in comps]
fig = plt.figure(figsize=(4.4, 4.0))
ax = fig.add_subplot(projection='3d')
ax.plot(xs, np.zeros_like(xs), sum(waves), color=BLUE, lw=2.2)
for (k, _, _), w in zip(comps, waves):
    ax.plot(xs, np.full_like(xs, k), w, color='black', lw=1.2)
ax.set_xlabel('Spatial domain', fontsize=10, labelpad=6)
ax.set_ylabel('Frequency domain', fontsize=10, labelpad=6)
ax.set_xlim(0, 1); ax.set_ylim(0, 3.2); ax.set_zlim(-2, 2)
ax.set_yticks([1, 2, 3]); ax.tick_params(labelsize=9)
ax.view_init(elev=22, azim=-60)
fig.savefig(OUT / 'ch1_fourier.png', bbox_inches='tight', pad_inches=0.15)
plt.close(fig)
print('wrote ch1_fourier.png')

# A skewed distribution and its Gaussian fit: exceedance of y = 8
mean, sd, thr = 3.1, 2.6, 8.0
s_ln = np.sqrt(np.log(1 + (sd / mean) ** 2)); mu_ln = np.log(mean) - s_ln ** 2 / 2
true = stats.lognorm(s_ln, scale=np.exp(mu_ln)); gauss = stats.norm(mean, sd)
fig, axes = plt.subplots(1, 2, figsize=(W, 2.5))
for ax, (lo_, hi_), lab in zip(axes, [(0.3, 13.7), (6.0, 13.7)], ['(a) Full distribution', '(b) Tail region']):
    y = np.linspace(lo_, hi_, 500); yt = y[y >= thr]
    ax.plot(y, true.pdf(y), color=RED, lw=1.8)
    ax.plot(y, gauss.pdf(y), color=BLUE, lw=1.6, ls='--')
    ax.fill_between(yt, true.pdf(yt), color=RED, alpha=0.35, lw=0)
    ax.fill_between(yt, gauss.pdf(yt), color=BLUE, alpha=0.25, lw=0)
    ax.axvline(thr, color='black', lw=0.9, ls=':')
    ax.set_title(lab, loc='left', pad=5); ax.set_xlabel('Performance quantity $y$')
    ax.set_ylim(bottom=0)
axes[0].set_ylabel('Probability density')
legend_below(fig, [Line2D([0], [0], color=RED, lw=1.8, label='True output distribution'),
                   Line2D([0], [0], color=BLUE, lw=1.6, ls='--', label='Gaussian fit'),
                   mpatches.Patch(color=RED, alpha=0.35, label='True exceedance probability'),
                   mpatches.Patch(color=BLUE, alpha=0.25, label='Gaussian exceedance probability')], ncol=2)
save(fig, 'ch2_nongaussian.png')
print(f'  P(y > 8): true {true.sf(thr):.4f}, Gaussian {gauss.sf(thr):.4f}')
