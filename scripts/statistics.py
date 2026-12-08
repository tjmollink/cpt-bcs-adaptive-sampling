"""Numbers and tables in Chapters 4 and 5 of the thesis.

Reads the batch results in results/ (delta_h = 60 m), results_dh30/, results_dh120/,
results_t2fix9/ and results_t2fix18/, prints all numbers and writes them to output/:
    numbers.txt              all printed numbers
    tables/ch4_dh_summary.tex  Table 4.2
    tables/ch5_fixed_t2.tex    Table 5.1

Sections in numbers.txt:
    A  strategy comparison per delta_h (Sections 4.3 and 4.5)
    B  growing vs fixed T2 (Section 5.4)
    C  COV_S as a stopping signal (Section 5.3)
    D  on-site calibration of the intervals (Section 5.5)
    E  targeting test (Table 4.1)

Usage:  python scripts/statistics.py
"""
import io
import sys
from contextlib import redirect_stdout
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output'
sys.path.insert(0, str(ROOT))
from config import RUN, SITE  # noqa: E402

STRATS = ['sequential_midpoint', 'integrated_variance', 'maximum_variance', 'random']
SHORT = {'sequential_midpoint': 'SM', 'integrated_variance': 'IV', 'maximum_variance': 'MV', 'random': 'RND'}
KEYS = ['COVM_bcs', 'RE_S', 'CRPS_mean', 'coverage_90', 'coverage_lnQt']
Z90 = stats.norm.ppf(0.95)

SETS_DH = {'30 m': 'results_dh30', '60 m': 'results', '120 m': 'results_dh120'}
SETS_T2 = {'growing': 'results', 'fixed 9': 'results_t2fix9', 'fixed 18': 'results_t2fix18'}


def load(folder, profiles=False):
    out = {}
    for s in STRATS:
        runs = [np.load(f) for f in sorted((ROOT / folder / s).glob('seed_*.npz'))]
        d = {k: np.array([r[k] for r in runs]) for k in KEYS}
        if profiles:
            for k in ('lnQt_mu_all', 'lnQt_sd_all', 'lnQt_true', 'S_mean_all', 'S_p05_all', 'S_p95_all',
                      'S_true_mm', 'cpt_x_adaptive', 'x_grid'):
                d[k] = np.array([r[k] for r in runs])
        out[s] = d
    return out


def med(v):
    return float(np.median(v))


def rises(covm):
    """Mean number of COV_S increases per site over the 6 adaptive steps."""
    return float(np.mean(np.sum(np.diff(covm, axis=1) > 0, axis=1)))


def spearman_pooled(sets):
    c = np.concatenate([sets[s]['COVM_bcs'].ravel() for s in STRATS])
    r = np.concatenate([sets[s]['RE_S'].ravel() for s in STRATS])
    return stats.spearmanr(c, r)[0]


def wilcoxon(a, b):
    """a better than b (lower) at how many sites; median relative difference; p."""
    return int(np.sum(a < b)), float(np.median((a - b) / b) * 100), float(stats.wilcoxon(a, b)[1])


def part_a():
    print('=' * 100, '\nA. Horizontal scale of fluctuation (20 sites per delta_h)\n')
    res = {}
    for lab, folder in SETS_DH.items():
        d = load(folder)
        res[lab] = d
        iv, sm = d['integrated_variance'], d['sequential_midpoint']
        print(f'--- delta_h = {lab} ({folder}) ---')
        print(f'  settlement coverage IV  n=6 {med(iv["coverage_90"][:, 0]):.2f}  n=12 {med(iv["coverage_90"][:, -1]):.2f}'
              f'   | soil coverage IV n=6 {med(iv["coverage_lnQt"][:, 0]):.2f}  n=12 {med(iv["coverage_lnQt"][:, -1]):.2f}')
        print('  COV_S median n=6 / n=12: ' + '  '.join(
            f'{SHORT[s]} {med(d[s]["COVM_bcs"][:, 0]):.3f}/{med(d[s]["COVM_bcs"][:, -1]):.3f}' for s in STRATS))
        print('  RE   median n=6 / n=12: ' + '  '.join(
            f'{SHORT[s]} {med(d[s]["RE_S"][:, 0]):.3f}/{med(d[s]["RE_S"][:, -1]):.3f}' for s in STRATS))
        print('  CRPS median n=12 [mm]:  ' + '  '.join(f'{SHORT[s]} {med(d[s]["CRPS_mean"][:, -1]):.1f}' for s in STRATS))
        for k in ('RE_S', 'CRPS_mean'):
            w, rel, p = wilcoxon(iv[k].mean(1), sm[k].mean(1))
            w12, _, p12 = wilcoxon(iv[k][:, -1], sm[k][:, -1])
            print(f'  IV vs SM {k:9} loop-average: IV better at {w}/20, median {rel:+.1f} %, p = {p:.3f}'
                  f'   | at n=12: {w12}/20, p = {p12:.3f}')
        for s in ('integrated_variance', 'maximum_variance', 'sequential_midpoint'):
            w, rel, p = wilcoxon(d[s]['RE_S'].mean(1), d['random']['RE_S'].mean(1))
            print(f'  {SHORT[s]} vs RND RE loop-average: better at {w}/20, median {rel:+.1f} %, p = {p:.4f}')
        w, rel, p = wilcoxon(d['maximum_variance']['RE_S'].mean(1), sm['RE_S'].mean(1))
        print(f'  MV vs SM RE loop-average: MV better at {w}/20, p = {p:.3f}')
        c12 = np.concatenate([d[s]['COVM_bcs'][:, -1] for s in STRATS])
        r12 = np.concatenate([d[s]['RE_S'][:, -1] for s in STRATS])
        print(f'  Spearman COV_S-RE pooled (N = {4 * 20 * 7}): {spearman_pooled(d):.2f}'
              f'   | across sites at n=12: {stats.spearmanr(c12, r12)[0]:.2f}')
        print(f'  COV_S rises per site (IV): {rises(iv["COVM_bcs"]):.1f} of 6\n')
    return res


def part_b():
    print('=' * 100, '\nB. Horizontal truncation: growing T2 = round(1.5 n) vs fixed T2 (delta_h = 60 m)\n')
    print(f'{"basis":10}{"strategy":6}{"rises/site":>11}{"cov S n=12":>11}{"cov lnQt 12":>12}'
          f'{"rho IV":>8}{"RE n=6":>8}{"RE n=12":>8}{"COVS n=6":>9}{"COVS n=12":>10}')
    for lab, folder in SETS_T2.items():
        d = load(folder)
        for s in ('integrated_variance', 'sequential_midpoint'):
            v = d[s]
            rho = stats.spearmanr(v['COVM_bcs'].ravel(), v['RE_S'].ravel())[0]
            print(f'{lab:10}{SHORT[s]:6}{rises(v["COVM_bcs"]):>11.1f}{med(v["coverage_90"][:, -1]):>11.2f}'
                  f'{med(v["coverage_lnQt"][:, -1]):>12.2f}{rho:>8.2f}{med(v["RE_S"][:, 0]):>8.3f}'
                  f'{med(v["RE_S"][:, -1]):>8.3f}{med(v["COVM_bcs"][:, 0]):>9.3f}{med(v["COVM_bcs"][:, -1]):>10.3f}')
        print(f'{"":10}pooled Spearman all strategies: {spearman_pooled(d):.2f}')


def part_c(res):
    print('\n' + '=' * 100, '\nC. COV_S as a stopping signal, per delta_h\n')
    print('C1. Share of runs (4 strategies x 20 sites) in which COV_S >= RE. Ratio = median RE / COV_S.')
    for lab, d in res.items():
        for n_i, n in ((0, 6), (6, 12)):
            c = np.concatenate([d[s]['COVM_bcs'][:, n_i] for s in STRATS])
            r = np.concatenate([d[s]['RE_S'][:, n_i] for s in STRATS])
            per = '  '.join(f'{SHORT[s]} {np.mean(d[s]["COVM_bcs"][:, n_i] >= d[s]["RE_S"][:, n_i]) * 100:3.0f}%' for s in STRATS)
            print(f'  {lab:6} n={n:2d}: all {np.mean(c >= r) * 100:3.0f} %   ({per})   median RE/COV_S = {np.median(r / c):.2f}')
    print('\nC2. Stop at the first n with COV_S <= COV_T (integrated_variance). Share of sites that stop within 12 CPTs,')
    print('    median n at stop, and median RE at stop.')
    for covt in (0.10, 0.05, 0.04):
        for lab, d in res.items():
            c, r = d['integrated_variance']['COVM_bcs'], d['integrated_variance']['RE_S']
            hit = c <= covt
            stop = hit.any(1)
            idx = np.argmax(hit, 1)
            n_stop = 6 + idx[stop]
            re_stop = r[stop, idx[stop]] if stop.any() else np.array([np.nan])
            print(f'  COVT {covt:.2f}  {lab:6}: stop {stop.mean() * 100:3.0f} %   median n {np.median(n_stop) if stop.any() else float("nan"):4.1f}'
                  f'   median RE at stop {np.nanmedian(re_stop):.3f}   RE > COVT at stop: {np.mean(re_stop > covt) * 100:3.0f} %')


def part_d():
    print('\n' + '=' * 100, '\nD. On-site (prequential) calibration of the intervals\n')
    print('Each new CPT is compared with the prediction made before it was drilled: z = (true - mean) / sd at every')
    print('depth (soil) and at its x (settlement, sd from the 5-95 % width). Factor f = RMS of z over all new CPTs')
    print('so far. Intervals at n = 12 are widened by the f learned from the 6 adaptive CPTs; coverage of the')
    print('widened 90 % interval (Gaussian, mean +/- 1.645 f sd). Median over sites.\n')
    for lab, folder in SETS_DH.items():
        d = load(folder, profiles=True)
        line = []
        for s in ('integrated_variance', 'sequential_midpoint', 'maximum_variance', 'random'):
            v = d[s]
            x = v['x_grid'][0]
            f_soil, f_set, cs0, cs1, cS0, cS1, cSs = [], [], [], [], [], [], []
            for i in range(v['RE_S'].shape[0]):
                zs, zS = [], []
                for t, xc in enumerate(v['cpt_x_adaptive'][i]):
                    j = int(np.argmin(np.abs(x - xc)))
                    mu, sd = v['lnQt_mu_all'][i][:, j, t], v['lnQt_sd_all'][i][:, j, t]
                    zs.append((v['lnQt_true'][i][:, j] - mu) / sd)
                    sdS = (v['S_p95_all'][i][j, t] - v['S_p05_all'][i][j, t]) / (2 * Z90)
                    zS.append((v['S_true_mm'][i][j] - v['S_mean_all'][i][j, t]) / sdS)
                fs = np.sqrt(np.mean(np.concatenate(zs) ** 2))
                fS = np.sqrt(np.mean(np.array(zS) ** 2))
                f_soil.append(fs); f_set.append(fS)
                mu, sd, tr = v['lnQt_mu_all'][i][:, :, -1], v['lnQt_sd_all'][i][:, :, -1], v['lnQt_true'][i]
                cs0.append(np.mean(np.abs(tr - mu) <= Z90 * sd))
                cs1.append(np.mean(np.abs(tr - mu) <= Z90 * fs * sd))
                Sm, St = v['S_mean_all'][i][:, -1], v['S_true_mm'][i]
                sdS = (v['S_p95_all'][i][:, -1] - v['S_p05_all'][i][:, -1]) / (2 * Z90)
                cS0.append(np.mean(np.abs(St - Sm) <= Z90 * sdS))
                cS1.append(np.mean(np.abs(St - Sm) <= Z90 * fS * sdS))
                # soil factor applied to the settlement interval, widened about the mean
                lo, hi = v['S_p05_all'][i][:, -1], v['S_p95_all'][i][:, -1]
                cSs.append(np.mean((St >= Sm - fs * (Sm - lo)) & (St <= Sm + fs * (hi - Sm))))
            line.append(f'  {lab:6} {SHORT[s]:4} f_soil {med(f_soil):.2f}  f_settl {med(f_set):.2f}   '
                        f'soil cov {med(cs0):.2f} -> {med(cs1):.2f}   settl cov {med(cS0):.2f} -> {med(cS1):.2f}'
                        f' (own f)  -> {med(cSs):.2f} (soil f on MC interval)')
        print('\n'.join(line))


def part_e():
    print('\n' + '=' * 100, '\nE. Targeting test (Table 4.1, delta_h = 60 m)\n')
    print('Percentile rank of the true settlement error at each chosen location among all candidate')
    print('locations, averaged per site; paired Wilcoxon test between strategies.\n')
    rank = {}
    for s in STRATS:
        runs = [np.load(f) for f in sorted((ROOT / 'results' / s).glob('seed_*.npz'))]
        ranks = []
        for r in runs:
            x, init, adapt = r['x_grid'], r['cpt_x_init'], r['cpt_x_adaptive']
            site_ranks = []
            for step, chosen in enumerate(adapt):
                existing = np.concatenate([init, adapt[:step]])
                valid = np.min(np.abs(x[:, None] - existing[None, :]), axis=1) > RUN['EXCL_M']
                err = np.abs(r['S_mean_all'][:, step] - r['S_true_mm'])
                site_ranks.append(100 * np.mean(err[valid] <= err[np.argmin(np.abs(x - chosen))]))
            ranks.append(np.mean(site_ranks))
        rank[s] = np.array(ranks)
    print(f'{"A":<22}{"B":<22}{"mean diff":>10}{"W":>6}{"p":>8}')
    for a, b in combinations(STRATS, 2):
        w, p = stats.wilcoxon(rank[a] - rank[b])
        print(f'{a:<22}{b:<22}{np.mean(rank[a] - rank[b]):>+10.1f}{w:>6.0f}{p:>8.3f}')


def p_fmt(p):
    return f'{p:.3f}' if p >= 0.001 else '$<$0.001'


def table_dh():
    """Table 4.2: summary per delta_h."""
    spacing = SITE['x_max'] / (RUN['N_INIT'] - 1)
    rows = []
    for lab, folder in SETS_DH.items():
        dh = int(lab.split()[0])
        d = load(folder)
        iv, sm = d['integrated_variance']['RE_S'], d['sequential_midpoint']['RE_S']
        wins, p = int(np.sum(iv.mean(1) < sm.mean(1))), stats.wilcoxon(iv.mean(1), sm.mean(1))[1]
        wins12 = int(np.sum(iv[:, -1] < sm[:, -1]))
        cov = d['integrated_variance']['coverage_90']
        rows.append(f'        {dh} & {dh / spacing:.1f} & {med(cov[:, 0]) * 100:.0f} & {med(cov[:, -1]) * 100:.0f} & '
                    f'{wins}/20 & {p_fmt(p)} & {wins12}/20 & {spearman_pooled(d):.2f} ' + r'\\')
    head = [r'    \begin{tabular}{rrrrrrrr}',
            r'        \toprule',
            r'        & & \multicolumn{2}{c}{Settlement} & \multicolumn{3}{c}{\stratintegrated{} better} & \\',
            r'        & & \multicolumn{2}{c}{coverage [\%]} & \multicolumn{3}{c}{than \stratwidest{}} & \\',
            r'        \cmidrule(lr){3-4} \cmidrule(lr){5-7}',
            r'        $\delta_h$ [m] & $\delta_h / \Delta x_\text{CPT}$ & $n_\text{CPT} = 6$ & $n_\text{CPT} = 12$ & loop avg. & $p$ & $n_\text{CPT} = 12$'
            r' & $\rho(\mathrm{COV}_S, \mathrm{RE})$ \\',
            r'        \midrule']
    tail = [r'        \bottomrule', r'    \end{tabular}']
    return '\n'.join(head + rows + tail) + '\n'


def table_t2():
    """Table 5.1: growing vs fixed T2 (integrated_variance)."""
    rows = []
    for title, folder in zip(['Growing ($1.5\\,n$)', 'Fixed 9', 'Fixed 18'], SETS_T2.values()):
        v = load(folder)['integrated_variance']
        rho = stats.spearmanr(v['COVM_bcs'].ravel(), v['RE_S'].ravel())[0]
        rows.append(f'        {title} & {rises(v["COVM_bcs"]):.1f} & {med(v["coverage_90"][:, -1]) * 100:.0f} & {rho:.2f} & '
                    f'{med(v["RE_S"][:, 0]):.3f} $\\to$ {med(v["RE_S"][:, -1]):.3f} \\\\')
    return ('    \\begin{tabular}{lcccc}\n        \\toprule\n'
            '        $T_2$ & $\\mathrm{COV}_S$ rises & Coverage $S$ at & $\\rho(\\mathrm{COV}_S, \\mathrm{RE})$ & RE \\\\\n'
            '        & per site (of 6) & $n_\\text{CPT} = 12$ [\\%] & & $n_\\text{CPT} = 6 \\to 12$ \\\\\n'
            '        \\midrule\n' + '\n'.join(rows) + '\n        \\bottomrule\n    \\end{tabular}\n')


def main():
    buf = io.StringIO()
    with redirect_stdout(buf):
        res = part_a()
        part_b()
        part_c(res)
        part_d()
        part_e()
    text = buf.getvalue()
    sys.stdout.write(text)
    (OUT / 'tables').mkdir(parents=True, exist_ok=True)
    (OUT / 'numbers.txt').write_text(text, encoding='utf-8')
    (OUT / 'tables' / 'ch4_dh_summary.tex').write_text(table_dh(), encoding='utf-8')
    (OUT / 'tables' / 'ch5_fixed_t2.tex').write_text(table_t2(), encoding='utf-8')
    print('written to', OUT)


if __name__ == '__main__':
    main()
