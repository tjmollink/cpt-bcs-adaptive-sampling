"""
Batch experiment (thesis Section 3.5): every strategy on every seed.

From a terminal:
    python run_batch.py                                   # full thesis batch
    python run_batch.py --seeds 2 --strategies random     # quick test
    python run_batch.py --delta-h 30 --out results_dh30   # other delta_h
    python run_batch.py --t2-fixed 18 --out results_t2fix18   # fixed T2

From Python / a notebook:
    from run_batch import run_batch
    run_batch(seeds=2, strategies=['random'], out='results')

Writes <out>/<strategy>/seed_XXX.npz. Existing files are skipped, so an
interrupted run can simply be restarted.

Reproducibility: NumPy's global generator (used by the MCMC sampler and the
random strategies) is re-seeded from (seed, strategy) before every run, so a
result does not depend on which other strategies or seeds were run.
"""
import argparse
import time
from pathlib import Path

import numpy as np

from config import RUN, SITE
from cptbcs.field import generate_field
from cptbcs.loop import initial_state, run_adaptive, to_record
from cptbcs.strategies import STRATEGIES

# Fixed number per strategy, used to seed its random draws (sorted, so independent of run order):
# {'integrated_variance': 0, 'maximum_variance': 1, 'random': 2, 'sequential_midpoint': 3}
STRATEGY_IDS = {name: i for i, name in enumerate(sorted(STRATEGIES))}


def run_batch(seeds=RUN['N_SEEDS'], strategies=RUN['STRATEGIES'],
              delta_h=SITE['delta_h'], out='results', run=RUN):
    """Run every strategy on seeds 0 to seeds-1 and save one .npz per (strategy, seed)."""
    site = dict(SITE, delta_h=delta_h)
    out = Path(out)
    t0 = time.perf_counter()

    for seed in range(seeds):
        todo = [s for s in strategies
                if not (out / s / f'seed_{seed:03d}.npz').exists()]
        if not todo:
            continue
        print(f'\n=== seed {seed:03d} ===')
        field = generate_field(seed, site)

        np.random.seed([seed, 99])          # initial BCS, shared by all strategies
        init = initial_state(field, run, site)
        print(f'  initial: COV_S={init["state"]["COVM"]:.4f}  RE={init["state"]["RE"]:.4f}')

        for strategy in todo:
            np.random.seed([seed, STRATEGY_IDS[strategy]])
            states, cpts = run_adaptive(strategy, field, init, run, site)
            path = out / strategy / f'seed_{seed:03d}.npz'
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **to_record(strategy, field, init, states, cpts, run, site))

        print(f'  elapsed {(time.perf_counter() - t0) / 60:.1f} min')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seeds', type=int, default=RUN['N_SEEDS'])
    ap.add_argument('--strategies', nargs='+', default=RUN['STRATEGIES'],
                    choices=sorted(STRATEGIES))
    ap.add_argument('--delta-h', type=float, default=SITE['delta_h'])
    ap.add_argument('--out', default='results')
    ap.add_argument('--t2-fixed', type=int, default=None,
                    help='keep the horizontal truncation T2 fixed at this value '
                         '(default: adaptive, T2 = round(1.5 n_CPT))')
    args = ap.parse_args()
    run = dict(RUN, T2_FIXED=args.t2_fixed) if args.t2_fixed else RUN
    run_batch(args.seeds, args.strategies, args.delta_h, args.out, run)


if __name__ == '__main__':
    main()
