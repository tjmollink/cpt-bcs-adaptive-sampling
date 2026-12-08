# Risk-informed adaptive CPT sampling

Code for the MSc thesis *Towards Smarter Ground Investigation: A Risk-Informed CPT Sampling
Framework for Characterising the Spatial Variability of Ground Settlement* (T. J. Mollink,
TU Delft, 2026). The thesis is available in the [TU Delft repository](http://repository.tudelft.nl/).

A 2D field of the normalised cone resistance (ln Qtn) is reconstructed from a few CPTs with
Bayesian compressive sensing (MCMC-BCS). The posterior samples are converted to settlement with
the Robertson (2009) constrained modulus, which gives a settlement distribution at every location.
A placement strategy uses this distribution to choose the next CPT. The framework is tested on
synthetic random fields, where the true settlement is known.

## Contents

| File | Contents | Thesis |
|---|---|---|
| `config.py` | all parameter values | Tables 3.1, 3.2 |
| `cptbcs/field.py` | random field, stresses, CPT extraction | 3.1 |
| `cptbcs/mcmc.py` | DCT basis and Gibbs sampler | 2.4, 3.2 |
| `cptbcs/bcs.py` | BCS reconstruction, truncation $T_2$ | 3.2 |
| `cptbcs/settlement.py` | settlement model, $\mathrm{COV}_S$ | 3.3 |
| `cptbcs/strategies.py` | the four placement strategies | 3.4 |
| `cptbcs/loop.py` | adaptive loop | 3.4 |
| `cptbcs/metrics.py` | RE, CRPS, coverage | 3.5 |
| `run_batch.py` | batch experiment: 20 sites, 4 strategies | 3.5 |
| `scripts/statistics.py` | numbers in Ch. 4 and 5, Tables 4.1, 4.2, 5.1 | 4, 5 |
| `scripts/figures.py` | data figures | 2 to 5 |
| `scripts/workflow_figures.py` | small figures in the workflow diagram | 3.3 |
| `notebooks/walkthrough.ipynb` | one site, step by step | 3 |

In the code, $\mathrm{COV}_S$ is called `covm` / `COVM_bcs`. The strategy names in the report
are: random (`random`), widest gap (`sequential_midpoint`), integrated uncertainty
(`integrated_variance`) and maximum uncertainty (`maximum_variance`).

## Use

```bash
conda env create -f environment.yml
conda activate cpt-bcs

python run_batch.py --seeds 1 --strategies integrated_variance   # test run, about 10 min
```

The batch results are not included, because of their size. To recreate them
(about 7 hours per batch on a laptop):

```bash
python run_batch.py                                    # results/
python run_batch.py --delta-h 30  --out results_dh30   # Section 4.5
python run_batch.py --delta-h 120 --out results_dh120
python run_batch.py --t2-fixed 9  --out results_t2fix9  # Section 5.4
python run_batch.py --t2-fixed 18 --out results_t2fix18
```

Each run is seeded from (site, strategy), so results can be reproduced with the same package
versions. An interrupted batch can be restarted; finished runs are skipped. Then:

```bash
python scripts/statistics.py   # output/numbers.txt and output/tables/
python scripts/figures.py      # output/figures/
```

## Acknowledgement

`cptbcs/mcmc.py` is adapted from the BCS code provided by Z. Guan (TU Delft), which follows
Wang et al. (2025), *Bayesian Compressive Sensing for Site Characterization*, CRC Press.

`cptbcs/mcmc.py` is not yet included in this repository and will be added shortly. Until then,
the code cannot be run.

## Licence

MIT, see `LICENSE`.
