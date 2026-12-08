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
| `cptbcs/mcmc.py` | DCT basis and Gibbs sampler (not included, see below) | 2.4, 3.2 |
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
```

The batch results used in the thesis are attached to the
[v1.0 release](https://github.com/tjmollink/cpt-bcs-adaptive-sampling/releases/tag/v1.0)
as five zip files (about 230 MB each). Unzip them in this folder, which gives `results/`
(delta_h = 60 m), `results_dh30/`, `results_dh120/` (Section 4.5), `results_t2fix9/` and
`results_t2fix18/` (Section 5.4). Each folder has one `.npz` file per strategy and site.
Then:

```bash
python scripts/statistics.py   # output/numbers.txt and output/tables/
python scripts/figures.py      # output/figures/
```

To recreate the results, the sampler must be added first (see below). One batch takes
about 7 hours on a laptop:

```bash
python run_batch.py                                    # results/
python run_batch.py --delta-h 30  --out results_dh30
python run_batch.py --delta-h 120 --out results_dh120
python run_batch.py --t2-fixed 9  --out results_t2fix9
python run_batch.py --t2-fixed 18 --out results_t2fix18
```

Each run is seeded from (site, strategy), so results can be reproduced with the same package
versions. An interrupted batch can be restarted; finished runs are skipped.

## MCMC-BCS sampler

The sampler `cptbcs/mcmc.py` is not included in this repository. It is adapted from a BCS
library that is not publicly available. A public implementation of BCS is the ASSD-BCS
software package:
https://sites.google.com/site/yuwangcityu/software-download/bayesian-compressive-samplingsensing-bcs

To run the code, `cptbcs/mcmc.py` must provide two functions:

- `dct_basis(n)`: the (n, n) orthonormal DCT-II basis, one mode per column;
- `mcmc_sample_kron(A1, A2h, Y, nburn, lag, nb)`: posterior samples of the DCT weights with
  shape (T2, T1, nb), using the Kronecker block-diagonal Gibbs sampler described in
  Section 2.4.4 and Appendix B of the thesis.

`scripts/statistics.py` and `scripts/figures.py` only read the stored results and do not
need the sampler.

## References

- Lyu et al. (2023). *Data-Driven Development of Three-Dimensional Subsurface Models from Sparse
  Measurements Using Bayesian Compressive Sampling: A Benchmarking Study*.
  https://doi.org/10.1061/AJRUA6.RUENG-935
- Wang et al. (2025). *Bayesian Compressive Sensing for Site Characterization*. CRC Press.
  https://doi.org/10.1201/9781003381235

## Acknowledgement

The sampler used in the thesis was adapted from BCS code provided by Z. Guan (TU Delft).

## Licence

MIT, see `LICENSE`.
