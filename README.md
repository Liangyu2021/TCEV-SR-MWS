# Reproducible code for the revised HESS TCEV study

This repository accompanies the revised manuscript, *A New Proposal for
Optimizing Maximum Hydrological Events Fitting with Flexible TCEV
Distribution*. It contains the final analysis path used in the revision:

1. independent selection of the SR-MWS-H configuration;
2. a computational-budget pretrial;
3. a known-truth TCEV simulation with a configuration frozen before formal
   comparison;
4. refitting and bootstrap intervals for ten observed annual-maximum cases;
5. generation of the manuscript figures.

The final workflow uses quadratic rank weights, a likelihood weight of
`lambda = 0.95`, and the common numerical cap `K = 3000`. The configuration
is selected by `run_hybrid_training_grid.py`; downstream scripts read the
saved configuration file rather than setting `lambda` independently.

## Contents

- `tcev_benchmark_v4/estimators.py`: TCEV CDF, quantile function, simulation,
  Weibull-plot initialization, IML reconstruction, and MOF reconstruction.
- `hybrid_sr_mws.py`: proposed SR-MWS-H objective and constrained optimization.
- `run_hybrid_training_grid.py`: independent configuration-selection experiment.
- `run_budget_sensitivity_pretrial.py`: budget pretrial at K = 500, 1000, and
  3000 using the frozen configuration.
- `run_formal_comparison_frozen.py`: formal known-truth experiment.
- `real_case_bootstrap.py`: observed-case refits and non-parametric bootstrap
  intervals.
- `generate_hess_final_figure_set.py`: production Figures 1–11.
- `data/`: annual maxima for Cases 1–10.
- `config/frozen_configuration_quadratic_lambda095_K3000.txt`: the reported
  configuration selected from the independent training exercise.

## Installation

The scripts were developed with Python 3.8+.

```bash
python -m venv .venv
# Windows
.venv\\Scripts\\activate
pip install -r requirements.txt
```

## Reproduce the analysis

Run the commands from the repository root. The reported analyses use 200
simulation replications, which can require substantial computing time. Use a
smaller value first to check the local installation.

### 1. Independent configuration selection

```bash
python run_hybrid_training_grid.py --repetitions 200 --budget 3000 --workers 8 \
  --out outputs/Hybrid_SR_training_extended_B200_K3000
```

This creates `frozen_configuration.txt`. For the reported run, the selected
configuration is quadratic weighting with `lambda = 0.95`.

For reproducing the formal and observed-case analyses without rerunning the
training grid, use the supplied configuration file in `config/`.

### 2. Budget pretrial

```bash
python run_budget_sensitivity_pretrial.py --repetitions 64 --workers 8 \
  --configuration outputs/Hybrid_SR_training_extended_B200_K3000/frozen_configuration.txt \
  --out outputs/Budget_pretrial_B64
```

### 3. Formal known-truth comparison

```bash
python run_formal_comparison_frozen.py --repetitions 200 --budget 3000 --workers 8 \
  --configuration outputs/Hybrid_SR_training_extended_B200_K3000/frozen_configuration.txt \
  --out outputs/Formal_comparison_B200_K3000_frozen_quadratic_lambda095
```

### 4. Observed cases and bootstrap intervals

```bash
python real_case_bootstrap.py --repetitions 200 --budget 3000 --workers 8 \
  --configuration outputs/Hybrid_SR_training_extended_B200_K3000/frozen_configuration.txt \
  --out outputs/Observed_cases_B200_K3000_quadratic_lambda095
```

## Reproducibility conventions

- TCEV parameters use the order `alpha1, beta1, alpha2, beta2`, where
  `alpha = 1/theta` and `beta = epsilon`.
- Weibull plotting positions are `i/(n+1)`.
- A fit is usable only when the estimator-specific convergence diagnostic is
  met, all four parameters are finite, both component scales are positive,
  and fitted CDF and return-level values are finite.
- Failures remain in the output tables and are included in reported failure
  rates. Return-level accuracy is calculated only for usable fits.
- Observed cases have no known population truth. Their outputs report fitted
  return levels and bootstrap intervals rather than errors against a true
  return level.

## Data

`data/EightCasesRawData.csv` provides Cases 1–6 and 9–10. The two columns in
`data/linearDemo.csv` provide Cases 7–8, Espumoso and Passo Bela Vista.

## Notes on benchmark reconstructions

The code documents transparent, automated reconstructions of the IML and MOF
comparison flows. TCEV-IML uses the published simultaneous fixed-point update
with Weibull-plot initialization and a disclosed monotone-likelihood
safeguard. TCEV-MOF uses a raw-coordinate Rosenbrock likelihood search. These
implementations preserve the stated algorithmic structure but do not claim to
reproduce unavailable historical executables byte for byte.
