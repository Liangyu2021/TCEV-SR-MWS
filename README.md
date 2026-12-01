# Reproducible code for the revised HESS TCEV study

This repository contains the code used for the revised manuscript, *A New
Proposal for Optimizing Maximum Hydrological Events Fitting with Flexible TCEV
Distribution*.  It implements the following final workflow:

1. transparent, reference-flow reconstructions of TCEV-IML and TCEV-MOF;
2. the proposed SR-MWS-H estimator, which combines a weighted empirical-CDF
   loss with a standardized likelihood term;
3. independent SR-MWS-H configuration training;
4. a method-independent, known-truth TCEV simulation experiment;
5. refitting and non-parametric bootstrap uncertainty intervals for ten
   observed annual-maximum cases; and
6. generation of the journal figures.

The repository is deliberately limited to the final revision workflow. It
does not contain preliminary sensitivity checks, superseded scoring rules, or
methods that were not retained in the revised manuscript.

## Important implementation note

`TCEV-IML` follows the published fixed-point update equations and uses a
reproducible Weibull-position initialization. `TCEV-MOF` follows a transparent
raw-coordinate Rosenbrock likelihood-minimization reconstruction. The source
of the historical TCEVROS implementation was not publicly available; this
code therefore documents a reconstruction, not a byte-for-byte copy of the
historical executable.

## Repository layout

- `data/`: annual-maximum inputs used by the revised manuscript.
- `tcev_benchmark_v4/estimators.py`: TCEV distribution and IML/MOF routines.
- `hybrid_sr_mws.py`: SR-MWS-H objective and optimizer.
- `tcev_revision_simulation.py`: common-budget base-method simulation.
- `run_hybrid_training_grid.py`: independent configuration selection.
- `run_hybrid_test.py`: frozen-configuration SR-MWS-H formal simulation.
- `real_case_bootstrap.py`: observed-case refits and bootstrap intervals.
- `make_hess_revision_figures.py`: production of Figures 1–11.
- `outputs/`: created during execution and ignored by Git.

## Environment

The scripts were developed in Python 3.8+ and use NumPy, SciPy, pandas and
Matplotlib.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
```

## Reproduce the final analysis

The formal calculations use 200 repetitions and a maximum of 500 objective or
residual evaluations per method. Use fewer repetitions (for example `--B 2`
or `--repetitions 2`) first to verify the installation.

### 1. Independent SR-MWS-H configuration training

```bash
python run_hybrid_training_grid.py --repetitions 200 --budget 500 --workers 8 \
  --out outputs/Revision_Formal_20261201/training
```

This writes `frozen_configuration.txt`. The reported revision uses quadratic
weights and `lambda = 0.75`; the value is nevertheless selected by the
independent training run rather than changed on the formal test data.

### 2. Common-budget IML and MOF formal simulation

```bash
python tcev_revision_simulation.py --repetitions 200 --workers 8 \
  --scenario-set method_independent_factorial_v1 --method-set revision \
  --tcev-protocol reference_weibull --max-function-evaluations 500 \
  --output outputs/Revision_Formal_20261201/formal_base_B200_budget500
```

### 3. Frozen SR-MWS-H formal simulation

```bash
python run_hybrid_test.py --start 0 --B 200 --weighting quadratic \
  --lambda-value 0.75 --max-function-evaluations 500 \
  --out outputs/Revision_Formal_20261201/formal_hybrid.csv
```

To assemble the full comparison, pass this CSV directly to
`finalize_revision_formal.py`. The finalizer also accepts a directory of
non-overlapping chunks, which is useful for parallel calculations. It provides
duplicate-key checks in either case. The base simulation and the hybrid result
must use the same seed scheme and the same replicate indices.

```bash
python finalize_revision_formal.py \
  --base outputs/Revision_Formal_20261201/formal_base_B200_budget500 \
  --hybrid-chunks outputs/Revision_Formal_20261201/formal_hybrid.csv \
  --configuration outputs/Revision_Formal_20261201/training/frozen_configuration.txt \
  --out outputs/Revision_Formal_20261201/formal_simulation
```

### 4. Observed cases and bootstrap uncertainty

```bash
python real_case_bootstrap.py --repetitions 200 --workers 8 --budget 500 \
  --configuration outputs/Revision_Formal_20261201/training/frozen_configuration.txt \
  --out outputs/Revision_Formal_20261201/real_cases_bootstrap_B200
```

### 5. Figure generation

```bash
python formal_empirical_cdf_metrics.py \
  --attempts outputs/Revision_Formal_20261201/formal_simulation/formal_simulation_attempts.csv \
  --out outputs/Revision_Formal_20261201/formal_simulation

python case1_reproducibility_audit.py \
  --configuration outputs/Revision_Formal_20261201/training/frozen_configuration.txt \
  --out outputs/Revision_Formal_20261201/case1_audit

python make_hess_revision_figures.py
```

Generated production figures are written to
`outputs/Revision_Formal_20261201/figures_hess/` as 600 dpi PNG and vector
PDF. Figure-level titles are omitted deliberately because the manuscript
captions supply the full titles and explanations.

## Data

`data/EightCasesRawData.csv` contains Cases 1–6 and 9–10. `data/linearDemo.csv`
contains Cases 7–8 (Espumoso and Passo Bela Vista). The scripts map these
files explicitly and do not substitute one source for the other.

## Reproducibility conventions

- TCEV parameter order is `alpha1, beta1, alpha2, beta2`, with
  `alpha = 1 / theta` and `beta = epsilon`.
- Weibull plotting positions are `i / (n + 1)`.
- Failed fits are retained as records and reported in failure rates.
- Return-level error in simulations is evaluated only where its known TCEV
  generating distribution supplies the truth. Observed cases report estimates
  and bootstrap intervals, not unknown “true” errors.
- Random samples use deterministic `numpy.random.SeedSequence` streams;
  commands with matching seeds, scenario order and replicate indices reproduce
  identical samples.
