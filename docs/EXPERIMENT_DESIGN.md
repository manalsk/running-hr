# Experiment design and results

**Question:** how well does a population model predict the heart rate of a runner it has never seen
(cross-subject generalization), and how many of the runner's own runs does personalization need to
do better (the crossover)?

**Data:** `data/processed/runs_features.csv`: 68,221 runs from 791 runners after cleaning
(see `CLEANING_RULES.md`).
**Target:** `moving_hr_after2`, the time-weighted mean HR over moving time, excluding the first 2 minutes.

All design choices were fixed in notebook 05 before any model was trained.

## Design

| Decision | Choice | Reason |
|---|---|---|
| History and test runs | For each test runner (runs in time order): history pool = runs 1–20, the method gets the first k, k ∈ {0, 1, 2, 3, 4, 5, 10, 15, 20}; **test runs = runs 21–30**, the same for every k and method | Testing each k on "the next run" would mix more history with later in time (HR drifts within runners). k = 0 is the cold start. |
| Test runners | Runners with **≥ 30 runs: 480** (64,917 runs); the other 311 runners are training-only | 20 history + 10 test runs; covers the range where gains were reported to level off (10–20 runs, ParroTao paper) while keeping 89% of runners with 20+ runs. |
| Split | **5-fold cross-validation by runner**, stratified by gender (96 test runners per fold, seed 42) | Every eligible runner is tested once by a model that never saw them; no runner on both sides. |
| Settings estimated from data | Shrinkage strength, scaling, fill values: from **training runners only**, inside each fold | Avoids leakage. |

Fold balance: female share 8–9%, mean runner HR 149.1–150.6 bpm, mean speed 10.6–10.9 km/h in every fold.

## Methods

| # | Method | Uses | Idea |
|---|---|---|---|
| 0 | Global mean | training runners | the floor |
| 1 | Population model | training runners | cross-subject generalization (flat across k) |
| 2 | Personal mean | the runner's k runs | simplest personalization |
| 3 | Personal model | the runner's k runs | HR = a + b × speed per runner (personal mean if k < 3) |
| 4 | Offset | both | population prediction + the runner's mean error on the k runs |
| 5 | Shrinkage | both | offset × k / (k + λ), λ = within-runner / between-runner variance of population errors (empirical Bayes, random intercept) |
| 6 | Shrinkage + slope | both | 5 plus a personal speed slope, shrunk by how much the runner's speeds varied (random slope) |

**Population model:** linear regression on moving speed, moving time, climbing per km, distance run
in the previous 28 days, and gender. Features stay in their original units (scaling does not affect
linear regression or trees). The 28-day volume can include runs beyond the k history runs: it
contains no HR, and any training log would know it.

## Evaluation

- **MAE in bpm**, averaged over each runner's 10 test runs, then over runners.
- **95% bootstrap confidence intervals** resampling runners (2,000 resamples); **paired
  differences** per runner to compare methods (negative = first method better).
- **Crossover:** the first k at which a purely personal method is clearly better than the population
  model (paired CI entirely below 0).

## Main results (notebook 06)

MAE (bpm) over the 480 test runners:

| k | Global mean | Population | Personal mean | Personal model | Offset | Shrinkage | **Shrinkage + slope** |
|---|---|---|---|---|---|---|---|
| 0 | 11.11 | 9.98 | 11.11 | 11.11 | 9.98 | 9.98 | 9.98 |
| 1 | 11.11 | 9.98 | 11.65 | 11.65 | 9.67 | 8.43 | **8.43** |
| 2 | 11.11 | 9.98 | 10.56 | 10.56 | 8.84 | 8.15 | **7.97** |
| 3 | 11.11 | 9.98 | 9.64 | 11.06 | 8.17 | 7.77 | **7.48** |
| 4 | 11.11 | 9.98 | 9.29 | 9.18 | 7.93 | 7.64 | **7.33** |
| 5 | 11.11 | 9.98 | 9.10 | 8.68 | 7.76 | 7.54 | **7.22** |
| 10 | 11.11 | 9.98 | 8.63 | 7.35 | 7.25 | 7.16 | **6.73** |
| 15 | 11.11 | 9.98 | 8.35 | 6.78 | 6.98 | 6.94 | **6.36** |
| 20 | 11.11 | 9.98 | 8.09 | 6.31 | 6.74 | 6.71 | **6.05** |

1. **Cross-subject generalization:** the population model reaches 9.98 bpm on unseen runners (1.1
   below the global mean). 46% of target variance lies between runners, which a population model
   cannot know.
2. **Crossover at k = 4:** personal mean vs population: k = 3 −0.34 [−0.96, +0.24]; **k = 4 −0.69
   [−1.23, −0.12]**. The personal model crosses at the same point (k = 3 +1.08, worse; k = 4 −0.80).
3. **Shrinkage removes the crossover problem:** better than the population model from the first run
   (k = 1: −1.55 [−1.99, −1.13]). λ ≈ 0.64 in every fold.
4. **A personal speed slope adds a growing gain:** shrinkage + slope vs shrinkage, clear from k = 3
   (−0.29 [−0.42, −0.18]) to k = 20 (−0.67 [−0.86, −0.51]); better than the personal model at every k.
   **Best method at every k ≥ 2; 6.05 bpm at k = 20 (39% below the population model).**

Figure: `outputs/fig_learning_curves.png`.

### Who benefits early? (per-runner crossover, personal mean vs population)

- **Strongly split:** 32% of runners gain from a single run; 43% never see the personal mean beat the
  population model within 20 runs. The average crossover hides this.
- **Predictor:** the runner's signal-to-noise ratio (how far the population model is off for them ÷
  how much their runs vary): Spearman ρ = −0.59. Speed (ρ = −0.02) and gender (ρ = 0.01) play no role.
- With shrinkage + slope, the share of runners never better off drops from 43% to 20%.
- **Failure mode:** for these runners the HR level moved between history and test runs (median
  change 5.2 vs 2.6 bpm for others, without longer breaks). Inspection (notebook 10) showed that the
  largest shifts mostly come from HR-sensor faults; drift has no population-wide direction (49% up).

## Robustness and extensions

| Scenario (notebook) | Population | Shrinkage + slope k = 1 | k = 4 | k = 20 | Crossover |
|---|---|---|---|---|---|
| Main | 9.98 | 8.43 | 7.33 | 6.05 | 4 |
| Test on each runner's last 10 runs (08) | 10.19 | 8.99 | 7.97 | 7.39 | 15 |
| Without 28-day volume (08) | 10.31 | 8.53 | 7.32 | 6.14 | 3 |
| Speed-only population model (08) | 10.41 | 8.69 | 7.40 | 6.17 | 3 |
| **Most recent k runs as history (09)** | 9.98 | 7.83 | **6.59** | 6.05 | **2** |
| Without HR-sensor-fault runs (10) | 9.78 | 8.19 | 7.07 | 5.86 | 3 |
| Gradient boosting population model (07) | 9.98 | 8.54 | — | 6.19 | — |

- **Time gap matters most:** old history goes stale (crossover 4 → 15), and **recent runs** halve it
  (4 → 2) and reach 34% below the population model after 4 runs, plateauing by about 10 runs.
- Dropping the 28-day volume or other features weakens the population model but hardly affects the
  personalized methods.
- Excluding HR-sensor faults (0.7% of runs) lowers all errors by 0.2–0.4 bpm; same conclusions.
- **Gradient boosting** gives the same population error (difference −0.002 [−0.14, +0.14]) and
  slightly worse hybrids at k = 20 (+0.14 [+0.04, +0.25]).

### HR-curve models (notebooks 11–13)

Each run on a 10-second grid (as in Nazaret et al. 2023): speed, gradient, elapsed time and a paused
flag as inputs, HR as target; recording gaps masked, stops kept. Three population models: linear
regression with smoothed speeds (half-lives 30 s – 5 min), gradient boosting, and a GRU (1 layer,
64 units). Same folds, history and test runs; level offset and shrinkage on top.

| Population model | Curve MAE: population | Curve MAE: shrinkage k = 20 | Run-average MAE: population | Run-average: shrinkage k = 20 |
|---|---|---|---|---|
| Per-run linear (reference) | — | — | 9.98 | 6.71 |
| Curve: linear | 11.75 | 9.05 | 9.89 | 6.64 |
| Curve: gradient boosting | 11.47 | 8.80 | 9.84 | 6.66 |
| Curve: GRU | **11.38** | **8.71** | 9.77 | 6.61 |

- The **GRU predicts the HR curve best**: clearly better than linear (−0.37 [−0.49, −0.25]),
  marginally better than gradient boosting (−0.09 [−0.19, −0.01]).
- For the **run average**, curve models gain at most about 0.1 bpm over the per-run model, with no
  clear difference between them; none matches per-run shrinkage + slope (6.05).

## Conclusions

- **Knowing the person matters far more than model sophistication:** every population model (linear,
  boosting, curve models, GRU) lands within a few tenths of a bpm; personalization gains about 4 bpm.
- **Shrinkage makes personalization safe from the first run;** purely personal methods need about 4
  runs (2 with recent runs).
- **Recent runs matter, old runs do not:** a handful of recent runs captures most of the benefit.

## Limitations

- Endomondo data from 2006–2016 (mostly 2012–2015), mostly male (88%), outdoor runs; test runners are
  committed runners (≥ 30 runs).
- No weather data; GPS altitude is noisy.
- HR-sensor faults inside 40–220 bpm remain in the main analysis (checked as a sensitivity scenario).
- Many intervals were computed; conclusions rest on patterns across k, not single borderline cells.
- The personal-trait analysis is descriptive (traits and personal estimates use the same history runs).

## Files

| File | Contents |
|---|---|
| `data/processed/runner_folds.csv` | runs per runner, test fold (missing = training-only) |
| `data/processed/results_core.csv` | per-runner MAE for every method and k (notebook 06) |
| `data/processed/results_curve_{linear,gb,gru}.csv` | per-runner curve results (notebooks 12–13) |
| `outputs/fig_learning_curves.png` | learning curves with 95% CIs |
| `src/experiment.py`, `src/curves.py`, `src/rnn.py` | experiment code |
