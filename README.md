# Personalizing heart-rate prediction for unseen runners

Code for the term project: **how well does a population model predict the heart rate of a
runner it has never seen, and how many of the runner's own runs does personalization need?**

Data: 68,221 running workouts from 791 runners (FitRec / Endomondo). Target: the mean heart rate
over the moving time of each run, after the first 2 minutes. Evaluation on 480 unseen test runners
(5-fold split by runner): history = the runner's first k runs, test = runs 21–30.

**Main findings**
- A population model predicts unseen runners with a mean absolute error (MAE) of about 10 bpm.
- Purely personal methods need about 4 runs to beat it (2 when the most recent runs are used).
- Shrinkage (population model + personal correction weighted by the evidence) beats the
  population model from the first run; with a personal speed slope it reaches 6.05 bpm after
  20 runs (39% better).
- More complex population models (gradient boosting, HR-curve models, a GRU network) change the
  error by at most a few tenths of a bpm: knowing the person matters far more than the model.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12. From the `running-hr` folder:

```bash
uv sync          # installs the exact package versions from uv.lock (including Jupyter and PyTorch)
```

Then download the data (see `data/README.md`).

## Running

```bash
bash run_all.sh  # runs notebooks 01 to 13 in order, saving results into them
```

Total time: about 1 hour on a laptop (MacBook Pro, CPU only); most of it is the passes over the raw
data (notebooks 01–04, 10, 11) and the GRU (notebook 13). The script stops at the first notebook
that fails and shows the error. On macOS, `caffeinate -i bash run_all.sh` keeps the computer awake.

To run a single notebook instead (after the earlier ones have run once):

```bash
uv run python -m nbconvert --to notebook --execute --inplace notebooks/06_core_experiment.ipynb
```

or open it in Jupyter (`uv run jupyter lab`) or an editor with the project's `.venv` as the kernel.

### In an IDE

The notebooks can also be run directly in an editor with Jupyter support (VS Code, PyCharm,
JupyterLab):

1. Run `uv sync` and download the data (see above).
2. Open a notebook and select the project's environment as the kernel:
   the Python interpreter in `running-hr/.venv`.
3. The first time, run the notebooks **in order, 01 to 13** ("Run All" in each); each notebook
   uses files created by the earlier ones. Afterwards, any notebook can be rerun on its own.

Notebooks use paths relative to the `notebooks/` folder (e.g. `../data/processed`), which is the
default working folder in these editors.

The notebooks are saved **with their outputs**, so results can be read without running anything.

## Notebooks

| Notebook | What it does | Main outputs |
|---|---|---|
| `01_explore_all_sports` | First look at the raw file (all sports) | — |
| `02_explore_runs` | Keeps run workouts; checks fields, units, speed; quality table | `runs_raw.json`, `run_quality.csv` |
| `03_preprocessing` | Cleaning stages 1–3 (implausible HR, short runs, bike rides, duplicates); per-run summaries | `runs_clean.csv`, `runs_stage2.json` |
| `04_target_features` | Target choice, variance analysis, training-history and hill features | `runs_features.csv` |
| `05_experiment_setup` | Design decisions: history and test runs, 5-fold split by runner | `runner_folds.csv` |
| `06_core_experiment` | Main experiment: population, personal and shrinkage methods; CIs; figure; per-runner crossover | `results_core.csv`, `outputs/fig_learning_curves.png` |
| `07_gradient_boosting` | Gradient boosting as the population model | — |
| `08_sensitivity` | Sensitivity checks (test on last runs, fewer features) | — |
| `09_recency` | First k runs vs most recent k runs | — |
| `10_drift_check` | Why some runners drift; HR-sensor faults; sensitivity without faulty runs | `run_hr_quality.csv` |
| `11_curve_data` | Every run on a 10-second grid (HR curve) | `curves_10s.npz` |
| `12_curve_models` | HR-curve models: linear (smoothed speed) and gradient boosting | `results_curve_*.csv` |
| `13_curve_rnn` | HR-curve model: recurrent network (GRU) | `results_curve_gru.csv` |

## Code (`src/`)

| Module | Contents |
|---|---|
| `run_utils.py` | Per-run point tables, GPS speed, moving labels, run summaries, duplicate detection, altitude and HR-quality measures |
| `experiment.py` | The per-run experiment (`run_experiment`): all methods, folds, history choices |
| `curves.py` | 10-second resampling, curve features, curve experiment |
| `rnn.py` | GRU model, training and the curve experiment with the GRU |

## Documentation (`docs/`)

- `CLEANING_RULES.md`: every cleaning rule, with counts and reasons.
- `EXPERIMENT_DESIGN.md`: design decisions and the full results log.

## Reproducibility

Random choices use fixed seeds (fold assignment, sampling, model training). Runner-level
quantities (shrinkage strength, scaling) are always estimated from training runners only.
