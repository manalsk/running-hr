# Data cleaning

How the raw running workouts were cleaned (notebooks `02_explore_runs` and `03_preprocessing`).

**Input:** `data/interim/runs_raw.json`: all 70,591 workouts with `sport == "run"` from the FitRec file
`endomondoHR_proper.json` (807 runners, 500 points per workout).

**Principles**
- **Drop a run** only if the problem makes the whole run untrustworthy (above all its heart rate, the
  prediction target) or if it is not a run.
- **Label within a run** when a problem affects a few points and is common.
- **Record every removal** (attrition tables and per-run flags), and choose thresholds from physiology
  and inspection, never from model performance.

## Summary

| Step | Runs | Runners |
|---|---|---|
| All runs | 70,591 | 807 |
| After stage 1 (run-level checks) | 69,253 | 804 |
| After stage 2 (moving labels, non-runs) | 68,374 | 791 |
| After stage 3 (duplicates) | **68,221 (96.6%)** | **791** |

Rules are applied in order; each removed run is counted under the first rule it breaks.

## Stage 1: run-level rules

| # | Rule | Removed | Reason |
|---|---|---|---|
| 1 | A timestamp earlier than the previous one | 32 | Broken time order: gaps, durations and speeds cannot be trusted. |
| 2 | Any HR below 40 or above 220 bpm | 1,113 | Physiologically implausible, so a sensor error. The whole run is dropped because errors also distort neighbouring in-range readings, and HR is the target. |
| 3 | Shorter than 10 minutes | 193 | Too short for a heart-rate response (the first minutes are often erratic). |

## Stage 2: moving labels, then run-level rules

**Moving labels (nothing removed).** Each stretch between two points is labelled by its GPS speed
(haversine distance / time, as in Ni et al. 2019):

| Label | GPS speed | Meaning |
|---|---|---|
| Moving | 2–30 km/h | running or walking (walking is deliberately kept) |
| Not moving | < 2 km/h | standing still, or a pause (auto-pause: almost no distance over a long gap) |
| GPS jump | > 30 km/h | impossible on foot: a position error |

Why: during a stop, speed drops to 0 but HR falls only gradually, so whole-run averages mix fitness
with how much the runner stopped. **Moving-only, time-weighted summaries** put all runs on the same
footing. Time is used instead of point counts because one point can stand for seconds or minutes.

**Per-run summaries:** total and moving time, distance and speed; time-weighted HR overall and while
moving; **`moving_hr_after2`** (moving HR excluding the first 2 minutes, as in Nazaret et al. 2023;
the prediction target); time stopped, number of stops and GPS jumps.

| # | Rule | Removed | Reason |
|---|---|---|---|
| 5 | Moving speed above 20 km/h | 459 | Bike rides (elite marathoners average about 20–21 km/h). |
| 6 | More than 25 points (5%) above 30 km/h | 273 | Bike or vehicle sections. |
| 7 | No moving time at all | 15 | A single position throughout (possibly treadmill); no speed information. |
| 8 | Moving less than 10 minutes | 132 | As rule 3, for actual movement. |

**Kept but flagged:** 530 slow runs (moving speed < 6 km/h, column `slow`): walks, hikes, stop-and-go
and interval sessions form one continuous range with no natural cut-off; one person's walk is
another's run.

## Stage 3: duplicate and overlapping recordings

Found when building training-history features (some runners had up to 24 runs in 7 days). Copies
have different IDs and start seconds apart, so exact-match checks missed them. Types: the same run
uploaded twice; the same run shifted by exactly 1 hour (time-zone error); two devices recording one
run; and two recordings of one session with different HR (two sensors, one wrong).

| # | Rule | Removed | Reason |
|---|---|---|---|
| 9 | Same runner, start within 5 min of 0, 1 or 2 h after the previous run, distance and duration within 5%, mean HR within 2 bpm: drop the later copy | 93 | The same run counted twice (and a run's twin could end up in training while the run is tested). |
| 10 | Any other runs of the same runner overlapping in time: if mean HR agrees within 5 bpm, drop the later one; otherwise drop both | 60 | One person cannot run twice at once. If the recordings disagree on HR, we cannot tell which sensor is right. |

Total 153 runs (0.2%); no runner lost all runs. Implemented as `find_duplicate_runs` in `src/run_utils.py`.

## Test eligibility (label, not a removal)

Runners need at least **30 runs** to be test runners (20 history + 10 test runs; see
`EXPERIMENT_DESIGN.md`): **480 runners**. All other runners are kept for training.

## Handled later in the pipeline

| Issue | How common | Where handled |
|---|---|---|
| Altitude placeholder (−500), values above 5,000 m, jumps over 50 m | about 3% of runs before cleaning | Notebook 04: hill feature from clean moving stretches only; 158 runs with unreliable altitude get a missing hill value (filled with the training median). |
| Erratic HR in the first minutes | common | Target excludes the first 2 minutes. |
| Recording gaps in HR curves | 2.9% of 10-s steps | Notebook 11: masked (not scored). |

## Known limitations

- **HR-sensor faults inside 40–220 bpm** are not removed. Some runs show a "staircase" HR trace
  sinking to 60–80 bpm while running normally (a strap losing contact). A signal measure (share of
  running time ≥ 8 km/h with HR < 100 bpm) flags 0.7% of runs; excluding them lowers errors by
  0.2–0.4 bpm but does not change the conclusions (notebook 10).
- The number of stops is sensitive to GPS jitter around 2 km/h; it is not used as a model feature.
- The 30 km/h rule catches only gross GPS errors; single-point speed spikes remain (per-run averages
  and the 10-s curve speed, from cumulative distance, are robust to them).

## Comparison with prior work

FitRec (Ni et al. 2019) dropped workouts with gaps over 1 minute (about 27% of our runs) and does not
distinguish moving from stopped; Nazaret et al. (2023) kept only workouts of 15–120 min without
missing data; the ParroTao paper (2025) describes no handling of pauses or outliers. Explicit moving
labels keep nearly all runs and are similar in spirit to how running apps compute moving time.

## Outputs

| File | Contents |
|---|---|
| `data/processed/runs_clean.csv` | one row per kept run: summaries, `slow`, `test_eligible` |
| `data/interim/runs_stage2.json` | point data of the runs kept after stage 2 (skip IDs in `stage3_dropped.csv`) |
| `data/processed/stage1_attrition.csv`, `stage2_attrition.csv`, `stage3_attrition.csv` | removals per rule |
| `data/processed/stage1_flags.csv`, `run_summary_stage2.csv`, `stage3_dropped.csv` | per-run flags and removed IDs |
