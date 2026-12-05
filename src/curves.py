"""Turn a run's raw points into an HR curve on a regular time grid (notebooks 11-13)."""
import numpy as np
import pandas as pd

STEP_S = 10          # grid spacing in seconds (as in Nazaret et al. 2023)
MAX_GAP_S = 60       # recording gaps longer than this are masked (no data to interpolate)
SKIP_START_S = 120   # first 2 minutes not scored (HR still settling)
STOP_KMH = 2         # below this the runner counts as paused (same as run_utils)


def resample_run(pts, step_s=STEP_S, max_gap_s=MAX_GAP_S, skip_start_s=SKIP_START_S):
    """One run on a regular grid: elapsed time, HR, speed, gradient, paused / gap / scored flags.

    pts: point table from mark_moving(add_derived(make_table(run))).
    """
    t = (pts["timestamp"] - pts["timestamp"].iloc[0]).to_numpy(dtype=float)
    keep = np.r_[True, np.diff(t) > 0]                      # drop repeated timestamps
    t = t[keep]
    p = pts[keep]

    # Distance along the route, ignoring GPS jumps
    step = p["step_m"].where(~p["is_jump"], 0).fillna(0).to_numpy()
    dist = np.cumsum(step)

    # Altitude: placeholder and impossible values treated as missing, then filled
    alt = p["altitude"].where((p["altitude"] > -450) & (p["altitude"] < 5000))
    alt = alt.interpolate(limit_direction="both").to_numpy()

    grid = np.arange(0, t[-1] + 1e-9, step_s)
    hr_g = np.interp(grid, t, p["heart_rate"].to_numpy(dtype=float))
    dist_g = np.interp(grid, t, dist)
    alt_g = np.interp(grid, t, alt) if np.isfinite(alt).all() else np.full(len(grid), np.nan)

    # Speed over each 10-s step (km/h); first step copies the second
    speed = np.r_[np.nan, np.diff(dist_g) / step_s * 3.6]
    speed[0] = speed[1] if len(speed) > 1 else 0

    # Gradient over the last 60 s, only where the runner covered at least 20 m
    w = int(60 / step_s)
    d_alt = alt_g - np.r_[np.full(w, np.nan), alt_g[:-w]] if len(grid) > w else np.full(len(grid), np.nan)
    d_dist = dist_g - np.r_[np.full(w, np.nan), dist_g[:-w]] if len(grid) > w else np.full(len(grid), np.nan)
    grade = np.where(d_dist >= 20, d_alt / d_dist, 0.0)
    grade = np.clip(np.nan_to_num(grade), -0.3, 0.3)

    # Recording gap around each grid time (time between the two original points it falls between)
    idx = np.clip(np.searchsorted(t, grid, side="right"), 1, len(t) - 1)
    in_gap = (t[idx] - t[idx - 1]) > max_gap_s

    paused = speed < STOP_KMH
    scored = (grid >= skip_start_s) & ~in_gap

    return pd.DataFrame({
        "t_s": grid, "hr": hr_g, "speed_kmh": speed, "grade": grade,
        "paused": paused, "in_gap": in_gap, "scored": scored,
    })


COLUMNS = ["t_s", "hr", "speed_kmh", "grade", "paused", "in_gap", "scored"]


def save_curves(path, workout_ids, curves):
    """Save many resampled runs in one compressed file: one long array per column + run offsets."""
    lengths = np.array([len(c) for c in curves])
    data = {"workout_id": np.asarray(workout_ids, dtype=np.int64),
            "offsets": np.r_[0, np.cumsum(lengths)]}
    for col in COLUMNS:
        dtype = bool if col in ("paused", "in_gap", "scored") else np.float32
        data[col] = np.concatenate([c[col].to_numpy(dtype) for c in curves])
    np.savez_compressed(path, **data)


def load_curves(path):
    """Load the saved curves as one long table (one row per 10-s step) with a workout_id column."""
    z = np.load(path)
    steps = pd.DataFrame({col: z[col] for col in COLUMNS})
    steps.insert(0, "workout_id", np.repeat(z["workout_id"], np.diff(z["offsets"])))
    return steps

# ---------------------------------------------------------------- notebook 12: features and experiment

def add_curve_features(steps):
    """Smoothed speed and gradient (exponential moving averages within each run) and elapsed minutes.

    HR follows effort with a delay of about a minute and accumulates over longer efforts, so the
    model gets speed smoothed over several time scales (half-lives of 30 s to 5 min).
    """
    g = steps.groupby("workout_id", sort=False)
    for hl_s in [30, 60, 120, 300]:
        steps[f"speed_ema{hl_s}"] = (g["speed_kmh"].ewm(halflife=hl_s / STEP_S).mean()
                                     .reset_index(level=0, drop=True).astype(np.float32))
    for hl_s in [60, 300]:
        steps[f"grade_ema{hl_s}"] = (g["grade"].ewm(halflife=hl_s / STEP_S).mean()
                                     .reset_index(level=0, drop=True).astype(np.float32))
    steps["t_min"] = (steps["t_s"] / 60).astype(np.float32)
    steps["paused_f"] = steps["paused"].astype(np.float32)
    return steps


def _run_summary(te):
    """Per run: curve error, mean error (for offsets) and mean prediction over moving steps."""
    te = te.assign(abs_err=(te["hr"] - te["pred"]).abs(), err=te["hr"] - te["pred"],
                   pred_moving=te["pred"].where(~te["paused"]))
    return te.groupby("workout_id").agg(user_id=("user_id", "first"), pos=("pos", "first"),
                                        curve_mae=("abs_err", "mean"), resid=("err", "mean"),
                                        pred_moving=("pred_moving", "mean"))


def run_curve_experiment(steps, runs, features, make_model, k_values, target_run="moving_hr_after2",
                         history_pool=20, m_test=10, n_folds=5, max_train_steps=2_000_000,
                         lambda_runners=400, seed=0):
    """Population curve model + personal level offset / shrinkage, same design as the per-run experiment.

    steps: scored steps with workout_id, hr, paused, feature columns, user_id, test_fold, pos.
    runs:  one row per run with workout_id and the per-run target (for run-average comparison).
    Returns per-runner results: curve MAE and run-average MAE for each method and k.
    """
    rng = np.random.default_rng(seed)
    target = runs.set_index("workout_id")[target_run]
    rows, settings = [], []
    for fold in range(n_folds):
        train_mask = (steps["test_fold"] != fold).to_numpy()
        train_users = steps.loc[train_mask, "user_id"].unique()

        # Shrinkage strength: hold out some training runners, fit on the rest, look at their run-level errors
        lam_users = rng.choice(train_users, size=min(lambda_runners, len(train_users)), replace=False)
        held = steps["user_id"].isin(lam_users).to_numpy()
        idx = np.flatnonzero(train_mask & ~held)
        fit = steps.iloc[rng.choice(idx, size=min(max_train_steps, len(idx)), replace=False)]
        inner = make_model().fit(fit[features], fit["hr"])
        hs = steps[train_mask & held]
        r = _run_summary(hs.assign(pred=inner.predict(hs[features])))
        g = r.groupby("user_id")["resid"]
        within_var = (r["resid"] - g.transform("mean")).var()
        between_var = g.mean().var() - within_var * (1 / g.size()).mean()
        lam = within_var / between_var
        settings.append({"fold": fold, "lambda": lam})

        # Population model on (a sample of) all training steps
        idx = np.flatnonzero(train_mask)
        fit = steps.iloc[rng.choice(idx, size=min(max_train_steps, len(idx)), replace=False)]
        model = make_model().fit(fit[features], fit["hr"])

        te = steps[(steps["test_fold"] == fold) & (steps["pos"] < history_pool + m_test)]
        te = te.assign(pred=model.predict(te[features]))
        summ = _run_summary(te)
        hist = summ[summ["pos"] < history_pool]
        test_steps = te[te["pos"] >= history_pool]
        test = summ[summ["pos"] >= history_pool]

        for k in k_values:
            offset = hist[hist["pos"] < k].groupby("user_id")["resid"].mean()
            off = test_steps["user_id"].map(offset).fillna(0)
            out = {}
            for name, w in [("population", 0.0), ("offset", 1.0), ("shrinkage", k / (k + lam))]:
                step_err = (test_steps["hr"] - test_steps["pred"] - w * off).abs()
                curve_mae = step_err.groupby(test_steps["workout_id"]).mean()
                avg_pred = test["pred_moving"] + w * test["user_id"].map(offset).fillna(0)
                avg_mae = (target.reindex(test.index) - avg_pred).abs()
                out[f"curve_{name}"] = curve_mae.groupby(test["user_id"]).mean()
                out[f"avg_{name}"] = avg_mae.groupby(test["user_id"]).mean()
            per_runner = pd.DataFrame(out)
            per_runner["k"], per_runner["fold"] = k, fold
            rows.append(per_runner)
    return pd.concat(rows).reset_index(), pd.DataFrame(settings)
    