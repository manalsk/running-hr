"""Helper functions for working with FitRec run workouts."""

import ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

STOP_KMH = 2    # below this: not moving (km/h)
JUMP_KMH = 30   # above this: GPS jump (km/h)

def make_table(run):
    """Turn one parsed run into a table with one row per recorded point."""
    pts = pd.DataFrame({
        "timestamp": run["timestamp"],
        "heart_rate": run["heart_rate"],
        "latitude": run["latitude"],
        "longitude": run["longitude"],
        "altitude": run["altitude"],
    })
    if "speed" in run:
        pts["device_speed"] = run["speed"]
    return pts


def add_derived(pts):
    """Add minutes since start, gap since previous point, GPS step distance and GPS speed."""
    pts = pts.copy()
    pts["t_min"] = (pts["timestamp"] - pts["timestamp"].iloc[0]) / 60
    pts["gap_s"] = pts["timestamp"].diff()

    lat = np.radians(pts["latitude"])
    lon = np.radians(pts["longitude"])
    a = (np.sin(lat.diff() / 2) ** 2
         + np.cos(lat.shift()) * np.cos(lat) * np.sin(lon.diff() / 2) ** 2)
    pts["step_m"] = 2 * 6_371_000 * np.arcsin(np.sqrt(a))
    pts["gps_speed_kmh"] = pts["step_m"] / pts["gap_s"].where(pts["gap_s"] > 0) * 3.6
    return pts

STOP_KMH = 2    # below this: not moving
JUMP_KMH = 30   # above this: GPS jump


def mark_moving(pts, stop_kmh=STOP_KMH, jump_kmh=JUMP_KMH):
    """Label each stretch between points as a GPS jump, moving, or not."""
    pts = pts.copy()
    spd = pts["gps_speed_kmh"]
    pts["is_jump"] = spd > jump_kmh
    pts["is_moving"] = (spd >= stop_kmh) & ~pts["is_jump"]
    return pts


def plot_run(pts, title=""):
    """Plot HR, speed and gaps over time; shade non-moving stretches (orange) and GPS jumps (red)."""
    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
    ax[0].plot(pts["t_min"], pts["heart_rate"])
    ax[0].set_ylabel("HR (bpm)")
    ax[1].plot(pts["t_min"], pts["gps_speed_kmh"])
    ax[1].set_ylabel("speed (km/h)")
    ax[2].plot(pts["t_min"], pts["gap_s"])
    ax[2].set_ylabel("gap (s)")
    ax[2].set_xlabel("minutes since start")

    if "is_moving" in pts.columns:
        t = pts["t_min"].to_numpy()
        moving = pts["is_moving"].to_numpy()
        jump = pts["is_jump"].to_numpy()
        for i in range(1, len(pts)):
            if not moving[i]:
                color = "red" if jump[i] else "orange"
                for a in ax:
                    a.axvspan(t[i - 1], t[i], color=color, alpha=0.3, lw=0)

    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def load_by_workout(path, workout_id):
    """Find and parse the run with this workout id in a runs file."""
    target = f"'id': {workout_id},"
    with open(path) as f:
        for line in f:
            if target in line:
                return ast.literal_eval(line)
    return None

def summarize_run(pts, stop_kmh=STOP_KMH):
    """Summary numbers for one run that has been through add_derived and mark_moving."""
    gap = pts["gap_s"]
    spd = pts["gps_speed_kmh"]
    hr = pts["heart_rate"]
    step = pts["step_m"]
    moving = pts["is_moving"]
    stopped = spd < stop_kmh
    timed = gap > 0
    after2 = pts["t_min"] > 2

    def time_avg(values, mask):
        """Average of values where mask is True, weighted by how long each stretch lasted."""
        weights = gap[mask]
        if weights.sum() > 0:
            return np.average(values[mask], weights=weights)
        return np.nan

    total_min = pts["t_min"].iloc[-1]
    moving_min = gap[moving].sum() / 60
    moving_km = step[moving].sum() / 1000
    stop_starts = stopped & ~stopped.shift(fill_value=False)

    return {
        "total_min": total_min,
        "total_km": step[~pts["is_jump"]].sum() / 1000,
        "hr_mean": time_avg(hr, timed),
        "moving_min": moving_min,
        "moving_km": moving_km,
        "moving_speed_kmh": moving_km / (moving_min / 60) if moving_min > 0 else np.nan,
        "moving_hr": time_avg(hr, moving),
        "moving_hr_after2": time_avg(hr, moving & after2),
        "stop_min": gap[stopped].sum() / 60,
        "n_stops": int(stop_starts.sum()),
        "n_jumps": int(pts["is_jump"].sum()),
    }

def find_duplicate_runs(runs, hr_col="moving_hr_after2", hr_tol=5):
    """Workout IDs to drop: duplicated or time-overlapping runs of the same runner."""
    r = runs.sort_values(["user_id", "start_ts"]).copy()
    r["end_ts"] = r["start_ts"] + r["total_min"] * 60
    cols = ["workout_id", "start_ts", "end_ts", "total_min", "moving_km", hr_col]
    prev = r.groupby("user_id")[cols].shift().add_prefix("prev_")
    p = pd.concat([r[cols], prev], axis=1)

    start_diff = (p["start_ts"] - p["prev_start_ts"]) / 60
    hours = (start_diff / 60).round()
    whole_hour_shift = ((start_diff - hours * 60).abs() <= 5) & (hours <= 2)
    same_km = (p["moving_km"] / p["prev_moving_km"] - 1).abs() <= 0.05
    same_min = (p["total_min"] / p["prev_total_min"] - 1).abs() <= 0.05
    hr_diff = (p[hr_col] - p[f"prev_{hr_col}"]).abs()

    dup = whole_hour_shift & same_km & same_min & (hr_diff <= 2)
    overlaps = p["start_ts"] < p["prev_end_ts"]
    drop_later = dup | (overlaps & (hr_diff <= hr_tol))
    conflict = overlaps & (hr_diff > hr_tol) & ~dup

    return (set(p.loc[drop_later, "workout_id"])
            | set(p.loc[conflict, "workout_id"])
            | set(p.loc[conflict, "prev_workout_id"].astype("int64")))

def altitude_summary(pts, max_step_m=50):
    """Per-run altitude numbers, using moving stretches without altitude jumps."""
    alt = pts["altitude"]
    d_alt = alt.diff()
    ok = pts["is_moving"] & (d_alt.abs() <= max_step_m)
    gain = d_alt[ok & (d_alt > 0)].sum()
    loss = -d_alt[ok & (d_alt < 0)].sum()
    km = pts.loc[pts["is_moving"], "step_m"].sum() / 1000
    return {
        "alt_min": alt.min(),
        "alt_max": alt.max(),
        "n_alt_placeholder": int((alt == -500).sum()),
        "n_alt_jumps": int((d_alt.abs() > max_step_m).sum()),
        "gain_m": gain,
        "loss_m": loss,
        "gain_per_km": gain / km if km > 0 else np.nan,
        "start_lat_deg": round(pts["latitude"].iloc[0]),
    }

def hr_quality(pts, flat_s=60, run_kmh=8, low_hr=100):
    """Signal-quality measures of a run's HR trace (sensor faults stay inside 40-220 bpm)."""
    gap, hr, mov = pts["gap_s"], pts["heart_rate"], pts["is_moving"]
    same = hr.diff() == 0                                    # HR identical to previous point
    block = (~same).cumsum()                                 # id for each stretch of identical values
    flat_len = gap.where(same, 0).groupby(block).transform("sum")   # seconds the stretch lasts
    moving_s = gap[mov].sum()
    running = mov & (pts["gps_speed_kmh"] >= run_kmh)
    running_s = gap[running].sum()
    return {
        "flat_share": float(gap[same & (flat_len >= flat_s) & mov].sum() / moving_s) if moving_s > 0 else np.nan,
        "longest_flat_s": float(flat_len.max()),
        "low_hr_running_share": float(gap[running & (hr < low_hr)].sum() / running_s) if running_s > 0 else np.nan,
        "n_hr_drops": int((hr.diff() <= -30).sum()),
    }
