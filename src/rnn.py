"""Recurrent network (GRU) for HR curves, with the same design as the per-run experiment (notebook 13)."""
import numpy as np
import pandas as pd

from curves import _run_summary


# ---------------------------------------------------------------- data

def build_sequences(steps, features):
    """One sequence per run: inputs X (steps x features), target y, scored and paused flags.

    steps: all 10-s steps (scored or not, in time order within each run) with the feature columns.
    """
    wid = steps["workout_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, wid[1:] != wid[:-1]])
    X = steps[features].to_numpy(np.float32)
    parts = lambda a: np.split(a, starts[1:])
    return {w: (x, y, s, p) for w, x, y, s, p in zip(
        wid[starts], parts(X), parts(steps["hr"].to_numpy(np.float32)),
        parts(steps["scored"].to_numpy()), parts(steps["paused"].to_numpy()))}


def fit_scaler(seqs, ids):
    """Means and standard deviations of inputs and HR, from the given (training) runs only."""
    X = np.concatenate([seqs[i][0] for i in ids])
    y = np.concatenate([seqs[i][1][seqs[i][2]] for i in ids])
    return {"x_mean": X.mean(0), "x_std": X.std(0) + 1e-6, "y_mean": y.mean(), "y_std": y.std()}


def _batch(seqs, ids, scaler, max_len=None):
    """Pad a group of runs to the same length; scale inputs and target; mask = scored and not padding."""
    lens = [len(seqs[i][0]) if max_len is None else min(len(seqs[i][0]), max_len) for i in ids]
    T, F = max(lens), seqs[ids[0]][0].shape[1]
    X = np.zeros((len(ids), T, F), np.float32)
    Y = np.zeros((len(ids), T), np.float32)
    M = np.zeros((len(ids), T), np.float32)
    for j, (i, n) in enumerate(zip(ids, lens)):
        x, y, s, _ = seqs[i]
        X[j, :n] = (x[:n] - scaler["x_mean"]) / scaler["x_std"]
        Y[j, :n] = (y[:n] - scaler["y_mean"]) / scaler["y_std"]
        M[j, :n] = s[:n]
    return X, Y, M, lens


# ---------------------------------------------------------------- model (PyTorch)

def make_gru(n_in, hidden=64):
    """A one-layer GRU reading the run step by step, plus a linear layer giving HR at each step."""
    import torch.nn as nn

    class HRGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(n_in, hidden, batch_first=True)
            self.out = nn.Linear(hidden, 1)

        def forward(self, x):                    # x: (runs, steps, features)
            h, _ = self.gru(x)                   # h: (runs, steps, hidden) = memory at each step
            return self.out(h).squeeze(-1)       # (runs, steps) = scaled HR prediction

    return HRGRU()


def train_gru(seqs, ids, scaler, iters=2000, batch=32, max_len=720, lr=1e-3, hidden=64,
              seed=0, device="cpu", log_every=250):
    """Train on random batches of whole runs (from the start, at most max_len steps)."""
    import torch
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    ids = np.asarray(list(ids))
    model = make_gru(len(scaler["x_mean"]), hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    running = []
    for it in range(1, iters + 1):
        X, Y, M, _ = _batch(seqs, rng.choice(ids, size=batch, replace=False), scaler, max_len)
        X, Y, M = (torch.from_numpy(a).to(device) for a in (X, Y, M))
        loss = (((model(X) - Y) ** 2) * M).sum() / M.sum().clamp(min=1)   # MSE on scored steps
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running.append(loss.item())
        if log_every and it % log_every == 0:
            rmse = np.sqrt(np.mean(running[-log_every:])) * scaler["y_std"]
            print(f"  iteration {it}: training RMSE {rmse:.2f} bpm")
    return model


def predict_gru(model, seqs, ids, scaler, batch=64, device="cpu"):
    """HR prediction (bpm) for every step of the given runs, full length."""
    import torch
    ids = sorted(ids, key=lambda i: len(seqs[i][0]))          # similar lengths together: less padding
    out = {}
    model.eval()
    with torch.no_grad():
        for b in range(0, len(ids), batch):
            group = ids[b:b + batch]
            X, _, _, lens = _batch(seqs, group, scaler)
            pred = model(torch.from_numpy(X).to(device)).cpu().numpy()
            for i, row, n in zip(group, pred, lens):
                out[i] = row[:n] * scaler["y_std"] + scaler["y_mean"]
    model.train()
    return out


# ---------------------------------------------------------------- experiment

def _scored_steps(seqs, preds, meta):
    """Long table of scored steps with prediction, for the runs in preds."""
    rows = []
    for i, pr in preds.items():
        _, y, s, p = seqs[i]
        rows.append(pd.DataFrame({"workout_id": i, "hr": y[s], "pred": pr[s], "paused": p[s]}))
    te = pd.concat(rows, ignore_index=True)
    return te.join(meta[["user_id", "pos"]], on="workout_id")


def run_rnn_experiment(seqs, meta, runs, k_values, train_fn=train_gru, predict_fn=predict_gru,
                       target_run="moving_hr_after2", history_pool=20, m_test=10, n_folds=5,
                       lambda_runners=400, max_runs_per_lambda_runner=20, seed=0, **train_kw):
    """Same folds, history and test runs as the per-run experiment; GRU as the population curve model.

    meta: one row per run (index workout_id) with user_id, pos, test_fold; only runs present in seqs.
    The lambda runners are held out of training and used to estimate the shrinkage strength.
    """
    rng = np.random.default_rng(seed)
    target = runs.set_index("workout_id")[target_run]
    rows, settings = [], []
    for fold in range(n_folds):
        train_meta = meta[meta["test_fold"] != fold]
        lam_users = rng.choice(train_meta["user_id"].unique(), size=lambda_runners, replace=False)
        lam_meta = train_meta[train_meta["user_id"].isin(lam_users)]
        lam_meta = lam_meta[lam_meta.groupby("user_id").cumcount() < max_runs_per_lambda_runner]
        fit_ids = train_meta.index[~train_meta["user_id"].isin(lam_users)]

        scaler = fit_scaler(seqs, fit_ids)
        print(f"fold {fold}: training on {len(fit_ids):,} runs")
        model = train_fn(seqs, fit_ids, scaler, seed=seed + fold, **train_kw)

        # Shrinkage strength from the held-out training runners
        r = _run_summary(_scored_steps(seqs, predict_fn(model, seqs, list(lam_meta.index), scaler), meta))
        g = r.groupby("user_id")["resid"]
        within_var = (r["resid"] - g.transform("mean")).var()
        between_var = g.mean().var() - within_var * (1 / g.size()).mean()
        lam = within_var / between_var
        settings.append({"fold": fold, "lambda": lam})

        # Test runners: history pool and test runs
        te_ids = list(meta.index[(meta["test_fold"] == fold) & (meta["pos"] < history_pool + m_test)])
        te = _scored_steps(seqs, predict_fn(model, seqs, te_ids, scaler), meta)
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
