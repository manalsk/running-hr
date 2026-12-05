"""Learning-curve experiment: population, personal and hybrid methods on unseen runners."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def shrinkage_settings(r, users, speed):
    """Lambda (level) and tau² (speed slope) from out-of-sample population errors r on training runs."""
    g = r.groupby(users)
    within_var = (r - g.transform("mean")).var()                       # run-to-run
    between_var = g.mean().var() - within_var * (1 / g.size()).mean()  # runner-to-runner
    lam = within_var / between_var

    keep = g.transform("size") >= 20                                   # runners with 20+ runs
    spd_c = (speed - speed.groupby(users).transform("mean"))[keep]
    sxx = (spd_c ** 2).groupby(users[keep]).sum()
    slopes = (spd_c * r[keep]).groupby(users[keep]).sum() / sxx
    tau2 = max(slopes.var() - (within_var / sxx).mean(), 0)            # true spread minus noise
    return within_var, lam, tau2


def run_experiment(f, features, target, make_model, k_values,
                   history_pool=20, m_test=10, n_folds=5, inner_folds=5,
                   test_runs="next", history="first"):
    """All methods for every test fold and k. Returns per-runner MAE and per-fold settings.

    test_runs: "next" = the m_test runs right after the history pool (main design);
               "last" = each test runner's final m_test runs (sensitivity check).

    history:   "first" = the runner's first k runs (main design);
               "recent" = the k runs right before the history pool ends (runs 21-k to 20).
    """
    rows, settings = [], []
    for fold in range(n_folds):
        train = f[f["test_fold"] != fold]
        runners_f = f[f["test_fold"] == fold]
        hist = runners_f[runners_f["pos"] < history_pool]
        if test_runs == "next":
            test = runners_f[runners_f["pos"].between(history_pool, history_pool + m_test - 1)]
        else:
            n_runs = runners_f.groupby("user_id")["pos"].transform("max") + 1
            test = runners_f[runners_f["pos"] >= n_runs - m_test]

        med = train["gain_per_km"].median()
        X = lambda df: df[features].fillna({"gain_per_km": med})

        # Methods 0 and 1
        global_mean = train[target].mean()
        pop = make_model().fit(X(train), train[target])
        pred_pop = pd.Series(pop.predict(X(test)), index=test.index)
        resid_hist = hist[target] - pop.predict(X(hist))

        # Out-of-sample errors on training runs (inner folds by runner) for lambda and tau²
        r = pd.Series(np.nan, index=train.index)
        for tr, va in GroupKFold(inner_folds).split(train, groups=train["user_id"]):
            m = make_model().fit(X(train.iloc[tr]), train[target].iloc[tr])
            r.iloc[va] = train[target].iloc[va] - m.predict(X(train.iloc[va]))
        within_var, lam, tau2 = shrinkage_settings(r, train["user_id"], train["moving_speed_kmh"])
        settings.append({"fold": fold, "lambda": lam, "tau2": tau2})

        for k in k_values:
            if history == "first":
                first_k = hist["pos"] < k
            else:
                first_k = (hist["pos"] >= history_pool - k) & (k > 0)
            hk = hist[first_k]

            # Method 2: personal mean
            personal = hk.groupby("user_id")[target].mean()

            # Method 3: personal straight line HR = a + b * speed
            def line_pred(u):
                h, t = hk[hk["user_id"] == u], test[test["user_id"] == u]
                if len(h) < 3 or h["moving_speed_kmh"].std() < 0.1:
                    fallback = h[target].mean() if len(h) else global_mean
                    return pd.Series(fallback, index=t.index)
                b, a = np.polyfit(h["moving_speed_kmh"], h[target], 1)
                return a + b * t["moving_speed_kmh"]
            pred_line = pd.concat([line_pred(u) for u in test["user_id"].unique()])

            # Methods 4-6: level offset and shrunk personal speed slope
            offset = test["user_id"].map(resid_hist[first_k].groupby(hist["user_id"]).mean()).fillna(0)
            mean_spd = hk.groupby("user_id")["moving_speed_kmh"].mean()
            spd_c = hk["moving_speed_kmh"] - hk["user_id"].map(mean_spd)
            sxx_k = (spd_c ** 2).groupby(hk["user_id"]).sum()
            b_k = ((spd_c * resid_hist[first_k]).groupby(hk["user_id"]).sum() / sxx_k).fillna(0)
            w_slope = (tau2 / (tau2 + within_var / sxx_k)).fillna(0)
            slope_adj = (test["user_id"].map(w_slope * b_k)
                         * (test["moving_speed_kmh"] - test["user_id"].map(mean_spd))).fillna(0)

            preds = {
                "global_mean": global_mean,
                "population": pred_pop,
                "personal_mean": test["user_id"].map(personal).fillna(global_mean),
                "personal_model": pred_line,
                "offset": pred_pop + offset,
                "shrinkage": pred_pop + offset * k / (k + lam),
                "shrinkage_slope": pred_pop + offset * k / (k + lam) + slope_adj,
            }
            err = pd.DataFrame({name: (test[target] - p).abs() for name, p in preds.items()})
            err["user_id"] = test["user_id"]
            per_runner = err.groupby("user_id").mean()
            per_runner["k"], per_runner["fold"] = k, fold
            rows.append(per_runner)

    return pd.concat(rows).reset_index(), pd.DataFrame(settings)
