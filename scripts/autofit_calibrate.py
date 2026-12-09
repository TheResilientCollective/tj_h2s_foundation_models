"""Recalibrate Autofit exceedance probabilities on backtest outcomes (leave-one-month-out check).

Usage: python scripts/autofit_calibrate.py <modeldata.parquet> <backtest_r2_dir> <hourly ids> <night ids>
Writes <dir>/calibrators.json (Platt on logit: a, b per level and kind) and prints before/after Brier/AUC.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from autofit_backtest import KS, SITE, TZ  # noqa: E402


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p)).reshape(-1, 1)


def platt(p, y):
    m = LogisticRegression(C=1e6).fit(logit(p), y)  # unregularised: two parameters only
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def apply(ab, p):
    return 1 / (1 + np.exp(-(ab[0] * logit(p)[:, 0] + ab[1])))


def loo(groups, p, y):
    out = np.full(len(y), np.nan)
    for g in np.unique(groups):
        te = groups == g
        if y[~te].sum() < 3 or y[~te].sum() == (~te).sum():
            continue
        out[te] = apply(platt(p[~te], y[~te]), p[te])
    return out


def report(name, y, raw, cal, grp):
    m = ~np.isnan(cal)
    f = lambda p: (round(np.mean((p[m] - y[m]) ** 2), 4), round(roc_auc_score(y[m], p[m]), 3))
    print(f"{name}: n={m.sum()} pos={int(y[m].sum())}  raw brier/auc {f(raw)}  calibrated(LOMO) {f(cal)}  "
          f"mean pred raw {raw[m].mean():.3f} cal {cal[m].mean():.3f} obs {y[m].mean():.3f}")


def main(model_pq, d, hids, nids):
    d = Path(d)
    obs = pd.read_parquet(model_pq)
    obs = obs[obs.site_name == SITE].set_index("time").sort_index()
    cal = {"hourly": {}, "night": {}}
    h = pd.read_csv(d / "bt_hourly_forecast.csv")[["time", "origin", "lead"]]
    h["time"] = pd.to_datetime(h.time, utc=True).dt.tz_convert(TZ)
    h["H2S"] = obs.H2S.reindex(h.time).to_numpy()
    for k, sid in zip(KS, hids):
        h[f"p{k}"] = pd.read_csv(d / f"bt_hourly_forecast_pred_{sid}.csv")["proba_1"].to_numpy()
    h = h.dropna(subset=["H2S"])
    grp = h.time.dt.strftime("%Y-%m").to_numpy()
    for k in KS:
        y, p = (h.H2S > k).astype(int).to_numpy(), h[f"p{k}"].to_numpy()
        report(f"hourly >{k}", y, p, loo(grp, p, y), grp)
        cal["hourly"][k] = platt(p, y)
    n = pd.read_csv(d / "bt_night_scores.csv")
    ngrp = n.astro_day_date.astype(str).str[:7].to_numpy()
    for k in KS:
        y = (n.max_h2s > k).astype(int).to_numpy()
        for col in (f"night{k}", f"max{k}"):
            p = n[col].to_numpy()
            report(f"night >{k} from {col}", y, p, loo(ngrp, p, y), ngrp)
            cal["night"][col] = platt(p, y)
    (d / "calibrators.json").write_text(json.dumps(cal, indent=1))
    print(json.dumps(cal))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4].split(","))
