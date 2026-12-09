"""Backtest the Autofit exceedance models against archived weather forecasts (Nestor - BES).

  build  <modeldata.parquet> <forecast_15min_template.parquet> <data_dir> <out_dir>
      writes bt_hourly_{forecast,oracle}.csv (one row per origin x lead, all model columns)
  score  <modeldata.parquet> <out_dir> <hourly5,10,30 session ids> <night5,10,30 session ids>
      reads predictions written by `autofit predict` (bt_*_pred_<id>.csv) and prints metrics

Settings (same idea as the repo's `--weather forecast`): the six archived fields come from the forecast, gusts are
estimated from forecast wind, pressure/cloud/plant columns persist from the last observed hour, tide and sun are
deterministic. `oracle` uses observed values everywhere: the gap is the cost of forecast weather.
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TZ = "America/Los_Angeles"
SITE = "NESTOR - BES"
MIN_GAP_H = 4  # minimum hours between forecast origins
LEADS = range(1, 25)
FC = ["temperature_2m", "relative_humidity_2m", "dewpoint_2m", "precipitation", "wind_speed_10m"]
PERSIST = ["surface_pressure", "cloud_cover", "sbiwtp_flow_mgd", "sbiwtp_anomaly", "sbiwtp_deficit",
           "sbiwtp_hourly_mgd", "sbiwtp_sli", "Flow (m^3/s)--Border", "flow_lag_6h", "flow_rolling_24h"]
KS = (5, 10, 30)
sys.path.insert(0, str(Path(__file__).parent))
from autofit_prep import MIN_FRAC, night_features  # noqa: E402


def sector(deg):
    return (np.round(np.asarray(deg) / 45) % 8).astype(int)


def prev_outcomes(o):
    """Last night's measured outcome, keyed by the date of the night after it (same columns as autofit_prep)."""
    n = o[o.is_night == 1]
    m = n[n.H2S.notna()]
    g = m.groupby("astro_day_date")
    p = pd.DataFrame({"prev_night_max_h2s": g.H2S.max(), "size": g.size()})
    for k in (5, 10, 20, 30):
        p[f"prev_hours_gt{k}"] = (m.H2S > k).groupby(m.astro_day_date).sum()
    p = p[p["size"] >= MIN_FRAC * n.groupby("astro_day_date").size().reindex(p.index)].drop(columns="size")
    p.index = pd.to_datetime(p.index) + pd.Timedelta(days=1)
    return p


def build(model_pq, template_pq, data_dir, out_dir):
    obs = pd.read_parquet(model_pq)
    obs = obs[obs.site_name == SITE].sort_values("time").set_index("time")
    cols = [c for c in pd.read_parquet(template_pq).columns if c in obs.columns] + ["site_name"]
    cols = list(dict.fromkeys(cols))
    cat = obs.groupby("wind_direction_categorical").wind_direction_categorical_encoded.first().to_dict()
    names = {s: n for s, n in zip(sector(obs.wind_direction_10m), obs.wind_direction_categorical)}
    # gust ~ a * speed^b, fit on observed data
    m = (obs.wind_speed_10m > 0.5) & (obs.wind_gusts_10m > 0.5)
    b, a = np.polyfit(np.log(obs.wind_speed_10m[m]), np.log(obs.wind_gusts_10m[m]), 1)

    files = sorted(glob.glob(f"{data_dir}/forecast_archive/*.parquet"))
    rows = {"forecast": [], "oracle": []}
    last_kept = None
    for f in files:
        issued = pd.to_datetime(f.split("/")[-1][:15], format="%Y%m%dT%H%M%S", utc=True)
        if last_kept is not None and issued - last_kept < pd.Timedelta(hours=MIN_GAP_H):
            continue  # thin the ~15 issuances/day to origins at least MIN_GAP_H apart
        fc = pd.read_parquet(f)
        fc = fc[fc.station == SITE].set_index(fc[fc.station == SITE].time.dt.tz_convert(TZ)).sort_index()
        t0 = issued.floor("h").tz_convert(TZ)
        targets = [t0 + pd.Timedelta(hours=L - 1) for L in LEADS]
        ctx = pd.date_range(t0 - pd.Timedelta(hours=10), periods=10 + 24, freq="h")
        if not all(t in fc.index for t in targets) or not all(t in obs.index for t in targets):
            continue
        last_kept = issued
        for mode in rows:
            s = obs.reindex(ctx)[["temperature_2m", "relative_humidity_2m", "dewpoint_2m", "precipitation",
                                  "wind_speed_10m", "wind_direction_10m", "wind_direction_sin",
                                  "wind_direction_cos", "wind_gusts_10m"]].copy()
            if mode == "forecast":
                fut = ctx >= t0
                for c in FC + ["wind_direction_sin", "wind_direction_cos"]:
                    s.loc[fut, c] = fc.reindex(ctx[fut])[c].to_numpy()
                s.loc[fut, "wind_direction_10m"] = (np.rad2deg(np.arctan2(s.wind_direction_sin[fut],
                                                                         s.wind_direction_cos[fut])) % 360)
                s.loc[fut, "wind_gusts_10m"] = np.exp(a) * np.clip(s.wind_speed_10m[fut], 0.1, None) ** b
            wd = s.wind_speed_10m
            last = obs.loc[:t0 - pd.Timedelta(hours=1)].iloc[-1]
            d = obs.reindex(targets)[cols].copy()
            d["time"] = targets
            for c in ["temperature_2m", "relative_humidity_2m", "dewpoint_2m", "precipitation", "wind_speed_10m",
                      "wind_direction_10m", "wind_direction_sin", "wind_direction_cos", "wind_gusts_10m"]:
                d[c] = s.loc[targets, c].to_numpy()
            for h in (2, 3, 4):
                d[f"wind_speed_10m_avg_{h}h"] = wd.rolling(h, min_periods=1).mean().loc[targets].to_numpy()
                d[f"wind_gusts_10m_max_{h}h"] = s.wind_gusts_10m.rolling(h, min_periods=1).max().loc[targets].to_numpy()
            for lag in (6, 9):
                for c in ("sin", "cos"):
                    d[f"wind_direction_{c}_lag_{lag}h"] = (
                        s[f"wind_direction_{c}"].shift(lag).loc[targets].to_numpy())
            d["wind_temp_interaction"] = d.wind_speed_10m * d.temperature_2m
            d["humidity_temp_interaction"] = d.relative_humidity_2m * d.temperature_2m
            d["wind_direction_categorical"] = [names[x] for x in sector(d.wind_direction_10m)]
            d["wind_direction_categorical_encoded"] = d.wind_direction_categorical.map(cat)
            d["stable_atm"] = ((d.is_night == 1) & (d.wind_speed_10m < 5)).astype(int)
            wdir = d.wind_direction_10m
            d["source_regime"] = np.where(d.is_night != 1, 0, np.where((wdir >= 22.5) & (wdir < 135), 1,
                                                                       np.where((wdir >= 135) & (wdir < 247.5), 3, 2)))
            if mode == "forecast":
                for c in PERSIST:
                    d[c] = last[c]
                d["sbiwtp_flow_x_temp"] = d.sbiwtp_flow_mgd * d.temperature_2m
            d["origin"] = issued
            d["lead"] = list(LEADS)
            rows[mode].append(d)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frames = {mode: pd.concat(r, ignore_index=True) for mode, r in rows.items()}

    # one origin per night: the latest origin at least 6 h before sunset that covers >= 90% of the night's hours
    o = obs.reset_index()
    nlen = o[o.is_night == 1].groupby("astro_day_date").size()
    meas = o[(o.is_night == 1) & o.H2S.notna()].groupby("astro_day_date").size()
    sunset = o.groupby("astro_day_date").sunset.first()
    f = frames["forecast"]
    f["origin_ts"] = pd.to_datetime(f.origin, utc=True)
    sel = {}
    for date, g in f[f.is_night == 1].groupby("astro_day_date"):
        cand = g[g.origin_ts <= sunset[date] - pd.Timedelta(hours=6)]
        if cand.empty or meas.get(date, 0) < MIN_FRAC * nlen[date]:
            continue
        og = cand.origin_ts.max()
        if (g.origin_ts == og).sum() >= 0.9 * nlen[date]:
            sel[date] = og
    pd.DataFrame({"astro_day_date": list(sel), "origin": [str(v) for v in sel.values()]}).to_csv(
        out / "bt_night_selection.csv", index=False)
    nf = pd.concat([night_features(f[(f.origin_ts == og) & (f.astro_day_date == d)]) for d, og in sel.items()])
    no = night_features(o[o.astro_day_date.isin(list(sel))])
    prev = prev_outcomes(o)
    for name, df in (("forecast", nf), ("oracle", no)):
        df = df.copy()
        df = df.join(prev, on=pd.to_datetime(df.astro_day_date))
        df["start"] = df.start.astype(str)
        df.to_csv(out / f"bt_night_{name}.csv", index=False)
        print("night", name, df.shape)
    for mode, df in frames.items():
        df = df.drop(columns="origin_ts", errors="ignore")
        df["time"] = df.time.astype(str)
        df["origin"] = df.origin.astype(str)
        df.to_csv(out / f"bt_hourly_{mode}.csv", index=False)
        print(mode, df.shape, "origins", df.origin.nunique())


def metrics(y, p, base):
    from sklearn.metrics import roc_auc_score
    y, p = np.asarray(y), np.asarray(p)
    auc = roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan
    return dict(n=len(y), pos=int(y.sum()), auc=round(auc, 3), brier=round(np.mean((p - y) ** 2), 4),
                brier_climatology=round(np.mean((base - y) ** 2), 4))


def reliability(y, p, edges=(0, .02, .05, .1, .2, .4, 1.0001)):
    b = pd.cut(pd.Series(p), edges, right=False)
    return (pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "b": b}).groupby("b", observed=True)
            .agg(n=("y", "size"), mean_pred=("p", "mean"), observed=("y", "mean")).round(3))


def score(model_pq, out_dir, hourly_ids, night_ids):
    out = Path(out_dir)
    obs = pd.read_parquet(model_pq)
    obs = obs[obs.site_name == SITE].set_index("time").sort_index()
    train = obs[obs.index < pd.Timestamp("2026-06-28", tz=TZ)].H2S.dropna()
    base = {k: float((train > k).mean()) for k in KS}
    res = []
    hourly = {}
    for mode in ("forecast", "oracle"):
        d = pd.read_csv(out / f"bt_hourly_{mode}.csv")[["time", "origin", "lead", "is_night", "astro_day_date"]]
        d["time"] = pd.to_datetime(d.time, utc=True).dt.tz_convert(TZ)
        d["H2S"] = obs.H2S.reindex(d.time).to_numpy()
        for k, sid in zip(KS, hourly_ids):
            d[f"p{k}"] = pd.read_csv(out / f"bt_hourly_{mode}_pred_{sid}.csv")["proba_1"].to_numpy()
        hourly[mode] = d
        lab = d.dropna(subset=["H2S"])
        for k in KS:
            res.append(dict(level=f">{k}", kind="hourly", mode=mode, **metrics(lab.H2S > k, lab[f"p{k}"], base[k])))
            if mode == "forecast":
                print(f"\nHOURLY >{k} ppb, forecast weather: reliability"); print(reliability(lab.H2S > k, lab[f"p{k}"]))
        if mode == "forecast":
            for lo, hi in ((1, 6), (7, 12), (13, 24)):
                z = lab[lab.lead.between(lo, hi)]
                print(f"\nforecast mode, leads {lo}-{hi}:", {k: metrics(z.H2S > k, z[f"p{k}"], base[k])["auc"] for k in KS})

    # nights: label from observed night max (same rule as training); origin chosen in build
    sel = pd.read_csv(out / "bt_night_selection.csv")
    sel["origin"] = pd.to_datetime(sel.origin, utc=True)
    d = hourly["forecast"].copy()
    d["origin_ts"] = pd.to_datetime(d.origin, utc=True)
    meas = obs[(obs.is_night == 1) & obs.H2S.notna()].groupby("astro_day_date").H2S.max()
    meas.index = meas.index.astype(str)  # CSV round trip makes dates strings
    sel["astro_day_date"] = sel.astro_day_date.astype(str)
    night = sel.copy()
    night["max_h2s"] = meas.reindex(night.astro_day_date).to_numpy()
    assert night.max_h2s.notna().all(), "unlabelled nights in selection"
    d["astro_day_date"] = d.astro_day_date.astype(str)
    idx = {(r.astro_day_date, r.origin): d[(d.astro_day_date == r.astro_day_date) & (d.origin_ts == r.origin) &
                                             (d.is_night == 1)].index for r in sel.itertuples()}
    for k, sid in zip(KS, night_ids):
        pn = pd.read_csv(out / f"bt_night_forecast_pred_{sid}.csv")
        night[f"night{k}"] = night.astro_day_date.map(dict(zip(pn.astro_day_date, pn.proba_1)))
        ph = [hourly["forecast"].loc[idx[(r.astro_day_date, r.origin)], f"p{k}"] for r in sel.itertuples()]
        night[f"max{k}"] = [x.max() for x in ph]
        night[f"indep{k}"] = [1 - np.prod(1 - x) for x in ph]
        po = pd.read_csv(out / f"bt_night_oracle_pred_{sid}.csv")
        night[f"night_oracle{k}"] = night.astro_day_date.map(dict(zip(po.astro_day_date, po.proba_1)))
    night.to_csv(out / "bt_night_scores.csv", index=False)
    for k in KS:
        y = (night.max_h2s > k).astype(int)
        nbase = float((meas.loc[meas.index.isin(obs.astro_day_date.astype(str)) & (meas.index < "2026-06-28")] > k).mean())
        for col, name in ((f"night{k}", "night model"), (f"night_oracle{k}", "night model, observed weather"),
                          (f"max{k}", "hourly, highest hour"), (f"indep{k}", "hourly, independent hours")):
            m = night[col].notna()
            res.append(dict(level=f">{k}", kind="night", mode=name, **metrics(y[m], night[col][m], nbase)))
        print(f"\nNIGHT >{k} ppb, night model: reliability"); print(reliability(y, night[f"night{k}"].fillna(nbase)))
    r = pd.DataFrame(res)
    r.to_csv(out / "bt_scores.csv", index=False)
    print("\n", r.to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(*sys.argv[2:6])
    else:
        score(sys.argv[2], sys.argv[3], sys.argv[4].split(","), sys.argv[5].split(","))
