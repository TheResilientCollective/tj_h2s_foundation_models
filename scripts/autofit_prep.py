"""Training tables for the Autofit exceedance models, cut off before the backtest.

hourly: one row per site-hour, targets exceed5/10/30 (same columns as data/autofit/h2s_train_folds.csv).
night:  one row per site-night (sunset to next sunrise), targets = highest H2S that night > k.

Usage: python scripts/autofit_prep.py <modeldata_h2s_nofill.parquet> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TZ = "America/Los_Angeles"
CUTOFF = pd.Timestamp("2026-06-28", tz=TZ)  # first day of the weather-forecast archive
VAL_START = pd.Timestamp("2025-12-01", tz=TZ)
FOCUS = "NESTOR - BES"
KS = (5, 10, 30)
MIN_FRAC = 0.75  # share of a night's hours that must be measured

# hourly weather/tide columns present in the forecast file; night features aggregate these
WX = ["temperature_2m", "relative_humidity_2m", "dewpoint_2m", "precipitation", "wind_speed_10m",
      "wind_gusts_10m", "surface_pressure", "cloud_cover", "tide_height"]
PLANT = ["sbiwtp_flow_mgd", "sbiwtp_anomaly", "sbiwtp_deficit"]  # daily constants


def longest_run(v):
    """Longest run of consecutive True in a boolean array."""
    best = cur = 0
    for x in v:
        cur = cur + 1 if x else 0
        best = max(best, cur)
    return best


def night_features(h: pd.DataFrame) -> pd.DataFrame:
    """h: hourly rows with site_name, astro_day_date, is_night, WX, wind_direction_10m, PLANT, solar columns.
    Returns one row per (site_name, astro_day_date) built only from that night's hours."""
    n = h[h.is_night == 1].copy()
    rad = np.deg2rad(n.wind_direction_10m)
    n["u"], n["v"] = np.sin(rad) * n.wind_speed_10m, np.cos(rad) * n.wind_speed_10m
    n["calm"] = (n.wind_speed_10m < 2).astype(float)
    sector = (np.round(n.wind_direction_10m / 45) % 8).astype(int)
    for s in range(8):
        n[f"sec{s}"] = (sector == s).astype(float)
    n["early"] = n.hours_since_sunset < 4
    n["stable"] = (n.stable_atm == 1)
    n["dep"] = n.temperature_2m - n.dewpoint_2m  # dewpoint depression: small = near saturation
    n["defic"] = (n.sbiwtp_deficit > 0).astype(float)
    g = n.groupby(["site_name", "astro_day_date"])
    out = g[WX].agg(["mean", "min", "max"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["n_hours"] = g.size()
    out["night_length_hours"] = g.night_length_hours.first()
    out["doy_sin"], out["doy_cos"] = g.doy_sin.first(), g.doy_cos.first()
    out["u_mean"], out["v_mean"] = g.u.mean(), g.v.mean()
    out["calm_share"] = g.calm.mean()
    for s in range(8):
        out[f"sector{s}_share"] = g[f"sec{s}"].mean()
    out["wind_speed_early_mean"] = n[n.early].groupby(["site_name", "astro_day_date"]).wind_speed_10m.mean()
    out["tide_range"] = out.tide_height_max - out.tide_height_min
    for c in PLANT:
        out[c] = g[c].mean()
    out["start"] = g.time.min()
    # night-length aggregates a forecaster can see: stable air, calm air, temperature, plant below its maximum
    out["stable_hours"] = g.stable.sum()
    out["stable_share"] = g.stable.mean()
    out["stable_longest_run"] = g.stable.apply(lambda v: longest_run(v.to_numpy()))
    out["stable_early_hours"] = n[n.early].groupby(["site_name", "astro_day_date"]).stable.sum()
    out["calm_hours"] = g.calm.sum()
    out["calm_longest_run"] = g.calm.apply(lambda v: longest_run(v.to_numpy() == 1))
    out["temp_drop"] = g.temperature_2m.first() - out.temperature_2m_min
    out["dewpoint_depression_min"] = g.dep.min()
    out["precip_sum"] = g.precipitation.sum()
    out["deficit_mean"] = g.sbiwtp_deficit.mean()
    out["deficit_hours_share"] = g.defic.mean()
    return out.reset_index()


def main(src: str, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    a = pd.read_parquet(src)
    a = a[a.time < CUTOFF].copy()
    nes = a.site_name == FOCUS

    # hourly: fold 0 = Nestor validation window, -1 = everything earlier; other sites inside the window are left out
    lab = a.dropna(subset=["H2S"])
    h = lab[(lab.time < VAL_START) | (lab.site_name == FOCUS)].copy()
    h["fold"] = (h.time >= VAL_START).astype(int) - 1
    for k in KS:
        h[f"exceed{k}"] = (h.H2S > k).astype(int)
        h.drop(columns=[f"exceed{j}" for j in KS if j != k and f"exceed{j}" in h]).to_csv(
            out / f"hourly_exceed{k}.csv", index=False)
    print("hourly rows", len(h), "val rows", (h.fold == 0).sum(), {k: int(h[f"exceed{k}"][h.fold == 0].sum()) for k in KS})

    # night: label from measured hours only
    nf = night_features(a)
    m = a[(a.is_night == 1) & a.H2S.notna()]
    meas = m.groupby(["site_name", "astro_day_date"]).H2S.agg(["max", "size"])
    for k in (5, 10, 20, 30):  # hours above k in the night, measured hours only
        meas[f"hours_gt{k}"] = (m.H2S > k).groupby([m.site_name, m.astro_day_date]).sum()
    nf = nf.merge(meas, left_on=["site_name", "astro_day_date"], right_index=True)
    nf = nf[nf["size"] >= MIN_FRAC * nf.n_hours].rename(columns={"max": "night_max_h2s"}).drop(columns="size")
    nf = nf.sort_values(["site_name", "start"])
    for c in ("night_max_h2s", "hours_gt5", "hours_gt10", "hours_gt20", "hours_gt30"):  # last night's outcome, if it was the night before
        prev = nf.groupby("site_name")[c].shift()
        gap = nf.groupby("site_name").start.diff() <= pd.Timedelta(hours=36)
        nf[f"prev_{c}"] = prev.where(gap)
    nf = nf[(nf.start < VAL_START) | (nf.site_name == FOCUS)].copy()
    nf["fold"] = (nf.start >= VAL_START).astype(int) - 1
    for k in KS:
        nf[f"night_exceed{k}"] = (nf.night_max_h2s > k).astype(int)
    same_night = ["night_max_h2s", "astro_day_date", "n_hours", "hours_gt5", "hours_gt10", "hours_gt20", "hours_gt30"]
    prev = [c for c in nf if c.startswith("prev_")]
    for k in KS:
        d = nf.drop(columns=same_night + [f"night_exceed{j}" for j in KS if j != k]).assign(start=lambda d: d.start.astype(str))
        d.drop(columns=prev).to_csv(out / f"night_exceed{k}.csv", index=False)  # forecastable features only
        d.to_csv(out / f"night_exceed{k}_prev.csv", index=False)  # plus last night's measured outcome
    v = nf[nf.fold == 0]
    print("night rows", len(nf), "val nights", len(v), {k: int(v[f"night_exceed{k}"].sum()) for k in KS},
          "train positives", {k: int(nf[f"night_exceed{k}"][nf.fold < 0].sum()) for k in KS})


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
