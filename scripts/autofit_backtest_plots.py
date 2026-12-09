"""Time-series plots of the Autofit backtest (Nestor, hourly models, archived-forecast weather).

Usage: python scripts/autofit_backtest_plots.py <modeldata.parquet> <backtest_r2_dir> <hourly ids> <out_dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from autofit_backtest import KS, SITE, TZ  # noqa: E402
from autofit_calibrate import apply  # noqa: E402


def main(model_pq, d, hids, out):
    d, out = Path(d), Path(out)
    out.mkdir(exist_ok=True)
    obs = pd.read_parquet(model_pq)
    obs = obs[obs.site_name == SITE].set_index("time").sort_index()
    cal = json.loads((d / "calibrators.json").read_text())["hourly"]
    h = pd.read_csv(d / "bt_hourly_forecast.csv")[["time", "lead"]]
    h["time"] = pd.to_datetime(h.time, utc=True).dt.tz_convert(TZ)
    for k, sid in zip(KS, hids):
        h[f"p{k}"] = pd.read_csv(d / f"bt_hourly_forecast_pred_{sid}.csv")["proba_1"].to_numpy()
        h[f"c{k}"] = apply(cal[str(k)], h[f"p{k}"].to_numpy())
    h["H2S"] = obs.H2S.reindex(h.time).to_numpy()
    base = {k: float((obs[obs.index < pd.Timestamp("2026-06-28", tz=TZ)].H2S.dropna() > k).mean()) for k in KS}
    best = h.sort_values("lead").drop_duplicates("time").set_index("time").sort_index()  # freshest forecast per hour
    best = best.reindex(pd.date_range(best.index.min(), best.index.max(), freq="h"))

    # 1. daily: observed max vs predicted max probability, one row per level
    fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    day = best.resample("D")
    for a, k in zip(ax, KS):
        a2 = a.twinx()
        a.bar(day.H2S.max().index, day.H2S.max(), width=0.9, color="#bbbbbb", label="observed daily max H2S (ppb)")
        a.axhline(k, color="k", lw=0.8, ls="--")
        a.set_ylabel("ppb"); a.set_title(f"> {k} ppb", loc="left", fontsize=10)
        a2.plot(day[f"p{k}"].max(), color="#d62728", lw=1.2, label="predicted, raw (daily max)")
        a2.plot(day[f"c{k}"].max(), color="#1f77b4", lw=1.2, label="predicted, recalibrated")
        a2.set_ylim(0, 1); a2.set_ylabel("probability")
        if k == KS[0]:
            l1, n1 = a.get_legend_handles_labels(); l2, n2 = a2.get_legend_handles_labels()
            a.legend(l1 + l2, n1 + n2, loc="upper left", fontsize=8, ncol=3)
    fig.suptitle("Nestor backtest: observed H2S vs predicted chance of exceedance (forecast issued <= 24 h ahead)")
    fig.tight_layout(); fig.savefig(out / "bt_daily.png", dpi=130); plt.close(fig)

    # 2. hourly zoom on the 14 days with most >5 ppb hours
    wk = (best.H2S > 5).rolling(24 * 14, min_periods=1).sum()
    end = wk.idxmax(); start = end - pd.Timedelta(days=14)
    z = best[start:end]
    fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    ax[0].plot(z.index, z.H2S, color="k", lw=1)
    for k, c in zip(KS, ("#fdae6b", "#e6550d", "#a63603")):
        ax[0].axhline(k, color=c, ls="--", lw=0.8, label=f"{k} ppb")
    ax[0].set_ylabel("observed H2S (ppb)"); ax[0].legend(fontsize=8)
    for k, c in zip(KS, ("#fdae6b", "#e6550d", "#a63603")):
        ax[1].plot(z.index, z[f"c{k}"], color=c, label=f"P(>{k}) recalibrated")
        ax[1].fill_between(z.index, 0, (z.H2S > k).astype(float) * 1.0, color=c, alpha=0.12, step="mid")
    ax[1].set_ylim(0, 1); ax[1].set_ylabel("probability (shaded = exceeded)"); ax[1].legend(fontsize=8)
    fig.suptitle(f"Hourly detail, {start:%d %b} to {end:%d %b %Y}")
    fig.tight_layout(); fig.savefig(out / "bt_hourly_zoom.png", dpi=130); plt.close(fig)

    # 3. weekly Brier: model vs always-climatology
    lab = best.dropna(subset=["H2S"])
    fig, ax = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    for a, k in zip(ax, KS):
        y = (lab.H2S > k).astype(float)
        w = pd.DataFrame({"raw": (lab[f"p{k}"] - y) ** 2, "cal": (lab[f"c{k}"] - y) ** 2,
                          "clim": (base[k] - y) ** 2}).resample("W").mean()
        a.plot(w.raw, color="#d62728", label="raw model"); a.plot(w.cal, color="#1f77b4", label="recalibrated")
        a.plot(w.clim, color="grey", ls="--", label="training base rate")
        a.set_title(f"> {k} ppb: weekly Brier (lower is better)", loc="left", fontsize=10)
        if k == KS[0]: a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "bt_weekly_brier.png", dpi=130); plt.close(fig)
    print("wrote", sorted(p.name for p in out.glob("bt_*.png")), "zoom", start, end)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4])
