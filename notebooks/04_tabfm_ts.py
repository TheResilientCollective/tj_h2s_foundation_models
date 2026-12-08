# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "pandas>=2.2",
#     "pyarrow",
#     "matplotlib",
#     "scipy",
#     "requests",
#     "tzdata",
#     "tsfm_h2s @ https://raw.githubusercontent.com/TheResilientCollective/tj_h2s_foundation_models/main/wheels/tsfm_h2s-0.1.0-py3-none-any.whl",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd

    from tsfm_h2s import backtest, compare, data, metrics, plots
    from tsfm_h2s.models import HourOfDayClimatology

    return (
        HourOfDayClimatology,
        backtest,
        compare,
        data,
        metrics,
        mo,
        pd,
        plots,
    )


@app.cell
def _(mo):
    mo.md("""
    # 04 · TabPFN-TS, zero-shot

    The `tabfm-ts` adapter runs TabPFN-TS locally with TabPFN's v3.5
    checkpoint. The first run downloads the checkpoint and needs network
    access; later runs use the local cache.

    * Each H2S target is forecast independently, so stations do not inform
      one another in multivariate modes.
    * In covariate modes, known-future weather can use archived forecasts;
      past-only covariates are extended by holding their last observed value
      constant through the horizon (a leakage-safe persistence approximation).
    * Local backtests pass the actual UTC context and forecast timestamps.

    Use a small number of origins for an initial run. Saved runs are available
    in `05_leaderboard`.
    """)
    return


@app.cell
def _(data):
    panel = data.fill_covariates(data.to_panel(data.load_obs()))
    validation = data.load_validation_store()
    return panel, validation


@app.cell
def _(mo):
    mode = mo.ui.dropdown(
        ["univariate", "covariates", "multivariate", "multivariate_covariates"],
        value="covariates",
        label="mode",
    )
    context = mo.ui.dropdown(["512", "2048", "8192"], value="2048", label="context (h)")
    transform = mo.ui.dropdown(["log1p", "none"], value="log1p", label="target transform")
    n_origins = mo.ui.slider(1, 711, value=20, step=1, label="production origins (latest N)")
    weather = mo.ui.dropdown(["forecast", "oracle"], value="forecast", label="horizon weather")
    batch_size = mo.ui.dropdown(["1", "4", "8"], value="1", label="origin batch size")
    device = mo.ui.dropdown(["cpu", "cuda"], value="cpu", label="device")
    go = mo.ui.run_button(label="Run slice")
    mo.vstack([
        mo.hstack([mode, context, transform]),
        mo.hstack([n_origins, weather, batch_size, device, go]),
    ])
    return batch_size, context, device, go, mode, n_origins, transform, weather


@app.cell
def _(device, go, mo):
    mo.stop(not go.value, mo.md("Choose a configuration and press **Run slice**."))
    from tsfm_h2s.models.tabfm_ts import TabFMTS

    model = TabFMTS(device=device.value)
    return (model,)


@app.cell
def _(
    HourOfDayClimatology,
    backtest,
    batch_size,
    compare,
    context,
    data,
    model,
    mode,
    n_origins,
    panel,
    pd,
    transform,
    validation,
    weather,
):
    origins = backtest.production_origins(validation)[-n_origins.value :]
    cfg = backtest.BacktestConfig(
        mode=mode.value,
        context_length=int(context.value),
        transform=transform.value,
        weather=weather.value,
        batch_size=int(batch_size.value),
    )
    weather_forecast = None
    if "covariates" in mode.value and weather.value == "forecast":
        weather_forecast = data.forecast_weather_for_origins(origins)
    run = backtest.run_backtest(
        model, panel, origins, cfg, weather_forecast=weather_forecast, progress=False
    )
    clim = backtest.run_backtest(
        HourOfDayClimatology(), panel, origins, backtest.BacktestConfig(), progress=False
    )
    ref = backtest.production_reference(validation, "lean")
    slice_runs = pd.concat([run, clim, ref[ref["origin"].isin(origins)]], ignore_index=True)
    slice_runs["label"] = compare.label(slice_runs)
    slice_runs = compare.paired(slice_runs)
    return (slice_runs,)


@app.cell
def _(metrics, mo, slice_runs):
    _cols = [
        "label", "product", "n", "mae", "spearman", "mean_cost", "n_ge10", "recall10",
        "auc10", "brier10", "n_ge30", "auc30",
    ]
    mo.ui.table(metrics.summarize(slice_runs, by=["label", "product"])[_cols].round(3), selection=None)
    return


@app.cell
def _(mo, slice_runs):
    _peaks = (
        slice_runs.groupby(["origin", "station"])["actual_h2s"]
        .max()
        .sort_values(ascending=False)
        .head(15)
        .reset_index()
    )
    event = mo.ui.dropdown(
        {
            f"{r.origin:%Y-%m-%d %H}Z · {r.station} · peak {r.actual_h2s:.0f} ppb": (r.origin, r.station)
            for r in _peaks.itertuples()
        },
        label="largest events in slice",
    )
    event
    return (event,)


@app.cell
def _(event, mo, panel, plots, slice_runs):
    mo.stop(event.value is None)
    plots.fan_chart(slice_runs, panel, *event.value).figure
    return


if __name__ == "__main__":
    app.run()