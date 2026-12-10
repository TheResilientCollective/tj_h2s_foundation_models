# tj_h2s_foundation_models

Can time-series **foundation models** forecast hydrogen sulfide (H2S) in the
Tijuana River Valley? This repo backtests
[Mistral Timestral](https://github.com/mistralai/timestral),
[Google TimesFM 3.0](https://github.com/google-research/timesfm), and TabPFN-TS, zero-shot,
against simple baselines and the production per-station XGBoost models from
[`tj_h2s_prediction`](https://github.com/TheResilientCollective/tj_h2s_prediction),
on the **same forecast origins** and with the **same hazard rubric**.

See **[PLAN.md](PLAN.md)** for the question, protocol, model matrix and go/no-go criteria.

## Layout

```
PLAN.md                          experiment design + decision criteria
src/tsfm_h2s/
  data.py                        public S3 loaders (obs + covariates, production validation store)
  backtest.py                    rolling-origin harness (leads 1-24, production run_ts semantics)
  metrics.py                     P(>k) from quantiles, asymmetric rubric, recall/FAR/AUC/Brier, bootstrap
  compare.py                     load results/*.parquet, paired alignment
  plots.py                       fan charts, skill-by-lead, reliability
  models/                        baselines + Timestral + TimesFM + TabPFN-TS adapters
scripts/run_backtest.py          CLI: one model/config -> results/<tag>.parquet
notebooks/                       marimo notebooks (plain .py, git-friendly)
  00_data_tour.py                coverage, heavy tail, diurnal cycle, seasonality
  01_baselines.py                baselines vs production XGBoost on production origins
  02_timestral.py                interactive Timestral slices (size/mode/context)
  03_timesfm.py                  interactive TimesFM slices
  04_leaderboard.py              paired leaderboard, reliability, bootstrap vs XGBoost, event case studies
colab/run_backtest_colab.ipynb   GPU runner for the heavy configs -> results to Google Drive
tests/                           leakage guard, baselines, P(>k), rubric parity
```

## Quickstart


```bash
uv sync          # includes Timestral, TimesFM and TabPFN-TS
uv run pytest

# notebooks
uv run marimo edit notebooks/00_data_tour.py

# full runs (write results/*.parquet, then open 04_leaderboard)
uv run python scripts/run_backtest.py --model climatology
uv run python scripts/run_backtest.py --model timestral-5M --mode covariates --weather forecast
uv run python scripts/run_backtest.py --model timesfm --mode covariates --device cuda
uv run python scripts/run_backtest.py --model tabfm-ts --mode covariates --weather forecast
uv run python scripts/run_backtest.py --model thinking-ts --mode covariates --weather forecast  # API, needs TABPFN_TOKEN
uv run python scripts/run_backtest.py --model timestral-28M --origins extended --start 2025-10-01
```

On Linux without a GPU, add
`--index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu`
to `uv pip install` to avoid pulling CUDA wheels.

Heavy configurations (Timestral-123M/209M, TimesFM full backtests, 8k contexts)
run in Colab: open `colab/run_backtest_colab.ipynb`, choose a GPU runtime, and
add a `GH_TOKEN` secret. Copy the parquet files from Drive into `results/`
locally to include them in the leaderboard.

## TabPFN-TS

The `tabfm-ts` adapter uses local inference with TabPFN's pinned v3.5 regressor
checkpoint. The first run downloads the checkpoint into TabPFN's cache, so it
requires network access; subsequent runs can use the cached checkpoint. Direct
adapter calls without timestamps use a synthetic UTC hourly calendar, while
backtests pass the actual UTC context and forecast timestamps.

TabPFN-TS handles each target series independently. A multivariate backtest
packages stations together for the harness but does not model cross-station
interactions. In covariate modes, past-only inputs (such as flow) are made
available over the forecast horizon by repeating their last context value.
This is a leakage-safe persistence approximation, not a future observation or
a forecast of those covariates.

## Data

Everything comes from the public `resilentpublic` bucket. No credentials are
needed. Files are cached in `data/`.

* `latest/tijuana/forecast_data/modeldata_h2s_nofill.parquet`: hourly H2S + weather/tide/flow/SBIWTP, 3 stations, 2023-11 → present
* `tijuana/forecast/validation_store/validation.parquet`: production XGBoost products (Lean/Evidence, leads 1–24) joined to measured H2S, 2026-06-28 → present
* `tijuana/weather/output/forecast_15min/all/forecast_15min.parquet`: the **current** Open-Meteo forecast (past 24 h + next 24 h), read by `data.load_latest_forecast()` for live / forward runs. It is overwritten every run.
* `tijuana/weather/raw/forecast_15min/forecast_15min_<issued>.json`: the only **history** of past forecasts (roughly hourly since 2026-04-10). `--weather forecast` uses the issuance available at each origin for the horizon covariates. Many files are truncated inside the unused `weather_code` array; the loader repairs those. Parsed issuances are cached as parquet in `data/forecast_archive/`. Both sources give the same values to float32 rounding.
* The context window always uses observed weather from modeldata.

## Licensing notes

* Timestral: code Apache-2.0; weights are Modified MIT (see the HF model card).
* TimesFM 3.0: code Apache-2.0; **self-hosted weights are non-commercial /
  non-production**. Research use only here. For production, use BigQuery ML or
  the Apache-2.0 TimesFM 2.5 weights.
