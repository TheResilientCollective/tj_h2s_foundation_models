import numpy as np
import pandas as pd
import pytest

from tsfm_h2s import backtest
from tsfm_h2s.data import KNOWN_FUTURE_COVARIATES, PAST_ONLY_COVARIATES, STATIONS, TARGET
from tsfm_h2s.models import get_model, model_name
from tsfm_h2s.models.tabfm_ts import LEVELS, TabFMTS


def _panel(hours=24 * 10):
    idx = pd.date_range("2026-01-01", periods=hours, freq="h", tz="UTC")
    rng = np.random.default_rng(42)
    cols = [TARGET, *KNOWN_FUTURE_COVARIATES, *PAST_ONLY_COVARIATES]
    panel = {}
    for s in STATIONS:
        df = pd.DataFrame(rng.random((hours, len(cols))), index=idx, columns=cols).astype("float32")
        df[TARGET] = (1.0 + np.sin(np.arange(hours) * 2 * np.pi / 24) + rng.random(hours)).astype("float32")
        panel[s] = df
    return panel


def test_tabfm_ts_model_name():
    assert model_name("tabfm-ts") == "tabfm_ts"


@pytest.mark.parametrize("mode", ["univariate", "covariates"])
def test_tabfm_ts_backtest_integration(mode):
    model = get_model("tabfm-ts", device="cpu")
    assert model.name == model_name("tabfm-ts")

    panel = _panel()
    origin = panel[STATIONS[0]].index[24 * 6]
    cfg = backtest.BacktestConfig(
        mode=mode,
        context_length=64,
        stations=[STATIONS[0]],
    )
    out = backtest.run_backtest(model, panel, pd.DatetimeIndex([origin]), cfg, progress=False)
    assert len(out) == 24
    assert (out["model"] == "tabfm_ts").all()
    assert out["h2s_pred"].notna().all()
    assert (out["q0.01"] <= out["q0.5"]).all()
    assert (out["q0.5"] <= out["q0.99"]).all()
    assert ((out["p30"] >= 0) & (out["p30"] <= 1)).all()


def test_tabfm_ts_multivariate_shape():
    model = get_model("tabfm-ts", device="cpu")
    rng = np.random.default_rng(0)
    target = rng.random((2, 3, 64)).astype(np.float32)
    known = rng.random((2, 4, 64 + 24)).astype(np.float32)
    out = model.predict(target, horizon=24, known_covariates=known)
    assert out.shape == (2, 3, 24, len(model.quantile_levels))
    assert np.isfinite(out).all()


def test_tabfm_ts_adapter_uses_real_times_persists_past_covariates_and_orders_results():
    class CapturePipeline:
        def predict_df(self, context_df, future_df, quantiles):
            self.context_df = context_df
            self.future_df = future_df
            rows = list(future_df[["item_id", "timestamp"]].itertuples(index=False, name=None))
            rows.reverse()
            index = pd.MultiIndex.from_tuples(rows, names=["item_id", "timestamp"])
            values = [item_id * 1000 + timestamp.day * 10 + timestamp.hour for item_id, timestamp in rows]
            return pd.DataFrame({q: values for q in quantiles}, index=index)

    model = TabFMTS.__new__(TabFMTS)
    model.name = "tabfm_ts"
    model.quantile_levels = LEVELS
    model._quantiles = [float(q) for q in LEVELS]
    model.pipeline = CapturePipeline()

    target = np.zeros((2, 2, 3), dtype=np.float32)
    known = np.array([[[1, 2, 3, 4, 5]], [[6, 7, 8, 9, 10]]], dtype=np.float32)
    past = np.array([[[1, 2, 3]], [[np.nan, np.nan, np.nan]]], dtype=np.float32)
    context_times = [
        pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC"),
        pd.date_range("2026-02-01", periods=3, freq="h", tz="UTC"),
    ]
    horizon_times = [
        pd.date_range("2026-01-01 03:00", periods=2, freq="h", tz="UTC"),
        pd.date_range("2026-02-01 03:00", periods=2, freq="h", tz="UTC"),
    ]

    out = model.predict(
        target,
        horizon=2,
        past_covariates=past,
        known_covariates=known,
        context_times=context_times,
        horizon_times=horizon_times,
    )

    context_df = model.pipeline.context_df
    future_df = model.pipeline.future_df
    assert context_df.loc[context_df.item_id == 0, "timestamp"].tolist() == list(context_times[0].tz_localize(None))
    assert future_df.loc[future_df.item_id == 2, "timestamp"].tolist() == list(horizon_times[1].tz_localize(None))
    assert future_df.loc[future_df.item_id == 0, "cov_0"].tolist() == [4.0, 5.0]
    assert future_df.loc[future_df.item_id == 0, "cov_1"].tolist() == [3.0, 3.0]
    assert future_df.loc[future_df.item_id == 2, "cov_1"].isna().all()
    assert out[0, 0, 0, 0] == 13
    assert out[1, 1, 0, 0] == 3013


def test_backtest_supplies_real_context_and_horizon_times_with_padding_and_seed_lag():
    class TimestampSpy:
        name = "timestamp_spy"
        quantile_levels = np.array([0.1, 0.5, 0.9])
        supports_timestamps = True

        def predict(self, target, horizon, past_covariates=None, known_covariates=None,
                    context_times=None, horizon_times=None):
            self.context_times = context_times
            self.horizon_times = horizon_times
            return np.zeros((*target.shape[:2], horizon, len(self.quantile_levels)))

    panel = _panel(hours=20)
    index = panel[STATIONS[0]].index
    origin = index[3]
    model = TimestampSpy()
    cfg = backtest.BacktestConfig(
        context_length=8,
        horizon=3,
        seed_lag_hours=2,
        transform="none",
        stations=[STATIONS[0]],
    )

    backtest.run_backtest(model, panel, pd.DatetimeIndex([origin]), cfg, progress=False)

    expected_context = pd.date_range(end=index[0] - pd.Timedelta(hours=1), periods=7, freq="h").append(index[:1])
    assert len(model.context_times) == len(model.horizon_times) == 1
    assert model.context_times[0].equals(expected_context)
    assert model.horizon_times[0].equals(index[1:6])
