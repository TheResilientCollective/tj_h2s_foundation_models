"""Thinking-TS adapter: Prior Labs' hosted forecaster (``tabpfn_client.timeseries.forecast``).

API only, needs ``TABPFN_TOKEN``. Unlike TabPFN-TS, the V targets of one batch item are
forecast jointly, and past-only covariates are passed as history (no persistence fill).
See https://docs.priorlabs.ai/capabilities/thinking-ts
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .tabfm_ts import _fill, _retrying, _time_blocks

LEVELS = np.round(np.arange(0.1, 1.0, 0.1), 1)  # the service's fixed quantile grid


class ThinkingTS:
    supports_timestamps = True
    name = "thinking_ts"

    def __init__(self):
        if not os.environ.get("TABPFN_TOKEN"):
            raise SystemExit("TABPFN_TOKEN is not set; thinking-ts uses the tabpfn-client API.")
        from tabpfn_client.timeseries import forecast

        self._forecast = forecast
        self.quantile_levels = LEVELS
        self._quantiles = [float(q) for q in LEVELS]

    def predict(
        self,
        target,
        horizon,
        past_covariates=None,
        known_covariates=None,
        context_times=None,
        horizon_times=None,
    ):
        B, V, T = target.shape
        if context_times is None and horizon_times is None:
            ts = pd.date_range("2024-01-01", periods=T + horizon, freq="h", tz="UTC")
            context_times, horizon_times = ts[:T], ts[T:]
        elif context_times is None or horizon_times is None:
            raise ValueError("context_times and horizon_times must be provided together")
        context_times = _time_blocks(context_times, B, T, "context_times")
        horizon_times = _time_blocks(horizon_times, B, horizon, "horizon_times")

        targets = [f"y{v}" for v in range(V)]
        past_cols, known_cols = [], []
        ctx_frames, fut_frames = [], []
        for b in range(B):
            ctx = {"item_id": b, "timestamp": context_times[b]}
            ctx.update({targets[v]: target[b, v].astype(np.float64) for v in range(V)})
            fut = {"item_id": b, "timestamp": horizon_times[b]}
            if past_covariates is not None:
                past = _fill(past_covariates[b])
                past_cols = [f"past_{i}" for i in range(past.shape[0])]
                ctx.update({c: past[i, :T] for i, c in enumerate(past_cols)})
            if known_covariates is not None:
                known = _fill(known_covariates[b])
                known_cols = [f"known_{i}" for i in range(known.shape[0])]
                ctx.update({c: known[i, :T] for i, c in enumerate(known_cols)})
                fut.update({c: known[i, T:] for i, c in enumerate(known_cols)})
            ctx_frames.append(pd.DataFrame(ctx))
            fut_frames.append(pd.DataFrame(fut))

        series = pd.concat(ctx_frames, ignore_index=True)
        future = pd.concat(fut_frames, ignore_index=True) if known_cols else None
        from tabpfn_client.errors import TimeSeriesInputParseError, TimeSeriesInputValidationError

        result = _retrying(lambda: self._forecast(
            series, horizon=horizon, freq="h", target_columns=targets,
            past_covariate_columns=past_cols, known_covariates=future, quantiles=self._quantiles,
        ), fatal=(ValueError, TimeSeriesInputParseError, TimeSeriesInputValidationError))
        # the service returns ids/targets as string categories
        pred = result.forecast.astype({"item_id": int, "target_column": str}).set_index(["item_id", "target_column", "timestamp"])
        expected = pd.MultiIndex.from_tuples(
            [(b, t, ts) for b in range(B) for t in targets for ts in horizon_times[b]],
            names=pred.index.names,
        )
        q_cols = [f"q_{q}" for q in self._quantiles]
        q_arr = pred.reindex(expected)[q_cols].to_numpy(dtype=np.float64)
        return q_arr.reshape(B, V, horizon, len(q_cols))
