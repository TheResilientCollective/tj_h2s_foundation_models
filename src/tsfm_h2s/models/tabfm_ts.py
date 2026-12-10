"""TabPFN-TS (``tabpfn-time-series``) adapter.

Installed by ``uv sync`` (a core dependency). Two modes, one class:
``client`` (``tabfm-ts-client``): TabPFN cloud API, needs ``TABPFN_TOKEN``, rate limited and
credit budgeted. ``local`` (``tabfm-ts``): runs the pinned weights on this machine.
"""

from __future__ import annotations

import os
import re
import time

import numpy as np
import pandas as pd
import torch

LEVELS = np.array([0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])


def _fill(x: np.ndarray) -> np.ndarray:
    """Interpolate interior NaN per row, back/forward fill the ends."""
    return pd.DataFrame(x.T).interpolate(limit_direction="both").to_numpy(dtype=np.float32).T


def _time_blocks(times, batch_size: int, length: int, label: str) -> list[pd.DatetimeIndex]:
    if isinstance(times, pd.DatetimeIndex) or isinstance(times, np.ndarray) and times.ndim == 1:
        blocks = [times] * batch_size
    else:
        blocks = list(times)
        if len(blocks) != batch_size:
            raise ValueError(f"{label} must contain one timestamp sequence per batch item")
    result = [pd.DatetimeIndex(pd.to_datetime(block, utc=True)).tz_localize(None) for block in blocks]
    if any(len(block) != length or block.hasnans for block in result):
        raise ValueError(f"each {label} sequence must contain exactly {length} valid timestamps")
    return result


USAGE_CHECK_EVERY = 10  # series between metering checks
MAX_RETRIES = 10  # consecutive non-429 failures (500s, dropped network) before giving up
DAILY_WAIT_S = 24 * 3600
FIT_INTERVAL_S = 1.1  # API allows 60 fit requests/min; one fit per series


def _api_usage() -> float:
    from tabpfn_client.client import ServiceClient
    from tabpfn_client.config import get_access_token

    return float(ServiceClient.get_api_usage(get_access_token())["current_usage"])


def _retrying(fn, fatal=()):
    """Call fn, riding out API failures: per-minute 429 waits the stated time, any other 429 is
    the daily limit and waits 24h, everything else backs off and restarts up to MAX_RETRIES."""
    failures = 0
    while True:
        try:
            return fn()
        except (SystemExit, *fatal):  # bad input won't fix itself on retry
            raise
        except Exception as e:
            msg = str(e)
            if "HTTP 429" in msg:
                m = re.search(r"Retry in (\d+)s", msg)
                time.sleep(int(m.group(1)) + 1 if m else DAILY_WAIT_S)
                continue
            failures += 1
            if failures > MAX_RETRIES:
                raise
            time.sleep(min(10 * 2**failures, 600))


class TabFMTS:
    supports_timestamps = True

    def __init__(
        self,
        mode: str = "client",
        device: str = "auto",
        max_context_length: int = 32768,
        max_credits: float | None = None,
    ):
        self.client = mode == "client"
        if self.client and not os.environ.get("TABPFN_TOKEN"):
            raise SystemExit("TABPFN_TOKEN is not set; tabfm-ts-client uses the tabpfn-client API.")
        from tabpfn_time_series import TabPFNMode, TabPFNTSPipeline

        self.name = "tabfm_ts_client" if self.client else "tabfm_ts"
        self.quantile_levels = LEVELS
        self._quantiles = [float(q) for q in LEVELS]
        if device == "auto":
            if torch.backends.mps.is_available():
                device = torch.device("mps")
            elif not torch.backends.mps.is_built():
                print("MPS not available: PyTorch was not built with MPS enabled.")
                device = torch.device("cpu")
            else:
                print("MPS not available: Check your macOS version or hardware.")
                device = torch.device("cpu")
        if self.client:
            # Credits this run may spend, measured against the account's metered usage.
            self.max_credits = float(max_credits or os.environ.get("TABPFN_MAX_CREDITS", 10_000_000))
            self._start_usage = _api_usage()
            kwargs = {"tabpfn_mode": TabPFNMode.CLIENT}
        else:
            kwargs = {"tabpfn_mode": TabPFNMode.LOCAL, "tabpfn_model_config": {"device": device}}
        self.pipeline = TabPFNTSPipeline(max_context_length=max_context_length, **kwargs)

    def _check_budget(self):
        spent = _api_usage() - self._start_usage
        if spent >= self.max_credits:
            raise SystemExit(f"TabPFN credit budget reached: spent {spent:,.0f} of {self.max_credits:,.0f}.")

    def _predict_client(self, ctx_df, fut_df):
        preds = []
        last = 0.0
        for n, (item_id, ctx_item) in enumerate(ctx_df.groupby("item_id", sort=False)):
            if n % USAGE_CHECK_EVERY == 0:
                _retrying(self._check_budget)
            fut_item = fut_df[fut_df["item_id"] == item_id]
            time.sleep(max(0.0, last + FIT_INTERVAL_S - time.monotonic()))
            last = time.monotonic()
            preds.append(
                _retrying(lambda: self.pipeline.predict_df(ctx_item, future_df=fut_item, quantiles=self._quantiles))
            )
        return pd.concat(preds)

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
            context_times = ts[:T]
            horizon_times = ts[T:]
        elif context_times is None or horizon_times is None:
            raise ValueError("context_times and horizon_times must be provided together")
        context_times = _time_blocks(context_times, B, T, "context_times")
        horizon_times = _time_blocks(horizon_times, B, horizon, "horizon_times")

        ctx_frames = []
        fut_frames = []
        for b in range(B):
            covariates = []
            if known_covariates is not None:
                covariates.append(_fill(known_covariates[b]))
            if past_covariates is not None:
                past = _fill(past_covariates[b])
                last = past[:, -1:]
                future = np.repeat(last, horizon, axis=1)
                covariates.append(np.concatenate([past, future], axis=1))
            cov = np.concatenate(covariates, axis=0) if covariates else None
            for v in range(V):
                item_id = b * V + v
                ctx_data = {
                    "item_id": item_id,
                    "timestamp": context_times[b],
                    "target": target[b, v].astype(np.float64),
                }
                fut_data = {
                    "item_id": item_id,
                    "timestamp": horizon_times[b],
                }
                if cov is not None:
                    for c_idx in range(cov.shape[0]):
                        col = f"cov_{c_idx}"
                        ctx_data[col] = cov[c_idx, :T]
                        fut_data[col] = cov[c_idx, T:]
                ctx_frames.append(pd.DataFrame(ctx_data))
                fut_frames.append(pd.DataFrame(fut_data))

        ctx_df = pd.concat(ctx_frames, ignore_index=True)
        fut_df = pd.concat(fut_frames, ignore_index=True)

        if self.client:
            pred = self._predict_client(ctx_df, fut_df)
        else:
            pred = self.pipeline.predict_df(ctx_df, future_df=fut_df, quantiles=self._quantiles)
        expected_index = pd.MultiIndex.from_tuples(
            [
                (b * V + v, timestamp)
                for b in range(B)
                for v in range(V)
                for timestamp in horizon_times[b]
            ],
            names=["item_id", "timestamp"],
        )
        pred = pred.reindex(expected_index)
        q_arr = pred[self._quantiles].to_numpy(dtype=np.float64)
        return q_arr.reshape(B, V, horizon, len(self._quantiles))
