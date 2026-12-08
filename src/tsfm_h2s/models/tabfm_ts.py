"""TabPFN-TS (``tabpfn-time-series``) adapter.

Installed by ``uv sync`` (a core dependency). Runs locally via
``TabPFNTSPipeline(tabpfn_mode=TabPFNMode.LOCAL)``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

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


class TabFMTS:
    supports_timestamps = True

    def __init__(self, device: str = "mps", max_context_length: int = 32768):
        from tabpfn_time_series import TabPFNMode, TabPFNTSPipeline

        self.name = "tabfm_ts"
        self.quantile_levels = LEVELS
        self._quantiles = [float(q) for q in LEVELS]
        self.pipeline = TabPFNTSPipeline(
            max_context_length=max_context_length,
            tabpfn_mode=TabPFNMode.LOCAL,
            tabpfn_model_config={"device": device},
        )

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
