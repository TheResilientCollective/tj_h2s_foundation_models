"""Forecasters sharing the ``backtest.Forecaster`` interface.

The TSFM adapters import their heavy dependencies lazily, so baselines work
without torch installed.
"""

from .baselines import HourOfDayClimatology, Persistence, SeasonalNaive


def model_name(name: str) -> str:
    """The ``.name`` ``get_model(name)`` will have, without loading any weights."""
    if name.startswith("timestral"):
        return f"timestral_{name.split('-', 1)[1] if '-' in name else '5M'}"
    names = {"persistence": Persistence.name, "seasonal_naive": SeasonalNaive.name,
             "climatology": HourOfDayClimatology().name, "timesfm": "timesfm_3.0",
             "tabfm-ts": "tabfm_ts", "tabfm-ts-client": "tabfm_ts_client",
             "thinking-ts": "thinking_ts"}
    if name not in names:
        raise ValueError(f"unknown model {name!r}")
    return names[name]


def get_model(name: str, device: str = "cpu"):
    """'persistence' | 'seasonal_naive' | 'climatology' | 'timestral-5M' (28M/123M/209M) | 'timesfm' | 'tabfm-ts' (local) | 'tabfm-ts-client' (API) | 'thinking-ts' (API)."""
    if name == "persistence":
        return Persistence()
    if name == "seasonal_naive":
        return SeasonalNaive()
    if name == "climatology":
        return HourOfDayClimatology()
    if name.startswith("timestral"):
        from .timestral import Timestral

        return Timestral(size=name.split("-", 1)[1] if "-" in name else "5M", device=device)
    if name == "timesfm":
        from .timesfm import TimesFM

        return TimesFM(device=device)
    if name in ("tabfm-ts", "tabfm-ts-client"):
        from .tabfm_ts import TabFMTS

        return TabFMTS(mode="client" if name.endswith("client") else "local", device=device)
    if name == "thinking-ts":
        from .thinking_ts import ThinkingTS

        return ThinkingTS()
    raise ValueError(f"unknown model {name!r}")


__all__ = ["HourOfDayClimatology", "Persistence", "SeasonalNaive", "get_model", "model_name"]
