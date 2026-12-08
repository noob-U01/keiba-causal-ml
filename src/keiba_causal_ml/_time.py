"""Shared JST timestamp normalization helpers across Stage A, Stage B, and Policy."""

from __future__ import annotations

import numpy as np
import pandas as pd


def normalize_ts_series(series: pd.Series, *, errors: str = "raise") -> pd.Series:
    """Normalize a datetime-like Series to tz-naive JST so tz-aware and tz-naive inputs never clash."""
    dt = pd.to_datetime(series, errors=errors)
    if getattr(dt.dtype, "tz", None) is not None:
        dt = dt.dt.tz_convert("Asia/Tokyo").dt.tz_localize(None)
    return dt


def normalize_ts_scalar(ts: object) -> pd.Timestamp:
    """Normalize a scalar timestamp to tz-naive JST."""
    t = pd.Timestamp(ts)
    if t.tzinfo is not None:
        t = t.tz_convert("Asia/Tokyo").tz_localize(None)
    return t


def to_jst_ns_int64(series: pd.Series) -> np.ndarray:
    """Convert datetime-like Series (tz-naive JST or tz-aware) to int64 nanoseconds in JST."""
    dt = normalize_ts_series(series, errors="coerce")
    return dt.astype("datetime64[ns]").astype("int64").to_numpy()
