"""Strictly-causal retrospective exact-jockey rating engine.

Why this module exists:
  In many flat-table horse racing pipelines, a runner's previous-race result is attributed to the
  *current* race's jockey instead of the jockey who actually rode that previous race. Because
  rider switches occur in roughly 65.8% of starts, naive attribution severely contaminates jockey
  skill features.

Strict causality guarantee:
  Every event update is gated by an explicit unlock timestamp:
      unlock_ns = max(event_cutoff_ns + purge_ns, event_avail_ns + purge_ns, next_day_00:00_ns)
  No same-day or future-race result can ever update a jockey's state before a race's cutoff_ts.
  All 7 core output features are within-race z-scored so calendar-time drift is removed by design.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from keiba_causal_ml._time import normalize_ts_series, to_jst_ns_int64


DAY_NS = 86_400_000_000_000

CORE_JOCKEY_FEATURE_COLS: List[str] = [
    "jk_mu_z",
    "jk_top3_eb_z",
    "jk_ewm30_top3_z",
    "jk_ewm90_top3_z",
    "jk_spd_res_z",
    "jk_horse_adj_z",
    "jk_vs_delta_z",
]


def _to_ns(series: pd.Series) -> np.ndarray:
    return to_jst_ns_int64(series)


def _next_day_ns(day_ns: int) -> int:
    return ((day_ns // DAY_NS) + 1) * DAY_NS


class CausalEWMTracker:
    """Continuous-day half-life exponential moving average tracker."""

    __slots__ = ("val_w", "w_sum", "last_day", "half_life")

    def __init__(self, half_life_days: float):
        self.val_w: Dict[str, float] = {}
        self.w_sum: Dict[str, float] = {}
        self.last_day: Dict[str, int] = {}
        self.half_life = float(half_life_days)

    def get(self, key: str, curr_day: int, prior_mean: float, prior_w: float) -> float:
        ld = self.last_day.get(key)
        if ld is None:
            return prior_mean
        dt = max(0, curr_day - ld)
        decay = 0.5 ** (dt / self.half_life) if dt > 0 else 1.0
        vw = self.val_w[key] * decay
        ws = self.w_sum[key] * decay
        return (vw + prior_w * prior_mean) / (ws + prior_w)

    def update(self, key: str, event_day: int, value: float, weight: float = 1.0) -> None:
        ld = self.last_day.get(key)
        if ld is None:
            self.val_w[key] = value * weight
            self.w_sum[key] = weight
            self.last_day[key] = event_day
            return
        if event_day >= ld:
            dt = event_day - ld
            decay = 0.5 ** (dt / self.half_life) if dt > 0 else 1.0
            self.val_w[key] = self.val_w[key] * decay + value * weight
            self.w_sum[key] = self.w_sum[key] * decay + weight
            self.last_day[key] = event_day
        else:
            dt = ld - event_day
            decay = 0.5 ** (dt / self.half_life)
            self.val_w[key] += value * weight * decay
            self.w_sum[key] += weight * decay


class CausalGlicko1DTracker:
    """Online 1D Bayesian skill & epistemic uncertainty (RD) tracker with temporal drift."""

    __slots__ = ("mu", "sigma", "last_day", "count", "phi_init", "phi_min", "phi_max", "drift_per_day", "mean_revert")

    def __init__(
        self,
        phi_init: float = 1.0,
        phi_min: float = 0.18,
        phi_max: float = 1.25,
        drift_per_day: float = 0.0025,
        mean_revert: float = 0.0008,
    ):
        self.mu: Dict[str, float] = {}
        self.sigma: Dict[str, float] = {}
        self.last_day: Dict[str, int] = {}
        self.count: Dict[str, int] = {}
        self.phi_init = float(phi_init)
        self.phi_min = float(phi_min)
        self.phi_max = float(phi_max)
        self.drift_per_day = float(drift_per_day)
        self.mean_revert = float(mean_revert)

    def predict(self, key: str, curr_day: int) -> Tuple[float, float, int]:
        if key not in self.mu:
            return 0.0, self.phi_init, 0
        dt = max(0, curr_day - self.last_day[key])
        mu = self.mu[key] * math.exp(-self.mean_revert * dt)
        var = self.sigma[key] ** 2 + self.drift_per_day * dt
        sigma = min(self.phi_max, max(self.phi_min, math.sqrt(var)))
        return mu, sigma, self.count[key]

    def update(self, key: str, event_day: int, residual: float, obs_var: float = 1.0) -> None:
        mu, sigma, cnt = self.predict(key, event_day)
        prior_var = sigma * sigma
        gain = prior_var / (prior_var + obs_var)
        new_mu = mu + gain * (residual - mu)
        new_var = max(self.phi_min * self.phi_min, (1.0 - gain) * prior_var)
        self.mu[key] = float(new_mu)
        self.sigma[key] = float(math.sqrt(new_var))
        self.last_day[key] = max(event_day, self.last_day.get(key, event_day))
        self.count[key] = cnt + 1


@dataclass(frozen=True)
class JockeyAttributionConfig:
    """Hyperparameters for `RetrospectiveJockeyAttributionEngine`."""

    purge_minutes: int = 5
    prior_mean: float = 0.22
    prior_w_eb: float = 15.0
    prior_w_ewm30: float = 12.0
    prior_w_ewm90: float = 10.0
    prior_w_spd: float = 10.0
    prior_w_horse_adj: float = 10.0
    horse_prior_coef: float = 0.5


@dataclass
class JockeyAttributionResult:
    features: pd.DataFrame
    feature_cols: List[str]
    audit: Dict[str, object]


def _within_race_zscore(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return np.zeros_like(arr)
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=0))
    if sd < 1e-8:
        return np.zeros_like(arr)
    return np.clip((arr - mu) / sd, -4.0, 4.0)


class RetrospectiveJockeyAttributionEngine:
    """Computes the 7 core strictly-causal exact-jockey attribution features.

    Required input DataFrame columns:
      - race_id (str)
      - race_date (datetime-like)
      - cutoff_ts (datetime-like): pre-race decision cutoff timestamp
      - horse_id (str)
      - jockey_id (str): jockey riding in THIS race (known pre-race)
      - finish_pos (float/int, optional for live rows): settled finish rank (1 = win)
      - field_size (int): number of starters
      - speed_residual (float, optional): race-normalized speed residual (default 0.0 if absent)
      - horse_rating_prior (float, optional): strictly pre-race horse strength proxy on a
        standardized z-score scale (~N(0, 1), mean 0, std 1 within race/cohort) so that
        `horse_adj = perf - horse_prior_coef * horse_rating_prior` stays commensurate with
        `perf in [-1.0, +1.0]` (default 0.0).
      - result_available_at (datetime-like, optional): settlement timestamp (defaults to next day)
    """

    def __init__(
        self,
        purge_minutes: int = 5,
        config: Optional[JockeyAttributionConfig] = None,
    ):
        if config is not None:
            self.config = config
        else:
            self.config = JockeyAttributionConfig(purge_minutes=int(purge_minutes))
        self.purge_ns = int(self.config.purge_minutes) * 60 * 1_000_000_000

    def transform(self, df: pd.DataFrame) -> JockeyAttributionResult:
        required = {"race_id", "race_date", "cutoff_ts", "horse_id", "jockey_id"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        work = df.copy().reset_index(drop=True)
        work["_orig_idx"] = np.arange(len(work), dtype=np.int64)
        work["_cutoff_ns"] = _to_ns(work["cutoff_ts"])
        work["_day_ns"] = to_jst_ns_int64(normalize_ts_series(work["race_date"]).dt.normalize())
        if "result_available_at" in work.columns:
            avail_ns = _to_ns(work["result_available_at"])
        else:
            avail_ns = np.array([_next_day_ns(int(d)) for d in work["_day_ns"]], dtype=np.int64)
        work["_avail_ns"] = avail_ns

        # Sort strictly chronologically by (cutoff_ts, race_id)
        race_order = (
            work.groupby("race_id", sort=False)["_cutoff_ns"]
            .min()
            .sort_values(kind="mergesort")
            .index.tolist()
        )

        glicko = CausalGlicko1DTracker()
        ewm_all_top3 = CausalEWMTracker(half_life_days=3650.0)
        ewm30_top3 = CausalEWMTracker(half_life_days=30.0)
        ewm90_top3 = CausalEWMTracker(half_life_days=90.0)
        ewm_spd = CausalEWMTracker(half_life_days=120.0)
        ewm_horse_adj = CausalEWMTracker(half_life_days=120.0)

        # Priority queue of pending settled updates keyed strictly by unlock_ns
        pending: List[Tuple[int, int, str, int, float, float, float, float]] = []
        seq_counter = 0

        # Track each horse's last observed jockey strictly from unlocked prior races
        horse_last_jockey: Dict[str, str] = {}
        pending_rider_obs: List[Tuple[int, int, str, str]] = []

        out_mat = np.zeros((len(work), len(CORE_JOCKEY_FEATURE_COLS)), dtype=np.float64)
        max_used_unlock_ns = np.full(len(work), -1, dtype=np.int64)
        max_seen_unlock_global = -1
        timestamp_violations = 0
        min_margin_min = float("inf")

        grouped = {rid: grp for rid, grp in work.groupby("race_id", sort=False)}

        for rid in race_order:
            grp = grouped[rid]
            race_cutoff_ns = int(grp["_cutoff_ns"].min())
            race_day = int(grp["_day_ns"].iloc[0] // DAY_NS)

            # 1. Flush ONLY strictly unlocked prior events (unlock_ns < race_cutoff_ns)
            while pending and pending[0][0] < race_cutoff_ns:
                u_ns, _, jk_id, ev_day, res_rank, top3_ind, spd_res, horse_adj = heapq.heappop(pending)
                if u_ns >= race_cutoff_ns:
                    raise RuntimeError(f"Causal heap invariant violated: {u_ns} >= {race_cutoff_ns}")
                max_seen_unlock_global = max(max_seen_unlock_global, u_ns)
                glicko.update(jk_id, ev_day, res_rank)
                ewm_all_top3.update(jk_id, ev_day, top3_ind)
                ewm30_top3.update(jk_id, ev_day, top3_ind)
                ewm90_top3.update(jk_id, ev_day, top3_ind)
                ewm_spd.update(jk_id, ev_day, spd_res)
                ewm_horse_adj.update(jk_id, ev_day, horse_adj)

            while pending_rider_obs and pending_rider_obs[0][0] < race_cutoff_ns:
                u_ns, _, h_id, jk_id = heapq.heappop(pending_rider_obs)
                if u_ns >= race_cutoff_ns:
                    raise RuntimeError(f"Causal rider-obs heap invariant violated: {u_ns} >= {race_cutoff_ns}")
                max_seen_unlock_global = max(max_seen_unlock_global, u_ns)
                horse_last_jockey[h_id] = jk_id

            if max_seen_unlock_global > 0:
                margin_min = (race_cutoff_ns - max_seen_unlock_global) / 60e9
                if margin_min <= 0.0:
                    timestamp_violations += 1
                min_margin_min = min(min_margin_min, margin_min)

            # 2. Score every runner in this race strictly from pre-race state
            idxs = grp["_orig_idx"].to_numpy(dtype=np.int64)
            jks = grp["jockey_id"].astype(str).tolist()
            horses = grp["horse_id"].astype(str).tolist()
            n_r = len(idxs)

            raw_mu = np.zeros(n_r, dtype=np.float64)
            raw_top3_eb = np.zeros(n_r, dtype=np.float64)
            raw_ewm30 = np.zeros(n_r, dtype=np.float64)
            raw_ewm90 = np.zeros(n_r, dtype=np.float64)
            raw_spd = np.zeros(n_r, dtype=np.float64)
            raw_hadj = np.zeros(n_r, dtype=np.float64)
            raw_vs_delta = np.zeros(n_r, dtype=np.float64)

            for i in range(n_r):
                jk = jks[i]
                h_id = horses[i]
                mu_i, _, _ = glicko.predict(jk, race_day)
                raw_mu[i] = mu_i
                raw_top3_eb[i] = ewm_all_top3.get(
                    jk, race_day, prior_mean=self.config.prior_mean, prior_w=self.config.prior_w_eb
                )
                raw_ewm30[i] = ewm30_top3.get(
                    jk, race_day, prior_mean=self.config.prior_mean, prior_w=self.config.prior_w_ewm30
                )
                raw_ewm90[i] = ewm90_top3.get(
                    jk, race_day, prior_mean=self.config.prior_mean, prior_w=self.config.prior_w_ewm90
                )
                raw_spd[i] = ewm_spd.get(jk, race_day, prior_mean=0.0, prior_w=self.config.prior_w_spd)
                raw_hadj[i] = ewm_horse_adj.get(jk, race_day, prior_mean=0.0, prior_w=self.config.prior_w_horse_adj)

                prev_jk = horse_last_jockey.get(h_id)
                if prev_jk is not None and prev_jk != jk:
                    prev_mu, _, _ = glicko.predict(prev_jk, race_day)
                    raw_vs_delta[i] = mu_i - prev_mu
                else:
                    raw_vs_delta[i] = 0.0

            cols_raw = [raw_mu, raw_top3_eb, raw_ewm30, raw_ewm90, raw_spd, raw_hadj, raw_vs_delta]
            for c_idx, vec in enumerate(cols_raw):
                out_mat[idxs, c_idx] = _within_race_zscore(vec)
            max_used_unlock_ns[idxs] = max_seen_unlock_global

            # 3. Schedule strictly-future retrospective updates attributed to THIS race's EXACT jockey
            has_finish = "finish_pos" in grp.columns
            field_sz = (
                grp["field_size"].to_numpy(dtype=np.float64)
                if "field_size" in grp.columns
                else np.full(n_r, float(max(n_r, 2)), dtype=np.float64)
            )
            spd_vals = (
                grp["speed_residual"].fillna(0.0).to_numpy(dtype=np.float64)
                if "speed_residual" in grp.columns
                else np.zeros(n_r, dtype=np.float64)
            )
            horse_priors = (
                grp["horse_rating_prior"].fillna(0.0).to_numpy(dtype=np.float64)
                if "horse_rating_prior" in grp.columns
                else np.zeros(n_r, dtype=np.float64)
            )
            avail_arr = grp["_avail_ns"].to_numpy(dtype=np.int64)
            cutoff_arr = grp["_cutoff_ns"].to_numpy(dtype=np.int64)
            day_arr = grp["_day_ns"].to_numpy(dtype=np.int64)
            fin_arr = (
                pd.to_numeric(grp["finish_pos"], errors="coerce").to_numpy(dtype=np.float64)
                if has_finish
                else np.full(n_r, np.nan)
            )

            for i in range(n_r):
                unlock_ns = max(
                    int(cutoff_arr[i]) + self.purge_ns,
                    int(avail_arr[i]) + self.purge_ns,
                    _next_day_ns(int(day_arr[i])),
                )
                seq_counter += 1
                heapq.heappush(pending_rider_obs, (unlock_ns, seq_counter, horses[i], jks[i]))

                fin = fin_arr[i]
                if not math.isnan(fin) and fin >= 1.0:
                    fs = max(float(field_sz[i]), 2.0)
                    # Normalized performance score clipped strictly to [-1, +1] (1st -> +1, last -> -1)
                    perf = float(np.clip(1.0 - 2.0 * ((fin - 1.0) / (fs - 1.0)), -1.0, 1.0))
                    top3 = 1.0 if fin <= 3.0 else 0.0
                    horse_adj = perf - self.config.horse_prior_coef * float(horse_priors[i])
                    seq_counter += 1
                    heapq.heappush(
                        pending,
                        (unlock_ns, seq_counter, jks[i], race_day, perf, top3, float(spd_vals[i]), horse_adj),
                    )

        feat_df = pd.DataFrame(out_mat, columns=CORE_JOCKEY_FEATURE_COLS, index=df.index)
        audit = {
            "n_rows": int(len(work)),
            "n_races": int(len(race_order)),
            "timestamp_violations": int(timestamp_violations),
            "min_margin_minutes": None if math.isinf(min_margin_min) else round(float(min_margin_min), 2),
            "nan_count": int(np.isnan(out_mat).sum()),
            "inf_count": int(np.isinf(out_mat).sum()),
        }
        return JockeyAttributionResult(
            features=feat_df,
            feature_cols=list(CORE_JOCKEY_FEATURE_COLS),
            audit=audit,
        )
