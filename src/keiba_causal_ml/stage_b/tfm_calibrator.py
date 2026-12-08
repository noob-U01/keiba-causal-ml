"""Stage B quarterly 12-month sliding calibration for TabICLv2 + Mitra-v2 (Apache-2.0 stack).

Key engineering invariants:
  1. Permissive open-source stack only: TabICLv2 (Apache-2.0), Mitra-v2 via AutoGluon (Apache-2.0),
     LightGBM (MIT), PyTorch / scikit-learn (BSD-3).
  2. Live-inference non-degeneracy guard: explicitly checks `max|p_raw - base_p| > 1e-4` before
     calibration so silent fallback to baseline probabilities fails loudly.
  3. Zero in-sample calibration stacking: inside each quarterly 12-month window `hist`,
     `PayoffCalibrator` is fit strictly on chronological inner out-of-fold (forward-chaining)
     predictions from `LogitPriorCalibrator` and `ConditionalRHead`.
  4. No double calibration: constituent streams (e.g., TabICLv2 and Mitra-v2) are calibrated
     strictly on `< quarter_start` settled 12-month windows, then combined directly via 50/50
     average without a second stacked payoff recalibrator.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _clip_prob(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def _normalize_ts_series(series: pd.Series, *, errors: str = "raise") -> pd.Series:
    """Normalize datetime Series to tz-naive JST so tz-aware and tz-naive inputs never clash."""
    dt = pd.to_datetime(series, errors=errors)
    if getattr(dt.dtype, "tz", None) is not None:
        dt = dt.dt.tz_convert("Asia/Tokyo").dt.tz_localize(None)
    return dt


def _normalize_ts_scalar(ts: object) -> pd.Timestamp:
    """Normalize scalar timestamp to tz-naive JST."""
    t = pd.Timestamp(ts)
    if t.tzinfo is not None:
        t = t.tz_convert("Asia/Tokyo").tz_localize(None)
    return t


def _logit(p: np.ndarray) -> np.ndarray:
    pc = _clip_prob(p)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(np.asarray(z, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-zc))


def assert_live_predictions(
    p_raw: np.ndarray,
    base_p: np.ndarray,
    min_max_abs_diff: float = 1e-4,
    tag: str = "model",
) -> Dict[str, float]:
    """Fail-loud guard verifying predictions are finite, non-constant, and distinct from base_p."""
    pr = np.asarray(p_raw, dtype=np.float64)
    bp = np.asarray(base_p, dtype=np.float64)
    if pr.shape != bp.shape:
        raise ValueError(f"[{tag}] shape mismatch: {pr.shape} vs {bp.shape}")
    if not np.isfinite(pr).all():
        raise ValueError(f"[{tag}] non-finite predictions detected")
    diff = np.abs(pr - bp)
    max_diff = float(diff.max()) if diff.size > 0 else 0.0
    mean_diff = float(diff.mean()) if diff.size > 0 else 0.0
    std_p = float(np.std(pr)) if pr.size > 0 else 0.0
    if max_diff <= float(min_max_abs_diff):
        raise RuntimeError(
            f"[{tag}] Degenerate fallback detected: max|p_raw - base_p|={max_diff:.2e} <= {min_max_abs_diff:.2e}"
        )
    if std_p <= 1e-7:
        raise RuntimeError(f"[{tag}] Constant predictions detected: std(p_raw)={std_p:.2e}")
    return {
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
        "pred_std": std_p,
    }


class LogitPriorCalibrator:
    """L2-regularized Platt / logit-scale calibrator anchored toward identity (a=1, b=0)."""

    def __init__(self, l2_scale: float = 1e-2):
        self.l2_scale = float(l2_scale)
        self.a_: float = 1.0
        self.b_: float = 0.0

    def fit(self, p_raw: np.ndarray, y_hit: np.ndarray) -> "LogitPriorCalibrator":
        z = _logit(p_raw)
        y = np.asarray(y_hit, dtype=np.float64)
        if len(y) < 10 or float(y.sum()) < 1.0 or float(y.sum()) > len(y) - 1.0:
            self.a_, self.b_ = 1.0, 0.0
            return self

        def obj(params: np.ndarray) -> float:
            a, b = float(params[0]), float(params[1])
            p = _clip_prob(_sigmoid(a * z + b))
            nll = -float(np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
            reg = self.l2_scale * ((a - 1.0) ** 2 + b ** 2)
            return nll + reg

        res = minimize(
            obj,
            x0=np.array([1.0, 0.0]),
            method="L-BFGS-B",
            bounds=[(0.25, 3.0), (-2.5, 2.5)],
        )
        if res.success:
            self.a_, self.b_ = float(res.x[0]), float(res.x[1])
        return self

    def transform(self, p_raw: np.ndarray) -> np.ndarray:
        return _clip_prob(_sigmoid(self.a_ * _logit(p_raw) + self.b_))


class PayoffCalibrator:
    """Expected normalized payoff (mu = p * r_hat) calibrator aligned to realized return/stake.

    Optimizes a 1/odds-weighted squared error (variance-stabilized payoff calibration loss)
    with L2 shrinkage toward identity (a=1, b=0).
    """

    def __init__(self, l2_scale: float = 2e-2):
        self.l2_scale = float(l2_scale)
        self.a_: float = 1.0
        self.b_: float = 0.0

    def fit(self, mu_raw: np.ndarray, odds: np.ndarray, realized_return_mult: np.ndarray) -> "PayoffCalibrator":
        mu = np.clip(np.asarray(mu_raw, dtype=np.float64), 1e-7, 1.0)
        od = np.clip(np.asarray(odds, dtype=np.float64), 1.01, 500.0)
        y = np.asarray(realized_return_mult, dtype=np.float64)
        if len(y) < 20:
            self.a_, self.b_ = 1.0, 0.0
            return self

        log_mu = np.log(mu)

        def obj(params: np.ndarray) -> float:
            a, b = float(params[0]), float(params[1])
            pred_er = od * np.exp(np.clip(a * log_mu + b, -18.0, 2.0))
            # 1/odds-weighted squared error (variance-stabilized payoff calibration loss)
            err = (pred_er - y) / np.sqrt(od)
            loss = float(np.mean(err * err))
            reg = self.l2_scale * ((a - 1.0) ** 2 + b ** 2)
            return loss + reg

        res = minimize(
            obj,
            x0=np.array([1.0, 0.0]),
            method="L-BFGS-B",
            bounds=[(0.5, 1.5), (-0.6, 0.6)],
        )
        if res.success:
            self.a_, self.b_ = float(res.x[0]), float(res.x[1])
        return self

    def transform(self, mu_raw: np.ndarray) -> np.ndarray:
        mu = np.clip(np.asarray(mu_raw, dtype=np.float64), 1e-7, 1.0)
        return np.clip(np.exp(np.clip(self.a_ * np.log(mu) + self.b_, -18.0, 2.0)), 1e-7, 1.5)


class ConditionalRHead:
    """Conditional payout ratio head: estimates E[final_payout_mult / quoted_odds | hit].

    Captures pari-mutuel late-odds drift (steam/slippage) and dead-heat reductions using a
    shrunk log-odds linear shrinkage model clipped strictly to [r_min, r_max].
    """

    def __init__(self, r_min: float = 0.40, r_max: float = 1.25, prior_r: float = 0.92, prior_w: float = 25.0):
        self.r_min = float(r_min)
        self.r_max = float(r_max)
        self.prior_r = float(prior_r)
        self.prior_w = float(prior_w)
        self.mean_r_: float = float(prior_r)
        self.slope_: float = 0.0
        self.ref_log_odds_: float = 2.0

    def fit(self, odds: np.ndarray, realized_return_mult: np.ndarray, hit_mask: np.ndarray) -> "ConditionalRHead":
        hm = np.asarray(hit_mask, dtype=bool)
        if int(hm.sum()) < 3:
            self.mean_r_ = self.prior_r
            self.slope_ = 0.0
            return self
        od = np.clip(np.asarray(odds, dtype=np.float64)[hm], 1.01, 500.0)
        ret = np.asarray(realized_return_mult, dtype=np.float64)[hm]
        ratio = np.clip(ret / od, self.r_min, self.r_max)
        n = float(len(ratio))
        self.mean_r_ = float((ratio.sum() + self.prior_w * self.prior_r) / (n + self.prior_w))
        lo = np.log(od)
        self.ref_log_odds_ = float(np.mean(lo))
        var_lo = float(np.var(lo))
        if var_lo > 1e-4 and n >= 10.0:
            cov = float(np.mean((lo - self.ref_log_odds_) * (ratio - np.mean(ratio))))
            shrink = n / (n + self.prior_w)
            self.slope_ = float(np.clip(shrink * (cov / var_lo), -0.08, 0.08))
        else:
            self.slope_ = 0.0
        return self

    def predict(self, odds: np.ndarray) -> np.ndarray:
        lo = np.log(np.clip(np.asarray(odds, dtype=np.float64), 1.01, 500.0))
        r = self.mean_r_ + self.slope_ * (lo - self.ref_log_odds_)
        return np.clip(r, self.r_min, self.r_max)


class TabularProbAdapter(Protocol):
    """Minimal protocol implemented by TabICLv2, Mitra-v2 (AutoGluon), or LightGBM adapters."""

    def fit_predict_proba(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
    ) -> np.ndarray:
        ...


class TabICLv2Adapter:
    """Apache-2.0 TabICLv2 classifier adapter (requires optional `tabicl` package)."""

    def __init__(self, device: str = "cuda", n_estimators: int = 8):
        self.device = device
        self.n_estimators = int(n_estimators)

    def fit_predict_proba(self, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
        try:
            from tabicl import TabICLClassifier  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "TabICLv2Adapter requires the Apache-2.0 `tabicl` package (`pip install tabicl`)."
            ) from exc
        clf = TabICLClassifier(device=self.device, n_estimators=self.n_estimators)
        clf.fit(X_train, y_train.astype(int))
        return _clip_prob(clf.predict_proba(X_test)[:, 1])


class MitraV2Adapter:
    """Apache-2.0 Amazon Mitra-v2 adapter via AutoGluon Tabular (requires optional `autogluon.tabular`)."""

    def __init__(self, time_limit: int = 120):
        self.time_limit = int(time_limit)

    def fit_predict_proba(self, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
        try:
            from autogluon.tabular import TabularPredictor  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "MitraV2Adapter requires Apache-2.0 `autogluon.tabular` (`pip install autogluon.tabular`)."
            ) from exc
        cols = [f"f_{i}" for i in range(X_train.shape[1])]
        tr_df = pd.DataFrame(X_train, columns=cols)
        tr_df["_target"] = y_train.astype(int)
        te_df = pd.DataFrame(X_test, columns=cols)
        predictor = TabularPredictor(label="_target", problem_type="binary", eval_metric="log_loss", verbosity=0)
        predictor.fit(tr_df, hyperparameters={"MITRA": {"fine_tune": False}}, time_limit=self.time_limit)
        proba = predictor.predict_proba(te_df)
        pos = proba[1] if 1 in proba.columns else proba.iloc[:, -1]
        return _clip_prob(pos.to_numpy(dtype=np.float64))


def _invoke_adapter(
    adapter: object,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
) -> np.ndarray:
    """Invoke either a `TabularProbAdapter` or a scikit-learn-style binary classifier."""
    if hasattr(adapter, "fit_predict_proba"):
        return _clip_prob(adapter.fit_predict_proba(X_train, y_train, X_test))  # type: ignore[attr-defined]
    if hasattr(adapter, "fit") and hasattr(adapter, "predict_proba"):
        try:
            from sklearn.base import clone

            est = clone(adapter)
        except Exception:
            est = copy.deepcopy(adapter)
        est.fit(X_train, y_train.astype(int))
        proba = np.asarray(est.predict_proba(X_test), dtype=np.float64)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return _clip_prob(proba[:, 1])
        return _clip_prob(proba.reshape(-1))
    raise TypeError(
        "adapter must implement `fit_predict_proba(X_train, y_train, X_test)` "
        "or scikit-learn `fit(X, y)` + `predict_proba(X)`."
    )


@dataclass
class StageBQuarterLog:
    quarter: str
    n_train: int
    n_test: int
    cal_a: float
    cal_b: float
    pay_a: float
    pay_b: float
    mean_r_hat: float
    oof_payoff_rows: int = 0
    payoff_fallback: bool = False


class QuarterlySlidingStageB:
    """Strictly-causal quarterly 12-month sliding Stage B pipeline.

    For each target quarter Q = [qt, qt + 3m):
      - Training & calibration rows satisfy BOTH:
          `race_date < qt` AND `label_available_at < qt` AND `race_date >= qt - 12m`
        (falls back to all settled `< qt` rows if fewer than `min_train_rows`).
      - Fits each constituent model adapter on the sliding window, enforces the live-inference
        non-degeneracy guard (`max|p_raw - base_p| > 1e-4`), validates causal prediction
        timestamps (`p_raw_fit_at <= cutoff_ts`, `p_raw_ready_at <= cutoff_ts`) when present,
        fits `PayoffCalibrator` strictly on chronological inner out-of-fold predictions from
        `LogitPriorCalibrator` and `ConditionalRHead` (falling back conservatively to identity
        if inner OOF positive hits are too sparse), then refits final `LogitPriorCalibrator`
        and `ConditionalRHead` on full `hist` to score Q.
      - Combines calibrated member probabilities directly via 50/50 average (no second calibration).
    """

    def __init__(
        self,
        window_months: int = 12,
        min_train_rows: int = 40,
        min_live_diff: float = 1e-4,
        n_inner_folds: int = 4,
        min_inner_hits: int = 3,
    ):
        self.window_months = int(window_months)
        self.min_train_rows = int(min_train_rows)
        self.min_live_diff = float(min_live_diff)
        self.n_inner_folds = max(2, int(n_inner_folds))
        self.min_inner_hits = max(1, int(min_inner_hits))

    def _fit_payoff_calibrator_inner_oof(
        self,
        hist: pd.DataFrame,
        p_raw_col: str,
    ) -> Tuple[PayoffCalibrator, int, bool]:
        """Fit PayoffCalibrator on strictly chronological forward-chaining inner OOF predictions.

        Splits `hist` chronologically by unique `race_date` into `n_inner_folds` contiguous blocks.
        Block 0 serves as warmup; for every fold k >= 1, `LogitPriorCalibrator` and
        `ConditionalRHead` are fit strictly on blocks < k whose `label_available_at < fold_start`
        and evaluated out-of-fold on block k. `PayoffCalibrator` is fit only on concatenated OOF
        predictions. If OOF rows (< 20) or positive hits (< `min_inner_hits`) are insufficient,
        returns an identity `PayoffCalibrator` (conservative fallback, zero in-sample overfitting).
        """
        mcal = PayoffCalibrator()
        if hist.empty:
            return mcal, 0, True

        sort_cols = ["race_date", "label_available_at", "race_id", "selection"]
        if "cutoff_ts" in hist.columns:
            sort_cols = ["race_date", "cutoff_ts", "label_available_at", "race_id", "selection"]
        h_sorted = hist.sort_values(sort_cols, kind="mergesort")
        unique_days = np.sort(h_sorted["race_date"].dt.normalize().unique())
        n_blocks = min(self.n_inner_folds, len(unique_days))
        if n_blocks < 2:
            return mcal, 0, True

        day_blocks = [b for b in np.array_split(unique_days, n_blocks) if len(b) > 0]
        if len(day_blocks) < 2:
            return mcal, 0, True

        h_days = h_sorted["race_date"].dt.normalize()
        oof_mu_parts: List[np.ndarray] = []
        oof_od_parts: List[np.ndarray] = []
        oof_ret_parts: List[np.ndarray] = []
        oof_hit_parts: List[np.ndarray] = []

        for k in range(1, len(day_blocks)):
            val_days = day_blocks[k]
            fold_start = pd.Timestamp(val_days[0])
            tr_mask = (h_days < fold_start) & (h_sorted["label_available_at"] < fold_start)
            va_mask = h_days.isin(val_days)
            inner_tr = h_sorted.loc[tr_mask]
            inner_va = h_sorted.loc[va_mask]
            if len(inner_tr) < 10 or inner_va.empty:
                continue

            tr_p = _clip_prob(inner_tr[p_raw_col].to_numpy(dtype=np.float64))
            tr_y = inner_tr["label_win"].to_numpy(dtype=np.float64)
            tr_od = inner_tr["odds"].to_numpy(dtype=np.float64)
            tr_ret = inner_tr["return_mult"].to_numpy(dtype=np.float64)

            va_p = _clip_prob(inner_va[p_raw_col].to_numpy(dtype=np.float64))
            va_od = inner_va["odds"].to_numpy(dtype=np.float64)
            va_ret = inner_va["return_mult"].to_numpy(dtype=np.float64)
            va_hit = inner_va["label_win"].to_numpy(dtype=np.float64)

            pcal_k = LogitPriorCalibrator().fit(tr_p, tr_y)
            rhead_k = ConditionalRHead().fit(tr_od, tr_ret, tr_y > 0.5)
            oof_p_cal = pcal_k.transform(va_p)
            oof_r_hat = rhead_k.predict(va_od)

            oof_mu_parts.append(oof_p_cal * oof_r_hat)
            oof_od_parts.append(va_od)
            oof_ret_parts.append(va_ret)
            oof_hit_parts.append(va_hit)

        if not oof_mu_parts:
            return mcal, 0, True

        oof_mu = np.concatenate(oof_mu_parts)
        oof_od = np.concatenate(oof_od_parts)
        oof_ret = np.concatenate(oof_ret_parts)
        oof_hit = np.concatenate(oof_hit_parts)
        n_oof = int(len(oof_ret))
        n_oof_hits = int((oof_hit > 0.5).sum())

        if n_oof < 20 or n_oof_hits < self.min_inner_hits:
            # Conservative fallback: retain identity PayoffCalibrator (a=1, b=0) to avoid in-sample fit
            return mcal, n_oof, True

        mcal.fit(oof_mu, oof_od, oof_ret)
        return mcal, n_oof, False

    @staticmethod
    def _validate_causal_p_raw_timestamps(
        work: pd.DataFrame,
        p_raw_fit_at_col: str,
        p_raw_ready_at_col: str,
        cutoff_col: str = "cutoff_ts",
        tag: str = "member",
    ) -> None:
        """Strictly verify optional `p_raw_fit_at` / `p_raw_ready_at` <= `cutoff_ts`."""
        cutoff_ts = (
            _normalize_ts_series(work[cutoff_col], errors="coerce")
            if cutoff_col in work.columns
            else _normalize_ts_series(work["race_date"], errors="coerce")
        )
        if cutoff_ts.isna().any():
            raise ValueError(f"[{tag}] Non-parseable cutoff timestamps detected")

        for col_name in (p_raw_fit_at_col, p_raw_ready_at_col):
            if col_name not in work.columns:
                continue
            ts = _normalize_ts_series(work[col_name], errors="coerce")
            if ts.isna().any():
                raise ValueError(f"[{tag}] Missing/NaT values detected in causal timestamp column '{col_name}'")
            bad = ts > cutoff_ts
            if bad.any():
                n_bad = int(bad.sum())
                worst = (ts[bad] - cutoff_ts[bad]).max()
                raise ValueError(
                    f"[{tag}] Causal OOF violation in '{col_name}': {n_bad} row(s) exceed "
                    f"'{cutoff_col}' (worst overshoot: {worst})"
                )

    def calibrate_member_stream(
        self,
        df: pd.DataFrame,
        p_raw_col: str,
        quarter_starts: Sequence[pd.Timestamp],
        tag: str = "member",
        p_raw_fit_at_col: str = "p_raw_fit_at",
        p_raw_ready_at_col: str = "p_raw_ready_at",
    ) -> Tuple[pd.DataFrame, List[StageBQuarterLog]]:
        """Calibrate a single model's strictly causal raw probability stream across quarters."""
        required = {
            "race_id",
            "race_date",
            "selection",
            "odds",
            "base_p",
            p_raw_col,
            "label_win",
            "return_mult",
            "label_available_at",
        }
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        work = df.copy()
        work["race_date"] = _normalize_ts_series(work["race_date"])
        work["label_available_at"] = _normalize_ts_series(work["label_available_at"])
        if "cutoff_ts" in work.columns:
            work["cutoff_ts"] = _normalize_ts_series(work["cutoff_ts"])
        if "refunded" not in work.columns:
            work["refunded"] = False

        self._validate_causal_p_raw_timestamps(
            work,
            p_raw_fit_at_col=p_raw_fit_at_col,
            p_raw_ready_at_col=p_raw_ready_at_col,
            tag=tag,
        )

        assert_live_predictions(
            work[p_raw_col].to_numpy(dtype=np.float64),
            work["base_p"].to_numpy(dtype=np.float64),
            min_max_abs_diff=self.min_live_diff,
            tag=tag,
        )

        parts: List[pd.DataFrame] = []
        logs: List[StageBQuarterLog] = []

        for qt_raw in quarter_starts:
            qt = _normalize_ts_scalar(qt_raw)
            q_end = qt + pd.DateOffset(months=3)
            fwd = work.loc[work["race_date"].ge(qt) & work["race_date"].lt(q_end)].copy()
            if fwd.empty:
                continue

            win_start = qt - pd.DateOffset(months=self.window_months)
            valid = (
                (~work["refunded"].astype(bool))
                & work["race_date"].lt(qt)
                & work["label_available_at"].lt(qt)
                & work["race_date"].ge(win_start)
            )
            if int(valid.sum()) < self.min_train_rows:
                valid = (
                    (~work["refunded"].astype(bool))
                    & work["race_date"].lt(qt)
                    & work["label_available_at"].lt(qt)
                )

            hist = work.loc[valid]
            if not hist.empty and not (hist["label_available_at"] < qt).all():
                raise ValueError(f"Calibration lookahead leak detected at quarter {qt}")

            # 1. Fit PayoffCalibrator strictly on chronological inner-OOF predictions
            mcal, n_oof_pay, payoff_fb = self._fit_payoff_calibrator_inner_oof(hist, p_raw_col=p_raw_col)

            # 2. Refit final LogitPriorCalibrator and ConditionalRHead on full hist to score fwd
            y_hit = hist["label_win"].to_numpy(dtype=np.float64)
            od_h = hist["odds"].to_numpy(dtype=np.float64)
            y_ret = hist["return_mult"].to_numpy(dtype=np.float64)
            hp_raw = _clip_prob(hist[p_raw_col].to_numpy(dtype=np.float64))
            fp_raw = _clip_prob(fwd[p_raw_col].to_numpy(dtype=np.float64))

            pcal = LogitPriorCalibrator().fit(hp_raw, y_hit)
            fp_cal = pcal.transform(fp_raw)

            r_head = ConditionalRHead().fit(od_h, y_ret, y_hit > 0.5)
            fr_hat = r_head.predict(fwd["odds"].to_numpy(dtype=np.float64))

            fmu_cal = mcal.transform(fp_cal * fr_hat)

            out = fwd[["race_id", "race_date", "selection", "odds", "base_p"]].copy()
            if "cutoff_ts" in fwd.columns:
                out["cutoff_ts"] = fwd["cutoff_ts"]
            out["p_cal"] = fp_cal
            out["r_hat"] = fr_hat
            out["mu_cal"] = fmu_cal
            out["er_cal"] = out["odds"].to_numpy(dtype=np.float64) * fmu_cal
            parts.append(out)

            logs.append(
                StageBQuarterLog(
                    quarter=str(qt.date()),
                    n_train=int(len(hist)),
                    n_test=int(len(fwd)),
                    cal_a=round(pcal.a_, 4),
                    cal_b=round(pcal.b_, 4),
                    pay_a=round(mcal.a_, 4),
                    pay_b=round(mcal.b_, 4),
                    mean_r_hat=round(float(np.mean(fr_hat)), 4),
                    oof_payoff_rows=n_oof_pay,
                    payoff_fallback=payoff_fb,
                )
            )

        res = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        return res, logs

    def fit_predict_with_adapter(
        self,
        df: pd.DataFrame,
        feature_cols: Sequence[str],
        adapter: object,
        quarter_starts: Sequence[pd.Timestamp],
        tag: str = "member",
        p_raw_col: str = "p_raw",
        p_raw_fit_at_col: str = "p_raw_fit_at",
        p_raw_ready_at_col: str = "p_raw_ready_at",
    ) -> Tuple[pd.DataFrame, List[StageBQuarterLog]]:
        """End-to-end strictly-causal Stage B execution for an estimator / TFM adapter.

        Steps performed strictly chronologically across historical and target quarters:
          1. For each quarter `qt`, fits `adapter` strictly on settled rows satisfying
             `race_date < qt`, `label_available_at < qt`, and `race_date >= qt - window_months`.
          2. Runs `assert_live_predictions` on each quarter's out-of-sample predictions.
          3. Stamps causal audit columns `p_raw_fit_at = qt` and `p_raw_ready_at = qt`.
          4. Passes the strictly OOF prediction stream into `calibrate_member_stream`.
        """
        feat_list = list(feature_cols)
        if not feat_list:
            raise ValueError("feature_cols must be non-empty")
        required = {
            "race_id",
            "race_date",
            "selection",
            "odds",
            "base_p",
            "label_win",
            "return_mult",
            "label_available_at",
            *feat_list,
        }
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")
        if not quarter_starts:
            return pd.DataFrame(), []

        work = df.copy()
        work["race_date"] = _normalize_ts_series(work["race_date"])
        work["label_available_at"] = _normalize_ts_series(work["label_available_at"])
        if "cutoff_ts" in work.columns:
            work["cutoff_ts"] = _normalize_ts_series(work["cutoff_ts"])
        if "refunded" not in work.columns:
            work["refunded"] = False

        target_qts = sorted(_normalize_ts_scalar(q) for q in quarter_starts)
        target_qt_set = set(target_qts)

        # Build aligned historical quarters preceding target_qts so calibration hist has OOF p_raw
        min_data_dt = work["race_date"].min()
        hist_qts: List[pd.Timestamp] = []
        cur = target_qts[0] - pd.DateOffset(months=3)
        while cur + pd.DateOffset(months=3) > min_data_dt:
            hist_qts.append(cur)
            cur = cur - pd.DateOffset(months=3)
        all_qts = sorted(set(hist_qts).union(target_qts))

        work[p_raw_col] = np.nan
        work[p_raw_fit_at_col] = pd.NaT
        work[p_raw_ready_at_col] = pd.NaT

        for qt in all_qts:
            q_end = qt + pd.DateOffset(months=3)
            te_mask = work["race_date"].ge(qt) & work["race_date"].lt(q_end)
            if not te_mask.any():
                continue

            win_start = qt - pd.DateOffset(months=self.window_months)
            tr_mask = (
                (~work["refunded"].astype(bool))
                & work["race_date"].lt(qt)
                & work["label_available_at"].lt(qt)
                & work["race_date"].ge(win_start)
            )
            if int(tr_mask.sum()) < self.min_train_rows:
                tr_mask = (
                    (~work["refunded"].astype(bool))
                    & work["race_date"].lt(qt)
                    & work["label_available_at"].lt(qt)
                )

            tr = work.loc[tr_mask]
            if len(tr) < self.min_train_rows or int(tr["label_win"].nunique()) < 2:
                if qt in target_qt_set:
                    raise ValueError(
                        f"[{tag}] Insufficient causal training data before target quarter {qt.date()}: "
                        f"n_rows={len(tr)}, n_classes={int(tr['label_win'].nunique())}"
                    )
                continue

            if not (tr["race_date"] < qt).all() or not (tr["label_available_at"] < qt).all():
                raise ValueError(f"[{tag}] Training lookahead leak detected at quarter {qt}")

            X_tr = tr[feat_list].to_numpy(dtype=np.float64)
            y_tr = tr["label_win"].to_numpy(dtype=np.float64)
            X_te = work.loc[te_mask, feat_list].to_numpy(dtype=np.float64)

            p_te = _invoke_adapter(adapter, X_tr, y_tr, X_te)
            assert_live_predictions(
                p_te,
                work.loc[te_mask, "base_p"].to_numpy(dtype=np.float64),
                min_max_abs_diff=self.min_live_diff,
                tag=f"{tag}@{qt.date()}",
            )

            work.loc[te_mask, p_raw_col] = p_te
            work.loc[te_mask, p_raw_fit_at_col] = qt
            work.loc[te_mask, p_raw_ready_at_col] = qt

        pred_df = work.loc[work[p_raw_col].notna()].copy()
        if pred_df.empty:
            return pd.DataFrame(), []

        return self.calibrate_member_stream(
            pred_df,
            p_raw_col=p_raw_col,
            quarter_starts=target_qts,
            tag=tag,
            p_raw_fit_at_col=p_raw_fit_at_col,
            p_raw_ready_at_col=p_raw_ready_at_col,
        )

    @staticmethod
    def combine_equal_weight(
        member_a: pd.DataFrame,
        member_b: pd.DataFrame,
    ) -> pd.DataFrame:
        """Direct 50/50 calibrated ensemble (no second stacked PayoffCalibrator)."""
        key_cols = ["race_id", "selection"]
        merged = member_a.merge(
            member_b[key_cols + ["p_cal", "r_hat", "mu_cal"]],
            on=key_cols,
            suffixes=("_a", "_b"),
            validate="one_to_one",
        )
        out = merged[[c for c in ("race_id", "race_date", "cutoff_ts", "selection", "odds", "base_p") if c in merged.columns]].copy()
        out["p_cal"] = 0.5 * (merged["p_cal_a"] + merged["p_cal_b"])
        out["r_hat"] = 0.5 * (merged["r_hat_a"] + merged["r_hat_b"])
        out["mu_cal"] = 0.5 * (merged["mu_cal_a"] + merged["mu_cal_b"])
        out["er_cal"] = out["odds"] * out["mu_cal"]
        return out
