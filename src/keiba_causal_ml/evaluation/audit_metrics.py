"""Zero-leakage evaluation metrics: NLL, day-block bootstrap CI, Ex-TopK, Net MDD/Calmar, and poison tests."""

from __future__ import annotations

from typing import Callable, Dict, Sequence, Tuple

import numpy as np
import pandas as pd

from keiba_causal_ml._time import normalize_ts_scalar, normalize_ts_series


def race_win_nll(win_probs: np.ndarray, win_target: np.ndarray, eps: float = 1e-12) -> float:
    """Mean per-race Win NLL with exact dead-heat mean weighting."""
    p = np.clip(np.asarray(win_probs, dtype=np.float64), eps, 1.0)
    t = np.asarray(win_target, dtype=np.float64)
    t_sum = t.sum(axis=1)
    settled = t_sum > 0.0
    if not settled.any():
        return float("nan")
    w = t[settled] / t_sum[settled, None]
    nll = -(w * np.log(p[settled])).sum(axis=1)
    return float(np.mean(nll))


def race_pair_nll(pair_probs: np.ndarray, pair_target: np.ndarray, eps: float = 1e-12) -> float:
    """Mean per-race Quinella Pair NLL with exact dead-heat mean weighting."""
    p = np.clip(np.asarray(pair_probs, dtype=np.float64), eps, 1.0)
    t = np.asarray(pair_target, dtype=np.float64)
    t_sum = t.sum(axis=1)
    settled = t_sum > 0.0
    if not settled.any():
        return float("nan")
    w = t[settled] / t_sum[settled, None]
    nll = -(w * np.log(p[settled])).sum(axis=1)
    return float(np.mean(nll))


def compute_ex_top_k_roi(
    stake_yen: np.ndarray,
    return_yen: np.ndarray,
    k: int = 5,
) -> float:
    """ROI (%) after removing the k highest-payout tickets to test tail-dependency."""
    stk = np.asarray(stake_yen, dtype=np.float64)
    ret = np.asarray(return_yen, dtype=np.float64)
    if len(stk) <= k:
        return 0.0
    order = np.argsort(ret)[::-1]
    keep = order[int(k):]
    denom = float(stk[keep].sum())
    if denom <= 0.0:
        return 0.0
    return float(100.0 * ret[keep].sum() / denom)


def day_block_bootstrap_roi_ci(
    race_dates: Sequence,
    stake_yen: np.ndarray,
    return_yen: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float]:
    """Non-parametric day-block bootstrap confidence interval for ROI (%).

    Resamples complete race dates with replacement so intra-day correlation across bets
    is preserved faithfully.
    """
    df = pd.DataFrame(
        {
            "day": normalize_ts_series(pd.Series(race_dates)).dt.normalize().to_numpy(),
            "stake": np.asarray(stake_yen, dtype=np.float64),
            "ret": np.asarray(return_yen, dtype=np.float64),
        }
    )
    daily = df.groupby("day", sort=True)[["stake", "ret"]].sum()
    if len(daily) == 0:
        return (0.0, 0.0)
    d_stk = daily["stake"].to_numpy(dtype=np.float64)
    d_ret = daily["ret"].to_numpy(dtype=np.float64)
    n_days = len(d_stk)

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_days, size=(int(n_boot), n_days))
    b_stk = d_stk[idx].sum(axis=1)
    b_ret = d_ret[idx].sum(axis=1)
    rois = np.where(b_stk > 0.0, 100.0 * b_ret / b_stk, 0.0)
    lo = float(np.quantile(rois, alpha / 2.0))
    hi = float(np.quantile(rois, 1.0 - alpha / 2.0))
    return (round(lo, 2), round(hi, 2))


def compute_net_account_metrics(
    ledger: pd.DataFrame,
    initial_bankroll_yen: float = 300_000.0,
    monthly_fee_yen: float = 0.0,
    n_months: int | None = None,
    stake_col: str = "stake_yen",
    return_col: str = "return_yen",
    refunded_col: str = "refunded",
) -> Dict[str, object]:
    """Compute Net Profit, Net MDD (%), Net MDD (JPY), Annualized Calmar, Ex-Top3/5, and streak stats."""
    df = ledger.copy()
    df["race_date"] = normalize_ts_series(df["race_date"])
    sort_cols = ["race_date", "cutoff_ts", "race_id"] if "cutoff_ts" in df.columns else ["race_date", "race_id"]
    df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    stk = df[stake_col].to_numpy(dtype=np.float64)
    ret = df[return_col].to_numpy(dtype=np.float64)
    ref = df[refunded_col].astype(bool).to_numpy() if refunded_col in df.columns else np.zeros(len(df), dtype=bool)
    is_hit = (ret > 0.0) & (~ref)

    months = df["race_date"].dt.to_period("M")
    all_months = sorted(months.unique())
    n_mo = int(n_months) if n_months is not None else max(len(all_months), 1)
    total_fee = float(monthly_fee_yen) * n_mo

    # Build net equity path with monthly fee charged on first bet of each calendar month
    bal = float(initial_bankroll_yen)
    peak = bal
    max_dd_yen = 0.0
    max_dd_pct = 0.0
    billed: set[str] = set()
    equity = np.empty(len(df), dtype=np.float64)

    for i in range(len(df)):
        ym = str(months.iloc[i])
        if ym not in billed:
            billed.add(ym)
            bal -= float(monthly_fee_yen)
        bal += ret[i] - stk[i]
        equity[i] = bal
        if bal > peak:
            peak = bal
        dd_yen = peak - bal
        dd_pct = 100.0 * dd_yen / peak if peak > 0.0 else 0.0
        if dd_yen > max_dd_yen:
            max_dd_yen = dd_yen
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct

    # Account for any zero-bet billing months if n_months > len(billed)
    extra_months = max(0, n_mo - len(billed))
    final_bal = float(initial_bankroll_yen) + float(ret.sum() - stk.sum()) - total_fee
    if extra_months > 0:
        dd_yen = max(0.0, peak - final_bal)
        dd_pct = 100.0 * dd_yen / peak if peak > 0.0 else 0.0
        max_dd_yen = max(max_dd_yen, dd_yen)
        max_dd_pct = max(max_dd_pct, dd_pct)

    years = n_mo / 12.0
    cagr_pct = (
        100.0 * ((final_bal / float(initial_bankroll_yen)) ** (1.0 / years) - 1.0)
        if final_bal > 0.0 and years > 0.0
        else -100.0
    )
    calmar = (cagr_pct / max_dd_pct) if max_dd_pct > 1e-9 else float("inf")

    # Max losing streak (ignoring refunds)
    max_streak = 0
    cur_streak = 0
    for h, r in zip(is_hit, ref):
        if r:
            continue
        if h:
            cur_streak = 0
        else:
            cur_streak += 1
            if cur_streak > max_streak:
                max_streak = cur_streak

    hits_per_month = df.assign(_hit=is_hit).groupby(months)["_hit"].sum()
    zero_hit_months = int((hits_per_month == 0).sum()) + extra_months

    total_stk = float(stk.sum())
    total_ret = float(ret.sum())
    roi_pct = 100.0 * total_ret / total_stk if total_stk > 0.0 else 0.0
    ci95 = day_block_bootstrap_roi_ci(df["race_date"], stk, ret)

    return {
        "bets": int(len(df)),
        "hits": int(is_hit.sum()),
        "refunds": int(ref.sum()),
        "stake_yen": round(total_stk, 2),
        "return_yen": round(total_ret, 2),
        "roi_pct": round(roi_pct, 2),
        "ci95_pct": list(ci95),
        "ex_top3_pct": round(compute_ex_top_k_roi(stk, ret, k=3), 2),
        "ex_top5_pct": round(compute_ex_top_k_roi(stk, ret, k=5), 2),
        "fee_yen": round(total_fee, 2),
        "net_profit_yen": round(final_bal - float(initial_bankroll_yen), 2),
        "final_net_balance_yen": round(final_bal, 2),
        "net_mdd_pct": round(max_dd_pct, 2),
        "net_mdd_yen": round(max_dd_yen, 2),
        "net_calmar": round(calmar, 2),
        "zero_hit_months": zero_hit_months,
        "max_losing_streak": int(max_streak),
    }


def verify_prefix_poison_invariance(
    df: pd.DataFrame,
    pipeline_fn: Callable[[pd.DataFrame], np.ndarray],
    cutoff_date: str | pd.Timestamp,
    poison_cols: Sequence[str],
    date_col: str = "race_date",
    atol: float = 0.0,
) -> Dict[str, object]:
    """Bit-exact prefix-poison leak verifier.

    Corrupts all rows strictly at/after `cutoff_date` in `poison_cols` and asserts that
    predictions for all rows strictly BEFORE `cutoff_date` change by at most `atol` (default 0.0).
    """
    cutoff = normalize_ts_scalar(cutoff_date)
    dates = normalize_ts_series(df[date_col])
    prefix_mask = (dates < cutoff).to_numpy()
    future_mask = (dates >= cutoff).to_numpy()
    if not prefix_mask.any() or not future_mask.any():
        raise ValueError("cutoff_date must partition df into non-empty prefix and future subsets")

    clean_pred = np.asarray(pipeline_fn(df.copy()), dtype=np.float64)

    poisoned = df.copy()
    for col in poison_cols:
        if col in poisoned.columns:
            if pd.api.types.is_numeric_dtype(poisoned[col]):
                poisoned.loc[future_mask, col] = -99999.0
            else:
                poisoned.loc[future_mask, col] = "__POISONED__"

    poisoned_pred = np.asarray(pipeline_fn(poisoned), dtype=np.float64)
    diff = np.abs(clean_pred[prefix_mask] - poisoned_pred[prefix_mask])
    max_abs_err = float(diff.max()) if diff.size > 0 else 0.0
    passed = bool(max_abs_err <= float(atol))
    return {
        "passed": passed,
        "max_abs_err": max_abs_err,
        "n_prefix_rows": int(prefix_mask.sum()),
        "n_poisoned_rows": int(future_mask.sum()),
    }


def verify_intraday_invariance(
    df: pd.DataFrame,
    pipeline_fn: Callable[[pd.DataFrame], np.ndarray],
    target_day: str | pd.Timestamp,
    split_cutoff_ts: str | pd.Timestamp,
    poison_cols: Sequence[str],
    atol: float = 0.0,
) -> Dict[str, object]:
    """Bit-exact intraday leak verifier.

    Corrupts later races on `target_day` (`cutoff_ts >= split_cutoff_ts`) and verifies that
    earlier races on the same day (`cutoff_ts < split_cutoff_ts`) are completely unaffected.
    """
    day = normalize_ts_scalar(target_day).normalize()
    split_ts = normalize_ts_scalar(split_cutoff_ts)
    dates = normalize_ts_series(df["race_date"]).dt.normalize()
    cutoffs = normalize_ts_series(df["cutoff_ts"])

    early_mask = ((dates == day) & (cutoffs < split_ts)).to_numpy()
    late_mask = ((dates == day) & (cutoffs >= split_ts)).to_numpy()
    if not early_mask.any() or not late_mask.any():
        raise ValueError("target_day and split_cutoff_ts must produce non-empty early and late intraday slices")

    clean_pred = np.asarray(pipeline_fn(df.copy()), dtype=np.float64)

    poisoned = df.copy()
    for col in poison_cols:
        if col in poisoned.columns:
            if pd.api.types.is_numeric_dtype(poisoned[col]):
                poisoned.loc[late_mask, col] = -77777.0
            else:
                poisoned.loc[late_mask, col] = "__INTRADAY_POISON__"

    poisoned_pred = np.asarray(pipeline_fn(poisoned), dtype=np.float64)
    diff = np.abs(clean_pred[early_mask] - poisoned_pred[early_mask])
    max_abs_err = float(diff.max()) if diff.size > 0 else 0.0
    passed = bool(max_abs_err <= float(atol))
    return {
        "passed": passed,
        "max_abs_err": max_abs_err,
        "n_early_rows": int(early_mask.sum()),
        "n_late_rows": int(late_mask.sum()),
    }
