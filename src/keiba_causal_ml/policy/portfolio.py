"""Execution rules: 1R-9R filter, causal model-disagreement gate, BLEND A, and bankroll simulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from keiba_causal_ml._time import normalize_ts_series


FORBIDDEN_OUTCOME_COLS = frozenset(
    {
        "return_yen",
        "profit_yen",
        "label_win",
        "refunded",
        "finish_pos",
        "return_mult",
        "payout_yen",
    }
)


def parse_race_number(race_ids: pd.Series | Sequence[str]) -> np.ndarray:
    """Deterministically extract JRA race number (1..12) from 16-char race_id (known pre-race)."""
    s = pd.Series(race_ids, dtype="object").astype(str).str.strip()
    if s.empty:
        return np.array([], dtype=np.int64)
    if not (s.str.len() == 16).all():
        bad = s.loc[s.str.len() != 16].head(3).tolist()
        raise ValueError(f"Expected 16-char race_id, found invalid values: {bad}")
    tail = s.str[-2:]
    if not tail.str.isdigit().all():
        raise ValueError("Last two characters of race_id must be digits 01..12")
    rno = tail.astype(np.int64).to_numpy()
    if (rno < 1).any() or (rno > 12).any():
        raise ValueError("Parsed race number out of expected 1..12 range")
    return rno


def attach_model_disagreement(
    ensemble_df: pd.DataFrame,
    member_dfs: Mapping[str, pd.DataFrame],
    member_names: Sequence[str],
) -> pd.DataFrame:
    """Compute inter-model prediction dispersion strictly from zero-outcome pre-race probabilities.

    For two calibrated members (p1, p2):
      - sigma_disagree = 0.5 * |p1 - p2|
      - disagree_ratio = |p1 - p2| / max(p_mean, 1e-4)
    For K >= 3 members:
      - sigma_disagree = population std across K members
      - disagree_ratio = (2 * sigma_disagree) / max(p_mean, 1e-4)
    """
    leaked = FORBIDDEN_OUTCOME_COLS.intersection(ensemble_df.columns)
    if leaked:
        raise ValueError(f"Outcome columns leaked into pre-race ensemble_df: {sorted(leaked)}")

    out = ensemble_df.copy()
    out["race_id"] = out["race_id"].astype(str)
    out["selection"] = out["selection"].astype(str)
    out["race_date"] = normalize_ts_series(out["race_date"])
    out["race_no"] = parse_race_number(out["race_id"])

    p_mean = np.clip(out["p_cal"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
    k = len(member_names)
    if k <= 1:
        out["sigma_disagree"] = 0.0
        out["disagree_ratio"] = 0.0
        return out

    key_df = out[["race_id", "selection"]].copy()
    mats = []
    for name in member_names:
        mdf = member_dfs[name]
        mleaked = FORBIDDEN_OUTCOME_COLS.intersection(mdf.columns)
        if mleaked:
            raise ValueError(f"Outcome columns leaked into member_df '{name}': {sorted(mleaked)}")
        sub = mdf[["race_id", "selection", "p_cal"]].copy()
        sub["race_id"] = sub["race_id"].astype(str)
        sub["selection"] = sub["selection"].astype(str)
        m = key_df.merge(sub, on=["race_id", "selection"], how="left", validate="one_to_one")
        if m["p_cal"].isna().any():
            raise ValueError(f"Missing keys aligning member '{name}'")
        mats.append(np.clip(m["p_cal"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6))

    arr = np.vstack(mats)
    if k == 2:
        diff = np.abs(arr[0] - arr[1])
        sigma = 0.5 * diff
        ratio = diff / np.maximum(p_mean, 1e-4)
    else:
        sigma = np.std(arr, axis=0, ddof=0)
        ratio = (2.0 * sigma) / np.maximum(p_mean, 1e-4)

    out["sigma_disagree"] = sigma
    out["disagree_ratio"] = ratio
    return out


def compute_causal_agreement_gate(
    df: pd.DataFrame,
    quantile: float = 0.75,
    min_past_samples: int = 30,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly causal expanding-day quantile filter on `disagree_ratio`.

    For every race day `d`, the rejection threshold tau(d) is the empirical `quantile` of
    `disagree_ratio` computed strictly on days `< d`. Same-day and future races are never used.
    Rows with `disagree_ratio <= tau(d)` pass (and all rows pass while history < min_past_samples).
    """
    if "disagree_ratio" not in df.columns or "race_date" not in df.columns:
        raise ValueError("Expected 'disagree_ratio' and 'race_date' columns")

    dates = normalize_ts_series(df["race_date"]).dt.normalize()
    ratios = df["disagree_ratio"].to_numpy(dtype=np.float64)
    keep = np.ones(len(df), dtype=bool)
    thresholds = np.full(len(df), np.inf, dtype=np.float64)

    past_vals: list[float] = []
    for day in sorted(dates.unique()):
        idx = np.nonzero((dates == day).to_numpy())[0]
        if len(past_vals) >= int(min_past_samples):
            tau = float(np.quantile(np.asarray(past_vals, dtype=np.float64), float(quantile)))
            thresholds[idx] = tau
            keep[idx] = ratios[idx] <= tau
        # Append current day strictly AFTER deciding all races on `day`
        past_vals.extend(ratios[idx].tolist())

    return keep, thresholds


def build_blend_a_tickets(
    quinella_candidates: pd.DataFrame,
    winplace_candidates: pd.DataFrame,
    quinella_min_er: float = 1.10,
    winplace_min_er: float = 1.08,
    max_race_no: int = 9,
    agree_quantile: float = 0.75,
    min_past_samples: int = 30,
    flat_stake_yen: int = 300,
    quinella_min_p: float = 0.005,
    quinella_max_odds: float = 200.0,
    winplace_max_per_race: int = 2,
) -> pd.DataFrame:
    """Build the unified BLEND A ticket slate (Win+Place Core + Quinella Satellite, flat stake).

    Both legs restrict execution to races `1R..max_race_no` (default 1R-9R).
    Quinella leg applies the strictly causal `< race_date` model-agreement gate (`agree_quantile`),
    `er_cal >= quinella_min_er`, `p_cal >= quinella_min_p` (when `p_cal` is present), and
    `odds <= quinella_max_odds`.
    Win+Place Core leg applies `er >= winplace_min_er` and caps selections to the top
    `winplace_max_per_race` entries by expected return per race (and per `pool` if present).
    """
    q = quinella_candidates.copy()
    if "race_no" not in q.columns:
        q["race_no"] = parse_race_number(q["race_id"])
    q_agree, q_tau = compute_causal_agreement_gate(
        q,
        quantile=agree_quantile,
        min_past_samples=min_past_samples,
    )
    q["agree_pass"] = q_agree
    q["agree_threshold"] = q_tau
    q_mask = (
        (q["race_no"] >= 1)
        & (q["race_no"] <= int(max_race_no))
        & q["agree_pass"]
        & (q["er_cal"] >= float(quinella_min_er))
    )
    if "p_cal" in q.columns:
        q_mask = q_mask & (q["p_cal"].to_numpy(dtype=np.float64) >= float(quinella_min_p))
    if "odds" in q.columns:
        q_mask = q_mask & (q["odds"].to_numpy(dtype=np.float64) <= float(quinella_max_odds))
    q_sel = q.loc[q_mask].copy()
    q_sel["ticket_leg"] = "quinella_satellite"
    q_sel["stake_yen"] = int(flat_stake_yen)

    wp = winplace_candidates.copy()
    if "race_no" not in wp.columns:
        wp["race_no"] = parse_race_number(wp["race_id"])
    er_col = "er_model" if "er_model" in wp.columns else "er_cal"
    wp_sel = wp.loc[
        (wp["race_no"] >= 1) & (wp["race_no"] <= int(max_race_no)) & (wp[er_col] >= float(winplace_min_er))
    ].copy()
    if not wp_sel.empty and int(winplace_max_per_race) > 0:
        grp_cols = ["race_id", "pool"] if "pool" in wp_sel.columns else ["race_id"]
        wp_sel = (
            wp_sel.sort_values(grp_cols + [er_col, "selection"], ascending=[True] * len(grp_cols) + [False, True], kind="mergesort")
            .groupby(grp_cols, sort=False, group_keys=False)
            .head(int(winplace_max_per_race))
            .copy()
        )
    wp_sel["ticket_leg"] = "winplace_core"
    wp_sel["stake_yen"] = int(flat_stake_yen)

    common_cols = ["race_id", "race_date", "selection", "odds", "ticket_leg", "stake_yen"]
    if "cutoff_ts" in q_sel.columns and "cutoff_ts" in wp_sel.columns:
        common_cols.insert(2, "cutoff_ts")
    parts = [df[common_cols] for df in (q_sel, wp_sel) if not df.empty]
    if not parts:
        return pd.DataFrame(columns=common_cols)
    out = pd.concat(parts, ignore_index=True)
    sort_cols = ["race_date", "cutoff_ts", "race_id", "ticket_leg", "selection"] if "cutoff_ts" in out.columns else ["race_date", "race_id", "ticket_leg", "selection"]
    return out.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)


@dataclass
class BankrollConfig:
    initial_bankroll_yen: float = 300_000.0
    mode: str = "flat"  # "flat" or "ratchet_volcap"
    flat_stake_yen: int = 300
    base_unit_frac: float = 0.005  # used in ratchet_volcap mode
    hwm_milestone_step: float = 0.25  # +25% HWM milestone increments
    ratchet_min_mult: float = 0.40  # minimum throttle near locked floor
    daily_cap_frac: float = 0.04
    weekly_cap_frac: float = 0.10
    min_bet_yen: int = 100
    max_bet_yen: int = 5000
    monthly_fee_yen: float = 0.0
    charge_empty_months: bool = True
    start_month: Optional[str] = None
    end_month: Optional[str] = None
    restore_refund_budget_intraday: bool = False
    allow_negative_balance: bool = True


def simulate_bankroll(
    settled_tickets: pd.DataFrame,
    config: BankrollConfig,
) -> pd.DataFrame:
    """Simulate chronological bankroll equity strictly using start-of-day balances and monthly fees.

    Required columns: `race_id`, `race_date`, `return_mult` (realized payout per 1 yen staked).
    Optional column: `refunded` (bool). When `refunded=True`:
      - realized return equals `stake` (net P&L = 0.0 regardless of `return_mult`), and
      - by default (`restore_refund_budget_intraday=False`), the committed intraday daily
        risk slot remains consumed (preventing concurrent/same-day races from reusing an
        unconfirmed post-time refund) while the refunded stake is restored to `week_spent`
        at end-of-day for subsequent race days in the same week. Set
        `restore_refund_budget_intraday=True` to restore daily/weekly caps immediately.

    Continuous calendar-month billing (`charge_empty_months=True`):
      - Builds `pd.period_range(first_ym, last_ym, freq="M")` spanning `[start_month or first bet,
        end_month or last bet]`.
      - Deducts `monthly_fee_yen` for every unbilled intervening empty calendar month before
        entering the next race day (and any trailing empty months up to `end_month` at the end),
        ensuring exact net-balance parity with `compute_net_account_metrics(n_months=...)`.

    Output columns appended:
      `sim_stake_yen`, `sim_return_yen`, `sim_refunded`, `sim_fee_yen`,
      `sim_unbilled_gap_fees_yen`, `sim_net_balance_yen`.
    """
    if settled_tickets.empty:
        return pd.DataFrame()

    df = settled_tickets.copy()
    df["race_date"] = normalize_ts_series(df["race_date"])
    if "cutoff_ts" in df.columns:
        df["cutoff_ts"] = normalize_ts_series(df["cutoff_ts"])
    sort_cols = ["race_date", "cutoff_ts", "race_id"] if "cutoff_ts" in df.columns else ["race_date", "race_id"]
    df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    is_refunded = (
        df["refunded"].fillna(False).astype(bool).to_numpy()
        if "refunded" in df.columns
        else np.zeros(len(df), dtype=bool)
    )

    min_bet_ym = df["race_date"].min().to_period("M")
    max_bet_ym = df["race_date"].max().to_period("M")
    first_ym = pd.Period(config.start_month, freq="M") if config.start_month is not None else min_bet_ym
    last_ym = pd.Period(config.end_month, freq="M") if config.end_month is not None else max_bet_ym
    if first_ym > min_bet_ym:
        raise ValueError(f"start_month ({first_ym}) cannot be after earliest bet month ({min_bet_ym})")
    if last_ym < max_bet_ym:
        raise ValueError(f"end_month ({last_ym}) cannot be before latest bet month ({max_bet_ym})")
    if first_ym > last_ym:
        raise ValueError(f"start_month ({first_ym}) > end_month ({last_ym})")

    calendar_months = list(pd.period_range(first_ym, last_ym, freq="M"))

    bal = float(config.initial_bankroll_yen)
    hwm = bal
    billed_months: set[pd.Period] = set()
    week_spent: Dict[str, float] = {}
    day_spent: Dict[str, float] = {}

    stakes = np.zeros(len(df), dtype=np.float64)
    returns = np.zeros(len(df), dtype=np.float64)
    net_bals = np.zeros(len(df), dtype=np.float64)
    fees = np.zeros(len(df), dtype=np.float64)
    gap_fees = np.zeros(len(df), dtype=np.float64)

    for day, grp in df.groupby(df["race_date"].dt.normalize(), sort=True):
        ym = day.to_period("M")
        wk = f"{day.isocalendar().year}-W{day.isocalendar().week:02d}"

        # Bill any prior intervening empty calendar months before start-of-day balance
        gap_fee_today = 0.0
        if config.charge_empty_months:
            due_gap = [m for m in calendar_months if m < ym and m not in billed_months]
            if due_gap:
                for m in due_gap:
                    billed_months.add(m)
                gap_fee_today = float(config.monthly_fee_yen) * len(due_gap)
                bal -= gap_fee_today

        # Strictly start-of-day balance and high-water mark (zero intraday sizing lookahead)
        sod_bal = bal
        hwm = max(hwm, sod_bal)

        curr_fee_today = 0.0
        if ym not in billed_months:
            billed_months.add(ym)
            curr_fee_today = float(config.monthly_fee_yen)
            bal -= curr_fee_today

        fee_today = gap_fee_today + curr_fee_today

        day_key = str(day.date())
        day_budget = max(0.0, config.daily_cap_frac * sod_bal - day_spent.get(day_key, 0.0))
        wk_budget = max(0.0, config.weekly_cap_frac * sod_bal - week_spent.get(wk, 0.0))

        first_in_day = True
        day_refunded_stake = 0.0
        day_cash_rem = max(0.0, sod_bal - curr_fee_today)
        for idx, row in grp.iterrows():
            if config.mode == "flat":
                if config.allow_negative_balance or day_cash_rem >= float(config.flat_stake_yen):
                    stake = float(config.flat_stake_yen)
                else:
                    stake = 0.0
            elif config.mode == "ratchet_volcap":
                step_yen = max(1.0, config.hwm_milestone_step * config.initial_bankroll_yen)
                milestones = int(max(0.0, (hwm - config.initial_bankroll_yen) // step_yen))
                if milestones > 0:
                    locked_floor = config.initial_bankroll_yen + (milestones - 1) * step_yen
                    cushion = max(0.0, sod_bal - locked_floor)
                    ratchet_mult = float(np.clip(cushion / step_yen, config.ratchet_min_mult, 1.0))
                else:
                    ratchet_mult = 1.0
                raw_stake = sod_bal * config.base_unit_frac * ratchet_mult
                capped = min(raw_stake, day_budget, wk_budget, float(config.max_bet_yen))
                stake = float(int(capped // 100) * 100)
                if stake < config.min_bet_yen:
                    stake = 0.0
            else:
                raise ValueError(f"Unknown bankroll mode: {config.mode}")

            day_cash_rem = max(0.0, day_cash_rem - stake)
            day_budget = max(0.0, day_budget - stake)
            wk_budget = max(0.0, wk_budget - stake)
            day_spent[day_key] = day_spent.get(day_key, 0.0) + stake
            week_spent[wk] = week_spent.get(wk, 0.0) + stake

            if is_refunded[idx]:
                # Scratched / cancelled ticket: return exact stake (net P&L = 0)
                ret_yen = stake
                if config.restore_refund_budget_intraday:
                    day_budget += stake
                    wk_budget += stake
                    day_spent[day_key] = max(0.0, day_spent[day_key] - stake)
                    week_spent[wk] = max(0.0, week_spent[wk] - stake)
                else:
                    day_refunded_stake += stake
            else:
                ret_mult = float(row["return_mult"])
                ret_yen = stake * ret_mult
                bal += ret_yen - stake

            stakes[idx] = stake
            returns[idx] = ret_yen
            fees[idx] = fee_today if first_in_day else 0.0
            gap_fees[idx] = gap_fee_today if first_in_day else 0.0
            net_bals[idx] = bal
            first_in_day = False

        # Strictly causal end-of-day weekly budget restoration for post-time refunds
        if day_refunded_stake > 0.0:
            week_spent[wk] = max(0.0, week_spent[wk] - day_refunded_stake)

    # Deduct any trailing unbet calendar months up to end_month (0 yen when monthly_fee_yen=0)
    if config.charge_empty_months:
        trailing = [m for m in calendar_months if m not in billed_months]
        if trailing:
            trailing_fee = float(config.monthly_fee_yen) * len(trailing)
            bal -= trailing_fee
            fees[-1] += trailing_fee
            gap_fees[-1] += trailing_fee
            net_bals[-1] = bal

    df["sim_stake_yen"] = stakes
    df["sim_return_yen"] = returns
    df["sim_refunded"] = is_refunded
    df["sim_fee_yen"] = fees
    df["sim_unbilled_gap_fees_yen"] = gap_fees
    df["sim_net_balance_yen"] = net_bals
    return df
