"""Synthetic unit & causality tests for Stage B calibration and BLEND A portfolio execution."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sklearn.linear_model import LogisticRegression

from keiba_causal_ml.evaluation import (
    compute_net_account_metrics,
    verify_intraday_invariance,
    verify_prefix_poison_invariance,
)
from keiba_causal_ml.policy import (
    BankrollConfig,
    attach_model_disagreement,
    build_blend_a_tickets,
    compute_causal_agreement_gate,
    parse_race_number,
    simulate_bankroll,
)
from keiba_causal_ml.stage_b import (
    QuarterlySlidingStageB,
    assert_live_predictions,
)


def _make_synthetic_stage_b_df() -> pd.DataFrame:
    rng = np.random.default_rng(2026)
    dates = pd.date_range("2024-01-06", "2025-09-28", freq="4D")
    rows = []
    for d in dates:
        for rno in (2, 6, 11):
            rid = f"9999{d.strftime('%m%d')}050101{rno:02d}"
            cutoff = d + pd.Timedelta(hours=9 + rno)
            base_p = float(rng.uniform(0.02, 0.12))
            odds = round(float(0.82 / base_p), 1)
            p_tab = float(np.clip(base_p * rng.uniform(0.75, 1.45), 0.005, 0.5))
            p_mitra = float(np.clip(p_tab * rng.uniform(0.85, 1.15), 0.005, 0.5))
            hit = int(rng.random() < (0.5 * (p_tab + p_mitra)))
            ret_mult = odds * float(rng.uniform(0.88, 1.02)) if hit else 0.0
            rows.append(
                {
                    "race_id": rid,
                    "race_date": d,
                    "cutoff_ts": cutoff,
                    "selection": "0102",
                    "odds": odds,
                    "base_p": base_p,
                    "p_tab": p_tab,
                    "p_mitra": p_mitra,
                    "label_win": hit,
                    "return_mult": ret_mult,
                    "refunded": False,
                    "label_available_at": d + pd.Timedelta(days=1),
                }
            )
    return pd.DataFrame(rows)


def test_live_prediction_non_degeneracy_guard() -> None:
    base_p = np.array([0.05, 0.10, 0.20])
    with pytest.raises(RuntimeError, match="Degenerate fallback"):
        assert_live_predictions(base_p + 1e-6, base_p, min_max_abs_diff=1e-4)

    stats = assert_live_predictions(np.array([0.07, 0.09, 0.25]), base_p, min_max_abs_diff=1e-4)
    assert stats["max_abs_diff"] > 1e-4


def test_quarterly_sliding_stage_b_and_prefix_invariance() -> None:
    df = _make_synthetic_stage_b_df()
    q_starts = [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-04-01"), pd.Timestamp("2025-07-01")]
    stage_b = QuarterlySlidingStageB(window_months=12, min_train_rows=30)

    cal_a, logs_a = stage_b.calibrate_member_stream(df, "p_tab", q_starts, tag="tabicl")
    cal_b, _ = stage_b.calibrate_member_stream(df, "p_mitra", q_starts, tag="mitra")
    assert len(logs_a) == 3
    ens = stage_b.combine_equal_weight(cal_a, cal_b)
    assert len(ens) == len(cal_a)
    assert np.allclose(ens["p_cal"], 0.5 * (cal_a["p_cal"].to_numpy() + cal_b["p_cal"].to_numpy()))

    # Prefix-poison check: corrupting Q3 2025 labels leaves Q1-Q2 2025 bit-exact (0.0)
    def cal_pipe(frame: pd.DataFrame) -> np.ndarray:
        c, _ = stage_b.calibrate_member_stream(frame, "p_tab", q_starts, tag="tabicl")
        # Align back to full frame length (0 outside OOS)
        merged = frame[["race_id", "selection"]].merge(c[["race_id", "selection", "mu_cal"]], on=["race_id", "selection"], how="left")
        return merged["mu_cal"].fillna(0.0).to_numpy(dtype=np.float64)

    pp = verify_prefix_poison_invariance(
        df,
        cal_pipe,
        cutoff_date="2025-07-01",
        poison_cols=["label_win", "return_mult"],
        atol=0.0,
    )
    assert pp["passed"] is True
    assert pp["max_abs_err"] == 0.0


def test_policy_disagreement_blend_a_and_bankroll_math() -> None:
    df = _make_synthetic_stage_b_df()
    q_starts = [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-04-01"), pd.Timestamp("2025-07-01")]
    stage_b = QuarterlySlidingStageB(window_months=12, min_train_rows=30)
    cal_a, _ = stage_b.calibrate_member_stream(df, "p_tab", q_starts, tag="tabicl")
    cal_b, _ = stage_b.calibrate_member_stream(df, "p_mitra", q_starts, tag="mitra")
    ens = stage_b.combine_equal_weight(cal_a, cal_b)

    # Must reject leaked outcome column
    leaked = ens.copy()
    leaked["return_yen"] = 0.0
    with pytest.raises(ValueError, match="Outcome columns leaked"):
        attach_model_disagreement(leaked, {"a": cal_a, "b": cal_b}, ["a", "b"])

    ens_d = attach_model_disagreement(ens, {"a": cal_a, "b": cal_b}, ["a", "b"])
    assert (parse_race_number(ens_d["race_id"]) == ens_d["race_no"].to_numpy()).all()

    # Intraday invariance of causal agreement gate
    target_day = pd.to_datetime(ens_d["race_date"]).unique()[20]
    def gate_pipe(frame: pd.DataFrame) -> np.ndarray:
        keep, _ = compute_causal_agreement_gate(frame, quantile=0.75, min_past_samples=15)
        return keep.astype(np.float64)

    intra = verify_intraday_invariance(
        ens_d,
        gate_pipe,
        target_day=target_day,
        split_cutoff_ts=pd.Timestamp(target_day) + pd.Timedelta(hours=14),
        poison_cols=["disagree_ratio"],
        atol=0.0,
    )
    assert intra["passed"] is True
    assert intra["max_abs_err"] == 0.0

    # Build BLEND A tickets (both legs restricted to 1R-9R, flat 300 yen)
    wp_cand = ens_d[["race_id", "race_date", "cutoff_ts", "selection", "odds"]].copy()
    wp_cand["er_model"] = 1.12
    tickets = build_blend_a_tickets(
        ens_d,
        wp_cand,
        quinella_min_er=0.80,
        winplace_min_er=1.08,
        max_race_no=9,
        flat_stake_yen=300,
    )
    assert not tickets.empty
    assert (parse_race_number(tickets["race_id"]) <= 9).all()
    assert (tickets["stake_yen"] == 300).all()

    # Exact 300-yen flat payout & fee accounting
    settled = pd.DataFrame(
        {
            "race_id": ["9999010505010101", "9999011205010102", "9999020205010103"],
            "race_date": pd.to_datetime(["2025-01-05", "2025-01-12", "2025-02-02"]),
            "cutoff_ts": pd.to_datetime(["2025-01-05 10:00", "2025-01-12 11:00", "2025-02-02 10:00"]),
            "return_mult": [0.0, 20.0, 0.0],
        }
    )
    sim_flat = simulate_bankroll(
        settled,
        BankrollConfig(initial_bankroll_yen=300_000.0, mode="flat", flat_stake_yen=300, monthly_fee_yen=2_090.0),
    )
    # 3 bets * 300 = 900 stake, return = 300 * 20 = 6000, 2 billing months * 2090 = 4180 fee
    expected_final = 300_000.0 + 6_000.0 - 900.0 - 4_180.0
    assert sim_flat["sim_net_balance_yen"].iloc[-1] == pytest.approx(expected_final)

    sim_ratch = simulate_bankroll(
        settled,
        BankrollConfig(initial_bankroll_yen=300_000.0, mode="ratchet_volcap", base_unit_frac=0.005, monthly_fee_yen=2_090.0),
    )
    assert (sim_ratch["sim_stake_yen"] % 100.0 == 0.0).all()

    # Ratchet drawdown throttle: after crossing +25% HWM (+75k -> 375k+), drawdown toward 300k floor must shrink stake
    dd_df = pd.DataFrame(
        {
            "race_id": ["9999010505010101", "9999011205010102", "9999011905010103", "9999012605010104"],
            "race_date": pd.to_datetime(["2025-01-05", "2025-01-12", "2025-01-19", "2025-01-26"]),
            "cutoff_ts": pd.to_datetime(["2025-01-05 10:00", "2025-01-12 10:00", "2025-01-19 10:00", "2025-01-26 10:00"]),
            "return_mult": [60.0, 0.0, 0.0, 0.0],
        }
    )
    sim_dd = simulate_bankroll(
        dd_df,
        BankrollConfig(
            initial_bankroll_yen=300_000.0,
            mode="ratchet_volcap",
            base_unit_frac=0.005,
            hwm_milestone_step=0.25,
            ratchet_min_mult=0.40,
            daily_cap_frac=0.50,
            weekly_cap_frac=0.50,
            max_bet_yen=100_000,
            monthly_fee_yen=0.0,
        ),
    )
    # Day 2 starts at ~388.5k (crossed +25% milestone -> locked floor 300k); Day 3/4 drop slightly -> stake strictly non-increasing
    assert sim_dd["sim_stake_yen"].iloc[1] > sim_dd["sim_stake_yen"].iloc[0]
    assert sim_dd["sim_stake_yen"].iloc[3] <= sim_dd["sim_stake_yen"].iloc[1]
    # Direct drawdown below HWM toward locked floor must strictly throttle stake below unthrottled sod_bal * base_unit_frac
    dd_deep = pd.DataFrame(
        {
            "race_id": ["9999010505010101", "9999011205010102", "9999011905010103"],
            "race_date": pd.to_datetime(["2025-01-05", "2025-01-12", "2025-01-19"]),
            "cutoff_ts": pd.to_datetime(["2025-01-05 10:00", "2025-01-12 10:00", "2025-01-19 10:00"]),
            "return_mult": [60.0, 0.0, 0.0],
        }
    )
    sim_deep = simulate_bankroll(
        dd_deep,
        BankrollConfig(
            initial_bankroll_yen=300_000.0,
            mode="ratchet_volcap",
            base_unit_frac=0.15,
            hwm_milestone_step=0.25,
            ratchet_min_mult=0.40,
            daily_cap_frac=0.50,
            weekly_cap_frac=0.50,
            max_bet_yen=500_000,
            monthly_fee_yen=0.0,
        ),
    )
    # Day 2 loses 15% of bankroll from HWM -> Day 3 stake MUST shrink below Day 2 stake (anti-martingale throttle)
    assert sim_deep["sim_stake_yen"].iloc[2] < sim_deep["sim_stake_yen"].iloc[1]


def test_stage_b_inner_oof_payoff_and_sparse_fallback() -> None:
    df = _make_synthetic_stage_b_df()
    q_starts = [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-04-01"), pd.Timestamp("2025-07-01")]
    stage_b = QuarterlySlidingStageB(window_months=12, min_train_rows=30, n_inner_folds=4, min_inner_hits=3)

    _, logs = stage_b.calibrate_member_stream(df, "p_tab", q_starts, tag="tabicl")
    assert len(logs) == 3
    assert all(lg.oof_payoff_rows > 0 for lg in logs)
    assert any(not lg.payoff_fallback for lg in logs)

    # Sparse positive hits in history -> graceful conservative identity fallback (a=1.0, b=0.0)
    sparse = df.copy()
    sparse.loc[sparse["race_date"] < pd.Timestamp("2025-04-01"), "label_win"] = 0
    sparse.loc[sparse["race_date"] < pd.Timestamp("2025-04-01"), "return_mult"] = 0.0
    _, logs_fb = stage_b.calibrate_member_stream(sparse, "p_tab", [pd.Timestamp("2025-01-01")], tag="sparse")
    assert logs_fb[0].payoff_fallback is True
    assert logs_fb[0].pay_a == 1.0
    assert logs_fb[0].pay_b == 0.0


def test_stage_b_causal_p_raw_timestamp_guard_and_adapter_wiring() -> None:
    df = _make_synthetic_stage_b_df()
    df["log_base_p"] = np.log(df["base_p"].to_numpy(dtype=np.float64))
    df["f_diff"] = df["p_tab"] - df["base_p"]
    q_starts = [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-04-01"), pd.Timestamp("2025-07-01")]
    stage_b = QuarterlySlidingStageB(window_months=12, min_train_rows=30, n_inner_folds=4)

    # 1. Explicit p_raw_fit_at > cutoff_ts must fail loudly
    bad_fit = df.copy()
    bad_fit["p_raw_fit_at"] = bad_fit["cutoff_ts"] - pd.Timedelta(hours=1)
    bad_fit.loc[bad_fit.index[10], "p_raw_fit_at"] = bad_fit.loc[bad_fit.index[10], "cutoff_ts"] + pd.Timedelta(minutes=1)
    with pytest.raises(ValueError, match="Causal OOF violation in 'p_raw_fit_at'"):
        stage_b.calibrate_member_stream(bad_fit, "p_tab", q_starts, tag="leaky_fit")

    bad_ready = df.copy()
    bad_ready["p_raw_ready_at"] = bad_ready["cutoff_ts"]
    bad_ready.loc[bad_ready.index[5], "p_raw_ready_at"] = bad_ready.loc[bad_ready.index[5], "cutoff_ts"] + pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="Causal OOF violation in 'p_raw_ready_at'"):
        stage_b.calibrate_member_stream(bad_ready, "p_tab", q_starts, tag="leaky_ready")

    # 2. fit_predict_with_adapter works with both TabularProbAdapter protocol and sklearn estimator
    class _MockAdapter:
        def fit_predict_proba(self, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
            clf = LogisticRegression(C=1.0, max_iter=500)
            clf.fit(X_train, y_train.astype(int))
            return clf.predict_proba(X_test)[:, 1]

    cal_proto, logs_proto = stage_b.fit_predict_with_adapter(
        df, ["log_base_p", "f_diff"], _MockAdapter(), q_starts, tag="proto_adapter"
    )
    cal_sk, logs_sk = stage_b.fit_predict_with_adapter(
        df, ["log_base_p", "f_diff"], LogisticRegression(C=1.0, max_iter=500), q_starts, tag="sk_adapter"
    )
    assert len(logs_proto) == 3 and len(logs_sk) == 3
    assert np.allclose(cal_proto["mu_cal"].to_numpy(), cal_sk["mu_cal"].to_numpy(), atol=1e-9)

    # 3. Prefix-poison invariance through fit_predict_with_adapter (0.0 error on Q1-Q2 when Q3 poisoned)
    def adapter_pipe(frame: pd.DataFrame) -> np.ndarray:
        c, _ = stage_b.fit_predict_with_adapter(
            frame, ["log_base_p", "f_diff"], LogisticRegression(C=1.0, max_iter=500), q_starts, tag="sk_adapter"
        )
        m = frame[["race_id", "selection"]].merge(c[["race_id", "selection", "mu_cal"]], on=["race_id", "selection"], how="left")
        return m["mu_cal"].fillna(0.0).to_numpy(dtype=np.float64)

    pp = verify_prefix_poison_invariance(
        df,
        adapter_pipe,
        cutoff_date="2025-07-01",
        poison_cols=["label_win", "return_mult"],
        atol=0.0,
    )
    assert pp["passed"] is True
    assert pp["max_abs_err"] == 0.0


def test_stage_b_tz_aware_tokyo_timestamps() -> None:
    df = _make_synthetic_stage_b_df()
    df["log_base_p"] = np.log(np.clip(df["base_p"].to_numpy(float), 1e-4, 0.99))
    df["f_diff"] = df["p_tab"] - df["base_p"]
    for col in ("race_date", "cutoff_ts", "label_available_at"):
        df[col] = pd.to_datetime(df[col]).dt.tz_localize("Asia/Tokyo")
    q_starts = [
        pd.Timestamp("2025-01-01", tz="Asia/Tokyo"),
        pd.Timestamp("2025-04-01", tz="Asia/Tokyo"),
        pd.Timestamp("2025-07-01", tz="Asia/Tokyo"),
    ]
    stage_b = QuarterlySlidingStageB(window_months=12, min_train_rows=30)
    cal_tz, logs_tz = stage_b.fit_predict_with_adapter(
        df, ["log_base_p", "f_diff"], LogisticRegression(C=1.0, max_iter=500), q_starts, tag="tz_tokyo"
    )
    assert len(logs_tz) == 3
    assert len(cal_tz) > 0
    assert cal_tz["mu_cal"].notna().all()

    # Tz-aware causal violation must still raise ValueError (not TypeError)
    bad_tz = df.copy()
    bad_tz["p_raw_ready_at"] = bad_tz["cutoff_ts"]
    bad_tz.loc[bad_tz.index[3], "p_raw_ready_at"] = bad_tz.loc[bad_tz.index[3], "cutoff_ts"] + pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="Causal OOF violation in 'p_raw_ready_at'"):
        stage_b.calibrate_member_stream(bad_tz, "p_tab", q_starts, tag="tz_leaky")


def test_bankroll_refunded_budget_restoration_and_empty_month_fee_parity() -> None:
    # 1a. Default strictly causal EOD refund restoration: same-day slot stays consumed,
    #     while weekly budget is restored at end-of-day for the next race day in the same ISO week.
    weekend = pd.DataFrame(
        {
            "race_id": ["9999010405010101", "9999010405010102", "9999010505010201"],
            "race_date": pd.to_datetime(["2025-01-04", "2025-01-04", "2025-01-05"]),
            "cutoff_ts": pd.to_datetime(["2025-01-04 10:00", "2025-01-04 11:00", "2025-01-05 10:00"]),
            "return_mult": [99.0, 0.0, 0.0],
            "refunded": [True, False, False],
        }
    )
    cfg_eod = BankrollConfig(
        initial_bankroll_yen=100_000.0,
        mode="ratchet_volcap",
        base_unit_frac=0.02,  # 2,000 yen per ticket
        daily_cap_frac=0.02,  # 2,000 yen daily cap
        weekly_cap_frac=0.02,  # 2,000 yen weekly cap
        max_bet_yen=5_000,
        monthly_fee_yen=0.0,
    )
    sim_eod = simulate_bankroll(weekend, cfg_eod)
    # Ticket 0 (Sat R1) refunded -> return equals stake (2000), net P&L = 0
    assert bool(sim_eod["sim_refunded"].iloc[0]) is True
    assert sim_eod["sim_stake_yen"].iloc[0] == pytest.approx(2_000.0)
    assert sim_eod["sim_return_yen"].iloc[0] == pytest.approx(2_000.0)
    assert sim_eod["sim_net_balance_yen"].iloc[0] == pytest.approx(100_000.0)
    # Ticket 1 (Sat R2, same day) does NOT reuse unconfirmed intraday refund slot -> stake = 0
    assert sim_eod["sim_stake_yen"].iloc[1] == pytest.approx(0.0)
    # Ticket 2 (Sun R1, next day same ISO week) gets weekly budget restored after Sat EOD -> full 2,000 yen
    assert sim_eod["sim_stake_yen"].iloc[2] == pytest.approx(2_000.0)
    assert sim_eod["sim_net_balance_yen"].iloc[2] == pytest.approx(98_000.0)

    # 1b. Opt-in immediate intraday restoration (`restore_refund_budget_intraday=True`)
    cfg_intraday = BankrollConfig(
        initial_bankroll_yen=100_000.0,
        mode="ratchet_volcap",
        base_unit_frac=0.02,
        daily_cap_frac=0.02,
        weekly_cap_frac=0.02,
        max_bet_yen=5_000,
        monthly_fee_yen=0.0,
        restore_refund_budget_intraday=True,
    )
    sim_intra = simulate_bankroll(weekend.iloc[:2].copy(), cfg_intraday)
    assert sim_intra["sim_stake_yen"].iloc[0] == pytest.approx(2_000.0)
    assert sim_intra["sim_stake_yen"].iloc[1] == pytest.approx(2_000.0)
    assert sim_intra["sim_net_balance_yen"].iloc[1] == pytest.approx(98_000.0)

    # 2. Empty intervening month (Feb 2025) + trailing empty month (Apr 2025) exact fee parity
    gapped = pd.DataFrame(
        {
            "race_id": ["9999011205010101", "9999030905010102"],
            "race_date": pd.to_datetime(["2025-01-12", "2025-03-09"]),
            "cutoff_ts": pd.to_datetime(["2025-01-12 10:00", "2025-03-09 10:00"]),
            "return_mult": [0.0, 10.0],
            "refunded": [False, False],
        }
    )
    sim_gap = simulate_bankroll(
        gapped,
        BankrollConfig(
            initial_bankroll_yen=300_000.0,
            mode="flat",
            flat_stake_yen=300,
            monthly_fee_yen=2_090.0,
            charge_empty_months=True,
            start_month="2025-01",
            end_month="2025-04",
        ),
    )
    # 4 calendar months (Jan, Feb, Mar, Apr) * 2090 = 8360 total fees
    assert sim_gap["sim_fee_yen"].sum() == pytest.approx(4 * 2_090.0)
    assert sim_gap["sim_unbilled_gap_fees_yen"].sum() == pytest.approx(2 * 2_090.0)
    net = compute_net_account_metrics(
        sim_gap,
        initial_bankroll_yen=300_000.0,
        monthly_fee_yen=2_090.0,
        n_months=4,
        stake_col="sim_stake_yen",
        return_col="sim_return_yen",
        refunded_col="sim_refunded",
    )
    assert sim_gap["sim_net_balance_yen"].iloc[-1] == pytest.approx(net["final_net_balance_yen"])


def test_blend_a_filters_and_flat_bankroll_floor() -> None:
    # 1. Quinella min_p (0.005) and max_odds (200.0) + Win+Place max_per_race (2)
    q_cand = pd.DataFrame(
        {
            "race_id": ["9999010505010101", "9999010505010102", "9999010505010103"],
            "race_date": pd.to_datetime(["2025-01-05"] * 3),
            "selection": ["0102", "0304", "0506"],
            "odds": [50.0, 250.0, 150.0],  # row 1 > 200.0 -> rejected
            "p_cal": [0.03, 0.01, 0.004],  # row 2 < 0.005 -> rejected
            "er_cal": [1.50, 2.50, 1.20],
            "disagree_ratio": [0.1, 0.1, 0.1],
        }
    )
    wp_cand = pd.DataFrame(
        {
            "race_id": ["9999010505010101"] * 4,
            "race_date": pd.to_datetime(["2025-01-05"] * 4),
            "selection": ["01", "02", "03", "04"],
            "odds": [5.0, 6.0, 7.0, 8.0],
            "er_model": [1.10, 1.35, 1.25, 1.15],
        }
    )
    slate = build_blend_a_tickets(
        q_cand,
        wp_cand,
        min_past_samples=100,  # skip agree cutoff on 3 synthetic rows
        quinella_min_p=0.005,
        quinella_max_odds=200.0,
        winplace_max_per_race=2,
    )
    q_out = slate.loc[slate["ticket_leg"] == "quinella_satellite"]
    wp_out = slate.loc[slate["ticket_leg"] == "winplace_core"]
    assert list(q_out["selection"]) == ["0102"]
    assert sorted(wp_out["selection"].tolist()) == ["02", "03"]  # top 2 by er_model (1.35, 1.25)

    # 2. Flat bankroll floor (allow_negative_balance=False) prevents overdraft strictly from start-of-day cash
    tickets = pd.DataFrame(
        {
            "race_id": ["9999010505010101", "9999010505010102", "9999010505010103"],
            "race_date": pd.to_datetime(["2025-01-05"] * 3),
            "cutoff_ts": pd.to_datetime(["2025-01-05 10:00", "2025-01-05 11:00", "2025-01-05 12:00"]),
            "return_mult": [0.0, 0.0, 0.0],
            "refunded": [False, False, False],
        }
    )
    sim_floor = simulate_bankroll(
        tickets,
        BankrollConfig(
            initial_bankroll_yen=600.0,
            mode="flat",
            flat_stake_yen=300,
            allow_negative_balance=False,
        ),
    )
    assert sim_floor["sim_stake_yen"].tolist() == [300.0, 300.0, 0.0]
    assert sim_floor["sim_net_balance_yen"].iloc[-1] == pytest.approx(0.0)


def test_mitra_v2_adapter_passes_explicit_hf_model_and_jockey_has_no_assert() -> None:
    import ast
    from pathlib import Path
    from keiba_causal_ml.stage_b.tfm_calibrator import MitraV2Adapter

    adapter = MitraV2Adapter(time_limit=60)
    assert adapter.hf_model == "autogluon/mitra-classifier-2"
    assert adapter.mitra_hyperparameters == {
        "MITRA": {"fine_tune": False, "hf_model": "autogluon/mitra-classifier-2"}
    }

    # Ensure jockey attribution runtime leak checks are not stripped by `python -O`.
    ja_path = Path(__file__).resolve().parents[1] / "src/keiba_causal_ml/stage_a/jockey_attribution.py"
    tree = ast.parse(ja_path.read_text(encoding="utf-8"))
    asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert asserts == []
