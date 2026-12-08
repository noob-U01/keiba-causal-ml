"""Unit tests for NLL, day-block bootstrap CI, Ex-TopK, net account metrics, and leak verifiers."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd
import pytest

from keiba_causal_ml.evaluation import (
    compute_ex_top_k_roi,
    compute_net_account_metrics,
    day_block_bootstrap_roi_ci,
    race_pair_nll,
    race_win_nll,
    verify_prefix_poison_invariance,
)


def test_nll_with_dead_heat() -> None:
    probs = np.array([[0.5, 0.3, 0.2], [0.4, 0.4, 0.2]])
    # Race 0: single winner at 0; Race 1: dead-heat between 0 and 1
    target = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    expected = 0.5 * (-math.log(0.5) + (-0.5 * math.log(0.4) - 0.5 * math.log(0.4)))
    assert race_win_nll(probs, target) == pytest.approx(expected, abs=1e-9)
    assert race_pair_nll(probs, target) == pytest.approx(expected, abs=1e-9)


def test_ex_top_k_bootstrap_and_net_account_metrics() -> None:
    dates = pd.date_range("2025-01-05", periods=40, freq="7D")
    stakes = np.full(40, 300.0)
    returns = np.zeros(40)
    # 6 hits: one big, five moderate
    returns[[2, 8, 15, 22, 29, 36]] = [18_000.0, 4_500.0, 3_600.0, 3_000.0, 2_700.0, 2_400.0]

    ex3 = compute_ex_top_k_roi(stakes, returns, k=3)
    expected_ex3 = 100.0 * (3_000.0 + 2_700.0 + 2_400.0) / (37 * 300.0)
    assert ex3 == pytest.approx(expected_ex3, abs=1e-6)

    ci1 = day_block_bootstrap_roi_ci(dates, stakes, returns, n_boot=500, seed=7)
    ci2 = day_block_bootstrap_roi_ci(dates, stakes, returns, n_boot=500, seed=7)
    assert ci1 == ci2
    assert ci1[0] <= ci1[1]

    ledger = pd.DataFrame(
        {
            "race_id": [f"9999{d.strftime('%m%d')}01010101" for d in dates],
            "race_date": dates,
            "stake_yen": stakes,
            "return_yen": returns,
            "refunded": False,
        }
    )
    # Default mode: Pure Betting P&L (monthly_fee_yen=0.0)
    m_pure = compute_net_account_metrics(ledger, initial_bankroll_yen=300_000.0, n_months=10)
    expected_pure = float(returns.sum() - stakes.sum())
    assert m_pure["fee_yen"] == pytest.approx(0.0)
    assert m_pure["net_profit_yen"] == pytest.approx(expected_pure)
    assert m_pure["final_net_balance_yen"] == pytest.approx(300_000.0 + expected_pure)

    # Explicit optional monthly fee mode still supported
    m = compute_net_account_metrics(ledger, initial_bankroll_yen=300_000.0, monthly_fee_yen=2_090.0, n_months=10)
    expected_net = float(returns.sum() - stakes.sum()) - 10 * 2_090.0
    assert m["bets"] == 40
    assert m["hits"] == 6
    assert m["net_profit_yen"] == pytest.approx(expected_net)
    assert m["final_net_balance_yen"] == pytest.approx(300_000.0 + expected_net)
    assert m["net_mdd_pct"] >= 0.0
    assert m["max_losing_streak"] == 6


def test_prefix_poison_verifier_catches_leaky_pipeline() -> None:
    df = pd.DataFrame(
        {
            "race_date": pd.date_range("2025-01-01", periods=20, freq="D"),
            "x": np.linspace(0.0, 1.0, 20),
        }
    )

    def leaky_mean_pipe(frame: pd.DataFrame) -> np.ndarray:
        # Global mean leaks future rows into prefix!
        return np.full(len(frame), float(frame["x"].mean()))

    res = verify_prefix_poison_invariance(
        df, leaky_mean_pipe, cutoff_date="2025-01-11", poison_cols=["x"], atol=0.0
    )
    assert res["passed"] is False
    assert res["max_abs_err"] > 0.0
