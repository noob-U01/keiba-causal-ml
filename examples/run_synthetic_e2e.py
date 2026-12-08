#!/usr/bin/env python3
"""Self-contained synthetic end-to-end demo for keiba-causal-ml.

Exercises all four layers strictly on synthetic data (no external datasets required):
  1. Stage A: RetrospectiveJockeyAttributionEngine + SequencePairClashNet (Harville base)
              + CausalSimplexBlender
  2. Stage B: QuarterlySlidingStageB.fit_predict_with_adapter (2 sklearn adapters)
              + inner chronological OOF PayoffCalibrator + 50/50 combine_equal_weight
  3. Policy : attach_model_disagreement + compute_causal_agreement_gate
              + build_blend_a_tickets + simulate_bankroll (refunds & empty-month fees)
  4. Audit  : verify_prefix_poison_invariance, verify_intraday_invariance,
              compute_ex_top_k_roi, day_block_bootstrap_roi_ci, compute_net_account_metrics
"""

from __future__ import annotations

import time
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from keiba_causal_ml.evaluation import (
    compute_ex_top_k_roi,
    compute_net_account_metrics,
    day_block_bootstrap_roi_ci,
    verify_intraday_invariance,
    verify_prefix_poison_invariance,
)
from keiba_causal_ml.policy import (
    BankrollConfig,
    attach_model_disagreement,
    build_blend_a_tickets,
    compute_causal_agreement_gate,
    simulate_bankroll,
)
from keiba_causal_ml.stage_a import (
    CausalSimplexBlender,
    JockeyAttributionConfig,
    RetrospectiveJockeyAttributionEngine,
    SequencePairClashNet,
)
from keiba_causal_ml.stage_b import QuarterlySlidingStageB


def _run_stage_a_demo(rng: np.random.Generator) -> None:
    print("[1/4] Stage A: Jockey attribution + SequencePairClashNet + CausalSimplexBlender")
    # 1a. Synthetic entries for retrospective exact-jockey attribution
    entries = []
    jockeys = [f"JK{j:02d}" for j in range(1, 13)]
    horses = [f"HR{h:03d}" for h in range(1, 41)]
    dates = pd.date_range("2025-01-05", periods=10, freq="7D")
    for d in dates:
        for rno in (1, 5):
            rid = f"9999{d.strftime('%m%d')}010101{rno:02d}"
            cutoff = d + pd.Timedelta(hours=9 + rno, minutes=50)
            chosen_h = rng.choice(horses, size=8, replace=False)
            chosen_j = rng.choice(jockeys, size=8, replace=False)
            ranks = rng.permutation(np.arange(1, 9))
            for h_id, j_id, fin in zip(chosen_h, chosen_j, ranks):
                entries.append(
                    {
                        "race_id": rid,
                        "race_date": d,
                        "cutoff_ts": cutoff,
                        "horse_id": str(h_id),
                        "jockey_id": str(j_id),
                        "finish_pos": float(fin),
                        "field_size": 8,
                        "speed_residual": float(rng.normal(0.0, 0.5)),
                        "horse_rating_prior": float(rng.normal(0.0, 1.0)),
                        "result_available_at": d + pd.Timedelta(days=1),
                    }
                )
    entry_df = pd.DataFrame(entries)
    jk_engine = RetrospectiveJockeyAttributionEngine(config=JockeyAttributionConfig(purge_minutes=5))
    jk_res = jk_engine.transform(entry_df)
    assert jk_res.audit["timestamp_violations"] == 0
    assert jk_res.audit["nan_count"] == 0

    pp_jk = verify_prefix_poison_invariance(
        entry_df,
        lambda frame: jk_engine.transform(frame).features.to_numpy(dtype=np.float64),
        cutoff_date="2025-02-09",
        poison_cols=["finish_pos", "speed_residual"],
        atol=0.0,
    )
    assert pp_jk["passed"] and pp_jk["max_abs_err"] == 0.0

    intra_jk = verify_intraday_invariance(
        entry_df,
        lambda frame: jk_engine.transform(frame).features.to_numpy(dtype=np.float64),
        target_day=dates[5],
        split_cutoff_ts=dates[5] + pd.Timedelta(hours=12),
        poison_cols=["finish_pos", "speed_residual"],
        atol=0.0,
    )
    assert intra_jk["passed"] and intra_jk["max_abs_err"] == 0.0

    # 1b. SequencePairClashNet with Harville pair base & non-multiple-of-4 d_seq
    torch.manual_seed(7)
    bsz, max_f, k_runs = 2, 6, 4
    n_pairs = max_f * (max_f - 1) // 2
    net = SequencePairClashNet(
        n_num=6,
        d_seq_in=8,
        d_pair_feat=4,
        d_race_ctx=4,
        max_field=max_f,
        k_runs=k_runs,
        d_tab=16,
        d_seq=10,
        d_edge=8,
        d_model=20,
        d_pair_hidden=16,
        n_heads=None,
        n_attn_layers=1,
        dropout=0.0,
        use_harville_base=True,
    )
    net.eval()
    mask = torch.tensor([[True, True, True, True, True, False], [True, True, True, True, False, False]])
    with torch.no_grad():
        out = net(
            x_num=torch.randn(bsz, max_f, 6),
            x_miss=torch.zeros(bsz, max_f, 6),
            mask=mask,
            seq_x=torch.randn(bsz, max_f, k_runs, 8),
            seq_mask=torch.ones(bsz, max_f, k_runs, dtype=torch.bool),
            pair_feat=torch.randn(bsz, n_pairs, 4),
            race_ctx=torch.randn(bsz, 4),
        )
    assert torch.allclose(out["win_probs"].sum(dim=-1), torch.ones(bsz), atol=1e-5)
    assert torch.allclose(out["pair_probs"].sum(dim=-1), torch.ones(bsz), atol=1e-5)

    # 1c. CausalSimplexBlender monthly expanding-window OOS blend
    n_races, n_out = 120, 6
    blend_dates = pd.date_range("2025-01-04", periods=n_races, freq="2D")
    meta = pd.DataFrame({"race_date": blend_dates, "label_available_at": blend_dates + pd.Timedelta(days=1)})
    p_a = rng.dirichlet(np.ones(n_out), size=n_races)
    p_b = rng.dirichlet(np.ones(n_out), size=n_races)
    target = np.zeros((n_races, n_out), dtype=np.float64)
    for r in range(n_races):
        target[r, int(rng.choice(n_out, p=0.7 * p_a[r] + 0.3 * p_b[r]))] = 1.0
    blender = CausalSimplexBlender(l2_reg=1e-3, min_fit_races=20)
    blend_out = blender.blend_expanding_monthly(meta, {"seq_pair": p_a, "gbdt": p_b}, target)
    assert np.allclose(blend_out.blended_probs.sum(axis=1), 1.0, atol=1e-6)
    print(
        f"      jockey features={jk_res.features.shape}, poison_err={pp_jk['max_abs_err']}, "
        f"intraday_err={intra_jk['max_abs_err']}, pairclash seq_heads={net.seq_n_heads}, "
        f"blend_months={len(blend_out.weights_by_period)}"
    )


def _make_synthetic_stage_b_table(rng: np.random.Generator) -> pd.DataFrame:
    dates = pd.date_range("2024-01-06", "2025-09-28", freq="4D")
    rows = []
    for d in dates:
        for rno in (2, 6, 11):
            rid = f"9999{d.strftime('%m%d')}050101{rno:02d}"
            cutoff = d + pd.Timedelta(hours=9 + rno, minutes=50)
            base_p = float(rng.uniform(0.03, 0.14))
            odds = round(float(0.80 / base_p), 1)
            f_ability = float(rng.normal(0.0, 1.0))
            f_jk = float(rng.normal(0.0, 1.0))
            f_drift = float(rng.normal(0.0, 0.5))
            true_logit = np.log(base_p / (1.0 - base_p)) + 0.55 * f_ability + 0.25 * f_jk - 0.15 * f_drift
            true_p = float(1.0 / (1.0 + np.exp(-true_logit)))
            hit = int(rng.random() < true_p)
            ret_mult = odds * float(rng.uniform(0.90, 1.02)) if hit else 0.0
            rows.append(
                {
                    "race_id": rid,
                    "race_date": d,
                    "cutoff_ts": cutoff,
                    "selection": "0102",
                    "odds": odds,
                    "base_p": base_p,
                    "log_base_p": float(np.log(base_p)),
                    "f_ability": f_ability,
                    "f_jk": f_jk,
                    "f_drift": f_drift,
                    "label_win": hit,
                    "return_mult": ret_mult,
                    "refunded": False,
                    "label_available_at": d + pd.Timedelta(days=1),
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    t0 = time.perf_counter()
    rng = np.random.default_rng(2026)

    _run_stage_a_demo(rng)

    print("[2/4] Stage B: QuarterlySlidingStageB.fit_predict_with_adapter + inner-OOF PayoffCalibrator")
    cand_df = _make_synthetic_stage_b_table(rng)
    feat_cols = ["log_base_p", "f_ability", "f_jk", "f_drift"]
    q_starts = [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-04-01"), pd.Timestamp("2025-07-01")]
    stage_b = QuarterlySlidingStageB(window_months=12, min_train_rows=30, n_inner_folds=4)

    cal_a, logs_a = stage_b.fit_predict_with_adapter(
        cand_df, feat_cols, LogisticRegression(C=0.5, max_iter=500), q_starts, tag="member_a"
    )
    cal_b, logs_b = stage_b.fit_predict_with_adapter(
        cand_df, feat_cols, LogisticRegression(C=2.5, max_iter=500), q_starts, tag="member_b"
    )
    ens = stage_b.combine_equal_weight(cal_a, cal_b)
    assert len(logs_a) == 3 and len(logs_b) == 3
    print(
        f"      calibrated rows={len(ens)}, Q1 oof_payoff_rows={logs_a[0].oof_payoff_rows}, "
        f"fallback={logs_a[0].payoff_fallback}"
    )

    print("[3/4] Policy: Causal disagreement gate + BLEND A + Bankroll simulator")
    ens_d = attach_model_disagreement(ens, {"a": cal_a, "b": cal_b}, ["a", "b"])
    keep_mask, _ = compute_causal_agreement_gate(ens_d, quantile=0.75, min_past_samples=15)
    assert keep_mask.dtype == bool

    wp_cand = ens_d[["race_id", "race_date", "cutoff_ts", "selection", "odds"]].copy()
    wp_cand["er_model"] = ens_d["er_cal"].to_numpy(dtype=np.float64) * 1.05
    tickets = build_blend_a_tickets(
        ens_d,
        wp_cand,
        quinella_min_er=0.95,
        winplace_min_er=1.00,
        max_race_no=9,
        flat_stake_yen=300,
    )
    settled = tickets.merge(
        cand_df[["race_id", "selection", "return_mult", "refunded"]],
        on=["race_id", "selection"],
        how="left",
    )
    if len(settled) > 0:
        settled.loc[settled.index[0], "refunded"] = True
    sim = simulate_bankroll(
        settled,
        BankrollConfig(
            initial_bankroll_yen=300_000.0,
            mode="flat",
            flat_stake_yen=300,
            monthly_fee_yen=0.0,
            charge_empty_months=True,
            start_month="2025-01",
            end_month="2025-09",
        ),
    )
    assert bool(sim["sim_refunded"].iloc[0]) is True

    print("[4/4] Audit: Prefix-poison, intraday invariance, Ex-Top5, day-block bootstrap CI, net parity")
    def sb_pipe(frame: pd.DataFrame) -> np.ndarray:
        c, _ = stage_b.fit_predict_with_adapter(
            frame, feat_cols, LogisticRegression(C=0.5, max_iter=500), q_starts, tag="member_a"
        )
        m = frame[["race_id", "selection"]].merge(c[["race_id", "selection", "mu_cal"]], on=["race_id", "selection"], how="left")
        return m["mu_cal"].fillna(0.0).to_numpy(dtype=np.float64)

    pp_sb = verify_prefix_poison_invariance(
        cand_df, sb_pipe, cutoff_date="2025-07-01", poison_cols=["label_win", "return_mult"], atol=0.0
    )
    assert pp_sb["passed"] and pp_sb["max_abs_err"] == 0.0

    target_day = pd.to_datetime(ens_d["race_date"]).unique()[15]
    intra_gate = verify_intraday_invariance(
        ens_d,
        lambda frame: compute_causal_agreement_gate(frame, quantile=0.75, min_past_samples=15)[0].astype(np.float64),
        target_day=target_day,
        split_cutoff_ts=pd.Timestamp(target_day) + pd.Timedelta(hours=14),
        poison_cols=["disagree_ratio"],
        atol=0.0,
    )
    assert intra_gate["passed"] and intra_gate["max_abs_err"] == 0.0

    ex5 = compute_ex_top_k_roi(sim["sim_stake_yen"].to_numpy(), sim["sim_return_yen"].to_numpy(), k=5)
    ci95 = day_block_bootstrap_roi_ci(
        sim["race_date"], sim["sim_stake_yen"].to_numpy(), sim["sim_return_yen"].to_numpy(), n_boot=500, seed=42
    )
    net = compute_net_account_metrics(
        sim,
        initial_bankroll_yen=300_000.0,
        monthly_fee_yen=0.0,
        n_months=9,
        stake_col="sim_stake_yen",
        return_col="sim_return_yen",
        refunded_col="sim_refunded",
    )
    assert round(float(sim["sim_net_balance_yen"].iloc[-1]), 2) == float(net["final_net_balance_yen"])

    elapsed = time.perf_counter() - t0
    print(
        f"      bets={net['bets']}, hits={net['hits']}, refunds={net['refunds']}, "
        f"ROI={net['roi_pct']}%, Ex-Top5={ex5:.2f}%, 95%CI={list(ci95)}, "
        f"final_net=JPY {net['final_net_balance_yen']:,.0f}"
    )
    print(f"SYNTHETIC E2E PASSED in {elapsed:.2f}s (all leak & accounting assertions exact).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
