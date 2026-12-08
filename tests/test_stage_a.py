"""Synthetic unit & causality tests for Stage A modules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from keiba_causal_ml.evaluation import (
    verify_intraday_invariance,
    verify_prefix_poison_invariance,
)
from keiba_causal_ml.stage_a import (
    CORE_JOCKEY_FEATURE_COLS,
    CausalSimplexBlender,
    JockeyAttributionConfig,
    RetrospectiveJockeyAttributionEngine,
    SequencePairClashNet,
    verify_stage_a_clocks,
)


def _permute_pair_features(
    pair_feat: torch.Tensor,
    pair_i: torch.Tensor,
    pair_j: torch.Tensor,
    perm: torch.Tensor,
) -> torch.Tensor:
    """Permute symmetric pair features [B, P, D] consistent with runner slot permutation `perm`."""
    inv = torch.argsort(perm)
    n_pairs = len(pair_i)
    lookup = {}
    for idx in range(n_pairs):
        a, b = int(pair_i[idx]), int(pair_j[idx])
        lookup[(a, b)] = idx
        lookup[(b, a)] = idx

    src_indices = []
    for idx in range(n_pairs):
        new_a, new_b = int(pair_i[idx]), int(pair_j[idx])
        old_a, old_b = int(perm[new_a]), int(perm[new_b])
        src_indices.append(lookup[(old_a, old_b)])
    src = torch.tensor(src_indices, dtype=torch.long)
    return pair_feat[:, src, :]


def test_sequence_pairclash_forward_and_permutation_invariance() -> None:
    torch.manual_seed(7)
    max_field = 8
    n_pairs = max_field * (max_field - 1) // 2
    model = SequencePairClashNet(
        n_num=6,
        d_seq_in=5,
        d_pair_feat=4,
        d_race_ctx=3,
        max_field=max_field,
        k_runs=4,
        d_tab=32,
        d_seq=16,
        d_edge=12,
        d_model=32,
        d_pair_hidden=24,
        n_heads=4,
        n_attn_layers=2,
        dropout=0.0,
    )
    model.eval()

    bsz = 2
    x_num = torch.randn(bsz, max_field, 6)
    x_miss = torch.zeros(bsz, max_field, 6)
    mask = torch.tensor(
        [
            [True, True, True, True, True, True, False, False],
            [True, True, True, True, True, False, False, False],
        ]
    )
    seq_x = torch.randn(bsz, max_field, 4, 5)
    seq_mask = torch.tensor(
        [
            [[True, True, False, False]] * 6 + [[False] * 4] * 2,
            [[True, True, True, False]] * 5 + [[False] * 4] * 3,
        ]
    )
    pair_feat = torch.randn(bsz, n_pairs, 4)
    race_ctx = torch.randn(bsz, 3)

    with torch.no_grad():
        out = model(x_num, x_miss, mask, seq_x, seq_mask, pair_feat, race_ctx)

    # Probability simplex checks
    assert torch.allclose(out["win_probs"].sum(dim=-1), torch.ones(bsz), atol=1e-5)
    assert torch.allclose(out["pair_probs"].sum(dim=-1), torch.ones(bsz), atol=1e-5)
    assert torch.isfinite(out["win_probs"]).all()
    assert torch.isfinite(out["pair_probs"]).all()

    # Exact runner-slot permutation invariance
    perm = torch.tensor([3, 0, 5, 1, 4, 2, 7, 6], dtype=torch.long)
    x_num_p = x_num[:, perm, :]
    x_miss_p = x_miss[:, perm, :]
    mask_p = mask[:, perm]
    seq_x_p = seq_x[:, perm, :, :]
    seq_mask_p = seq_mask[:, perm, :]
    pair_feat_p = _permute_pair_features(pair_feat, model.pair_i, model.pair_j, perm)

    with torch.no_grad():
        out_p = model(x_num_p, x_miss_p, mask_p, seq_x_p, seq_mask_p, pair_feat_p, race_ctx)

    expected_win = out["win_probs"][:, perm]
    assert torch.allclose(out_p["win_probs"], expected_win, atol=1e-5)

    # Check unordered pair probabilities match under permutation
    lookup = {
        (int(model.pair_i[k]), int(model.pair_j[k])): k for k in range(n_pairs)
    }
    lookup.update({(b, a): k for (a, b), k in list(lookup.items())})
    for k in range(n_pairs):
        a, b = int(model.pair_i[k]), int(model.pair_j[k])
        old_k = lookup[(int(perm[a]), int(perm[b]))]
        assert torch.allclose(out_p["pair_probs"][:, k], out["pair_probs"][:, old_k], atol=1e-5)


def _make_synthetic_jockey_df() -> pd.DataFrame:
    rng = np.random.default_rng(123)
    rows = []
    days = pd.date_range("2025-01-04", periods=10, freq="7D")
    jockeys = [f"J{i:02d}" for i in range(1, 9)]
    horses = [f"H{i:03d}" for i in range(1, 25)]

    for d_idx, day in enumerate(days):
        for rno in (1, 4, 8):
            rid = f"9999{day.strftime('%m%d')}010101{rno:02d}"
            cutoff = day + pd.Timedelta(hours=9 + rno, minutes=55)
            chosen_h = rng.choice(horses, size=6, replace=False)
            chosen_j = rng.choice(jockeys, size=6, replace=False)
            finishes = rng.permutation(np.arange(1, 7))
            for slot in range(6):
                rows.append(
                    {
                        "race_id": rid,
                        "race_date": day,
                        "cutoff_ts": cutoff,
                        "horse_id": str(chosen_h[slot]),
                        "jockey_id": str(chosen_j[slot]),
                        "finish_pos": float(finishes[slot]),
                        "field_size": 6,
                        "speed_residual": float(rng.normal(0.0, 0.5)),
                        "horse_rating_prior": float(rng.normal(0.0, 0.3)),
                        "result_available_at": day + pd.Timedelta(days=1, hours=6),
                    }
                )
    return pd.DataFrame(rows)


def test_jockey_attribution_causality_prefix_and_intraday() -> None:
    df = _make_synthetic_jockey_df()
    engine = RetrospectiveJockeyAttributionEngine(purge_minutes=5)
    res = engine.transform(df)

    assert list(res.features.columns) == CORE_JOCKEY_FEATURE_COLS
    assert res.audit["timestamp_violations"] == 0
    assert res.audit["nan_count"] == 0
    assert res.audit["inf_count"] == 0

    def pipe(frame: pd.DataFrame) -> np.ndarray:
        return engine.transform(frame).features.to_numpy(dtype=np.float64)

    # Bit-exact 0.0 prefix-poison invariance
    pp = verify_prefix_poison_invariance(
        df,
        pipe,
        cutoff_date="2025-02-01",
        poison_cols=["finish_pos", "speed_residual", "horse_rating_prior"],
        atol=0.0,
    )
    assert pp["passed"] is True
    assert pp["max_abs_err"] == 0.0

    # Bit-exact 0.0 intraday invariance (corrupting R8 must not touch R1/R4 on the same day)
    target_day = pd.Timestamp("2025-02-08")
    intra = verify_intraday_invariance(
        df,
        pipe,
        target_day=target_day,
        split_cutoff_ts=target_day + pd.Timedelta(hours=15),
        poison_cols=["finish_pos", "speed_residual", "horse_rating_prior"],
        atol=0.0,
    )
    assert intra["passed"] is True
    assert intra["max_abs_err"] == 0.0


def test_causal_simplex_blender_and_clocks() -> None:
    rng = np.random.default_rng(42)
    n_races = 180
    n_out = 6
    dates = pd.date_range("2025-01-05", periods=n_races, freq="D")
    meta = pd.DataFrame(
        {
            "race_date": dates,
            "cutoff_ts": dates + pd.Timedelta(hours=15),
            "model_freeze": dates + pd.Timedelta(hours=14),
            "model_max_teacher": dates + pd.Timedelta(hours=12),
            "simulated_issue_at": dates + pd.Timedelta(hours=15),
            "label_available_at": dates + pd.Timedelta(days=1),
        }
    )
    clk = verify_stage_a_clocks(meta, purge_minutes=5)
    assert clk["violations"] == 0

    # Intentional clock violation raises
    bad_meta = meta.copy()
    bad_meta.loc[0, "model_max_teacher"] = bad_meta.loc[0, "model_freeze"]
    with pytest.raises(ValueError, match="clock violation"):
        verify_stage_a_clocks(bad_meta, purge_minutes=5)

    # Model A is accurate, Model B is near-uniform
    winners = rng.integers(0, n_out, size=n_races)
    target = np.zeros((n_races, n_out), dtype=np.float64)
    target[np.arange(n_races), winners] = 1.0

    p_a = np.full((n_races, n_out), 0.05)
    p_a[np.arange(n_races), winners] = 0.75
    p_b = np.full((n_races, n_out), 1.0 / n_out)

    blender = CausalSimplexBlender(min_fit_races=20)
    out = blender.blend_expanding_monthly(meta, {"a": p_a, "b": p_b}, target)
    assert np.allclose(out.blended_probs.sum(axis=1), 1.0, atol=1e-9)
    # Later month weights should strongly favor model A
    last_w = list(out.weights_by_period.values())[-1]
    assert last_w[0] > 0.85

    # Prefix-poison check: flipping future targets after April 1 leaves Jan-Mar bit-exact
    def blend_pipe(frame: pd.DataFrame) -> np.ndarray:
        t_mod = target.copy()
        poisoned_rows = (frame["poison_flag"].to_numpy() < 0)
        if poisoned_rows.any():
            t_mod[poisoned_rows] = 1.0 / n_out
        return blender.blend_expanding_monthly(frame, {"a": p_a, "b": p_b}, t_mod).blended_probs

    meta_p = meta.copy()
    meta_p["poison_flag"] = 1.0
    pp = verify_prefix_poison_invariance(
        meta_p, blend_pipe, cutoff_date="2025-04-01", poison_cols=["poison_flag"], atol=0.0
    )
    assert pp["passed"] is True
    assert pp["max_abs_err"] == 0.0


def test_sequence_pairclash_non_mult4_d_seq_and_harville_base_equivariance() -> None:
    torch.manual_seed(19)
    max_field = 6
    n_pairs = max_field * (max_field - 1) // 2

    # d_seq=10 (not divisible by 4) with n_heads=None must auto-select largest divisor <= 4 (2)
    for use_harville in (True, False):
        model = SequencePairClashNet(
            n_num=5,
            d_seq_in=4,
            d_pair_feat=3,
            d_race_ctx=2,
            max_field=max_field,
            k_runs=3,
            d_tab=14,
            d_seq=10,
            d_edge=6,
            d_model=10,
            d_pair_hidden=16,
            n_heads=None,
            n_attn_layers=1,
            dropout=0.0,
            use_harville_base=use_harville,
        )
        assert model.seq_n_heads == 2
        assert model.attn_n_heads == 2
        model.eval()

        bsz = 2
        x_num = torch.randn(bsz, max_field, 5)
        x_miss = torch.zeros(bsz, max_field, 5)
        mask = torch.tensor(
            [
                [True, True, True, True, True, False],
                [True, True, True, True, False, False],
            ]
        )
        seq_x = torch.randn(bsz, max_field, 3, 4)
        seq_mask = torch.ones(bsz, max_field, 3, dtype=torch.bool)
        pair_feat = torch.randn(bsz, n_pairs, 3)
        race_ctx = torch.randn(bsz, 2)

        with torch.no_grad():
            out = model(x_num, x_miss, mask, seq_x, seq_mask, pair_feat, race_ctx)

        assert torch.allclose(out["win_probs"].sum(dim=-1), torch.ones(bsz), atol=1e-5)
        assert torch.allclose(out["pair_probs"].sum(dim=-1), torch.ones(bsz), atol=1e-5)
        assert torch.isfinite(out["pair_logits"]).all()

        perm = torch.tensor([4, 1, 0, 3, 2, 5], dtype=torch.long)
        pair_feat_p = _permute_pair_features(pair_feat, model.pair_i, model.pair_j, perm)
        with torch.no_grad():
            out_p = model(
                x_num[:, perm, :],
                x_miss[:, perm, :],
                mask[:, perm],
                seq_x[:, perm, :, :],
                seq_mask[:, perm, :],
                pair_feat_p,
                race_ctx,
            )

        assert torch.allclose(out_p["win_probs"], out["win_probs"][:, perm], atol=1e-5)
        lookup = {(int(model.pair_i[k]), int(model.pair_j[k])): k for k in range(n_pairs)}
        lookup.update({(b, a): k for (a, b), k in list(lookup.items())})
        for k in range(n_pairs):
            a, b = int(model.pair_i[k]), int(model.pair_j[k])
            old_k = lookup[(int(perm[a]), int(perm[b]))]
            assert torch.allclose(out_p["pair_probs"][:, k], out["pair_probs"][:, old_k], atol=1e-5)


def test_jockey_attribution_clipping_and_config() -> None:
    df = _make_synthetic_jockey_df()
    # Inject out-of-range finish_pos (fin > field_size and fin < 1) on an early day
    df.loc[df.index[0], "finish_pos"] = 99.0
    df.loc[df.index[1], "finish_pos"] = 0.25

    cfg = JockeyAttributionConfig(
        purge_minutes=10,
        prior_mean=0.25,
        prior_w_eb=20.0,
        prior_w_ewm30=15.0,
        prior_w_ewm90=10.0,
        horse_prior_coef=0.4,
    )
    engine = RetrospectiveJockeyAttributionEngine(config=cfg)
    res = engine.transform(df)
    assert res.audit["timestamp_violations"] == 0
    assert res.audit["nan_count"] == 0
    assert res.audit["inf_count"] == 0
    vals = res.features.to_numpy(dtype=np.float64)
    assert np.all(np.abs(vals) <= 4.0 + 1e-12)


def test_stage_a_tz_aware_tokyo_timestamps() -> None:
    df = _make_synthetic_jockey_df()
    for col in ("race_date", "cutoff_ts", "result_available_at"):
        df[col] = pd.to_datetime(df[col]).dt.tz_localize("Asia/Tokyo")

    engine = RetrospectiveJockeyAttributionEngine(purge_minutes=5)
    res_tz = engine.transform(df)
    assert res_tz.audit["timestamp_violations"] == 0
    assert res_tz.audit["nan_count"] == 0

    # Matches tz-naive output bit-for-bit
    res_naive = engine.transform(_make_synthetic_jockey_df())
    assert np.allclose(res_tz.features.to_numpy(), res_naive.features.to_numpy(), atol=1e-12)

    # verify_stage_a_clocks + CausalSimplexBlender accept tz-aware Asia/Tokyo inputs cleanly
    dates_tz = pd.date_range("2025-01-05", periods=90, freq="D", tz="Asia/Tokyo")
    meta_tz = pd.DataFrame(
        {
            "race_date": dates_tz,
            "model_max_teacher": dates_tz - pd.Timedelta(days=1),
            "model_freeze": dates_tz - pd.Timedelta(hours=1),
            "cutoff_ts": dates_tz + pd.Timedelta(hours=10),
            "label_available_at": dates_tz + pd.Timedelta(days=1),
        }
    )
    chk = verify_stage_a_clocks(meta_tz, purge_minutes=5)
    assert chk["violations"] == 0

    rng = np.random.default_rng(7)
    p1 = rng.dirichlet(np.ones(4), size=len(meta_tz))
    p2 = rng.dirichlet(np.ones(4), size=len(meta_tz))
    y = np.zeros_like(p1)
    y[np.arange(len(meta_tz)), rng.integers(0, 4, size=len(meta_tz))] = 1.0
    out = CausalSimplexBlender(min_fit_races=20).blend_expanding_monthly(meta_tz, {"m1": p1, "m2": p2}, y)
    assert out.blended_probs.shape == p1.shape
    assert np.allclose(out.blended_probs.sum(axis=1), 1.0, atol=1e-6)


def test_stage_a_and_audit_utc_tz_aware_exact_jst_parity() -> None:
    df_naive = _make_synthetic_jockey_df()
    df_utc = df_naive.copy()
    for col in ("race_date", "cutoff_ts", "result_available_at"):
        # Localize as JST then convert to UTC (e.g. 2025-01-04 00:00 JST -> 2025-01-03 15:00+00:00 UTC!)
        df_utc[col] = pd.to_datetime(df_utc[col]).dt.tz_localize("Asia/Tokyo").dt.tz_convert("UTC")

    engine = RetrospectiveJockeyAttributionEngine(purge_minutes=5)
    res_naive = engine.transform(df_naive)
    res_utc = engine.transform(df_utc)
    assert res_utc.audit["timestamp_violations"] == 0
    assert np.allclose(res_utc.features.to_numpy(), res_naive.features.to_numpy(), atol=1e-12)

    # Prefix-poison & intraday invariance also work seamlessly with UTC-localized inputs & JST/UTC cutoffs
    def pipe(frame: pd.DataFrame) -> np.ndarray:
        return engine.transform(frame).features.to_numpy(dtype=np.float64)

    pp = verify_prefix_poison_invariance(
        df_utc,
        pipe,
        cutoff_date=pd.Timestamp("2025-02-01", tz="Asia/Tokyo").tz_convert("UTC"),
        poison_cols=["finish_pos", "speed_residual", "horse_rating_prior"],
        atol=0.0,
    )
    assert pp["passed"] is True and pp["max_abs_err"] == 0.0

    target_day_utc = pd.Timestamp("2025-02-08 00:00", tz="Asia/Tokyo").tz_convert("UTC")
    split_utc = pd.Timestamp("2025-02-08 15:00", tz="Asia/Tokyo").tz_convert("UTC")
    intra = verify_intraday_invariance(
        df_utc,
        pipe,
        target_day=target_day_utc,
        split_cutoff_ts=split_utc,
        poison_cols=["finish_pos", "speed_residual", "horse_rating_prior"],
        atol=0.0,
    )
    assert intra["passed"] is True and intra["max_abs_err"] == 0.0
