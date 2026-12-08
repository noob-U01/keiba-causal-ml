"""Strictly-causal expanding-window simplex blender and Stage A clock verifier."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from keiba_causal_ml._time import normalize_ts_series


def verify_stage_a_clocks(
    meta_df: pd.DataFrame,
    purge_minutes: int = 5,
) -> Dict[str, object]:
    """Verify strict Stage A causal timestamps on every issued race.

    Enforces:
      - model_max_teacher + purge_minutes <= model_freeze <= cutoff_ts
      - simulated_issue_at == cutoff_ts (if present)
    """
    required = {"model_max_teacher", "model_freeze", "cutoff_ts"}
    missing = required.difference(meta_df.columns)
    if missing:
        raise ValueError(f"Missing required clock columns: {sorted(missing)}")

    t_teacher = normalize_ts_series(meta_df["model_max_teacher"])
    t_freeze = normalize_ts_series(meta_df["model_freeze"])
    t_cutoff = normalize_ts_series(meta_df["cutoff_ts"])
    purge = pd.Timedelta(minutes=int(purge_minutes))

    v_teacher = int((t_teacher + purge > t_freeze).sum())
    v_freeze = int((t_freeze > t_cutoff).sum())
    v_issue = 0
    if "simulated_issue_at" in meta_df.columns:
        t_issue = normalize_ts_series(meta_df["simulated_issue_at"])
        v_issue = int((t_issue != t_cutoff).sum())

    total = v_teacher + v_freeze + v_issue
    if total > 0:
        raise ValueError(
            f"Stage A causal clock violation detected: "
            f"teacher_purge={v_teacher}, freeze_gt_cutoff={v_freeze}, issue_mismatch={v_issue}"
        )

    return {
        "n_checked": int(len(meta_df)),
        "violations": 0,
        "min_teacher_to_freeze_min": float(((t_freeze - t_teacher).dt.total_seconds() / 60.0).min())
        if len(meta_df) > 0
        else None,
        "min_freeze_to_cutoff_min": float(((t_cutoff - t_freeze).dt.total_seconds() / 60.0).min())
        if len(meta_df) > 0
        else None,
    }


@dataclass
class CausalBlendOutput:
    blended_probs: np.ndarray
    weights_by_period: Dict[str, List[float]]
    model_names: List[str]


class CausalSimplexBlender:
    """Strictly-causal expanding-window simplex probability blender.

    For each evaluation month (period `m`):
      - Fits convex weights w in Delta^{K-1} minimizing NLL + l2_reg * ||w - 1/K||^2
        using ONLY settled races with `period < m` and `label_available_at < period_start(m)`.
      - Falls back to uniform weights `1/K` when fewer than `min_fit_races` past races exist.
    """

    def __init__(self, l2_reg: float = 1e-3, min_fit_races: int = 50, eps: float = 1e-9):
        self.l2_reg = float(l2_reg)
        self.min_fit_races = int(min_fit_races)
        self.eps = float(eps)

    def fit_weights(self, model_target_probs: np.ndarray) -> np.ndarray:
        """Fit simplex weights given matrix P of shape [N_races, K_models] of true-outcome probs."""
        n_races, k_models = model_target_probs.shape
        uniform = np.full(k_models, 1.0 / k_models, dtype=np.float64)
        if n_races < self.min_fit_races or k_models == 1:
            return uniform

        P = np.clip(np.asarray(model_target_probs, dtype=np.float64), self.eps, 1.0)

        def loss_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
            mix = np.clip(P @ w, self.eps, 1.0)
            nll = -float(np.mean(np.log(mix)))
            reg = 0.5 * self.l2_reg * float(np.sum((w - uniform) ** 2))
            grad = -(P / mix[:, None]).mean(axis=0) + self.l2_reg * (w - uniform)
            return nll + reg, grad

        res = minimize(
            loss_and_grad,
            x0=uniform,
            jac=True,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * k_models,
            constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
            options={"ftol": 1e-9, "maxiter": 200},
        )
        w = res.x if res.success else uniform
        w = np.clip(w, 0.0, 1.0)
        s = float(w.sum())
        return (w / s) if s > 0 else uniform

    def blend_expanding_monthly(
        self,
        race_meta: pd.DataFrame,
        model_probs: Mapping[str, np.ndarray],
        target_mask: np.ndarray,
        purge_minutes: int = 5,
    ) -> CausalBlendOutput:
        """Produce strictly out-of-sample monthly blended probabilities.

        Args:
          race_meta: DataFrame of length N_races with columns `race_date` and optional `label_available_at`.
          model_probs: Dict[model_name -> array of shape [N_races, N_outcomes]].
          target_mask: Binary/float array [N_races, N_outcomes] summing to 1 per settled race (handles dead heats).
        """
        names = list(model_probs.keys())
        if not names:
            raise ValueError("model_probs must contain at least one model")

        stacked = np.stack([np.asarray(model_probs[n], dtype=np.float64) for n in names], axis=0)
        # stacked: [K, N_races, N_outcomes]
        k_models, n_races, n_out = stacked.shape
        target = np.asarray(target_mask, dtype=np.float64)
        if target.shape != (n_races, n_out):
            raise ValueError(f"target_mask shape {target.shape} != {(n_races, n_out)}")

        # Per-race target probability for each model (dead-heat mean aware)
        t_sum = target.sum(axis=1)
        settled = t_sum > 0.0
        target_norm = np.zeros_like(target)
        target_norm[settled] = target[settled] / t_sum[settled, None]
        # Shape [N_races, K]: sum_o target_norm[r, o] * P[k, r, o]
        race_hit_p = np.einsum("ro,kro->rk", target_norm, stacked)

        dates = normalize_ts_series(race_meta["race_date"])
        months = dates.dt.to_period("M")
        avail = (
            normalize_ts_series(race_meta["label_available_at"])
            if "label_available_at" in race_meta.columns
            else dates + pd.Timedelta(days=1)
        )

        blended = np.zeros((n_races, n_out), dtype=np.float64)
        weights_by_period: Dict[str, List[float]] = {}

        for per in sorted(months.unique()):
            per_start = per.to_timestamp(how="start")
            te_mask = (months == per).to_numpy()
            purge_cutoff = per_start - pd.Timedelta(minutes=purge_minutes)
            tr_mask = (settled & (months < per).to_numpy() & (avail <= purge_cutoff).to_numpy())
            w = self.fit_weights(race_hit_p[tr_mask])
            weights_by_period[str(per)] = [round(float(x), 6) for x in w]
            mix = np.tensordot(w, stacked[:, te_mask, :], axes=(0, 0))
            row_sums = mix.sum(axis=1, keepdims=True)
            blended[te_mask] = np.where(row_sums > 0.0, mix / np.maximum(row_sums, self.eps), 0.0)

        return CausalBlendOutput(
            blended_probs=blended,
            weights_by_period=weights_by_period,
            model_names=names,
        )
