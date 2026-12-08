"""Auditable evaluation metrics and bit-exact leak verification utilities."""

from .audit_metrics import (
    compute_ex_top_k_roi,
    compute_net_account_metrics,
    day_block_bootstrap_roi_ci,
    race_pair_nll,
    race_win_nll,
    verify_intraday_invariance,
    verify_prefix_poison_invariance,
)

__all__ = [
    "compute_ex_top_k_roi",
    "compute_net_account_metrics",
    "day_block_bootstrap_roi_ci",
    "race_pair_nll",
    "race_win_nll",
    "verify_intraday_invariance",
    "verify_prefix_poison_invariance",
]
