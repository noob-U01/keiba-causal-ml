"""Execution rules, causal model-disagreement gating, BLEND A portfolio, and bankroll simulator."""

from .portfolio import (
    BankrollConfig,
    attach_model_disagreement,
    build_blend_a_tickets,
    compute_causal_agreement_gate,
    parse_race_number,
    simulate_bankroll,
)

__all__ = [
    "BankrollConfig",
    "attach_model_disagreement",
    "build_blend_a_tickets",
    "compute_causal_agreement_gate",
    "parse_race_number",
    "simulate_bankroll",
]
