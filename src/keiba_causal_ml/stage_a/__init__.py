"""Stage A: Odds-free ability modeling (past-run sequence + PairClash + causal jockey attribution + simplex blend)."""

from .causal_blend import CausalSimplexBlender, verify_stage_a_clocks
from .jockey_attribution import (
    CORE_JOCKEY_FEATURE_COLS,
    JockeyAttributionConfig,
    RetrospectiveJockeyAttributionEngine,
)
from .sequence_pairclash import PastRunSeqEncoder, SequencePairClashNet

__all__ = [
    "CORE_JOCKEY_FEATURE_COLS",
    "CausalSimplexBlender",
    "JockeyAttributionConfig",
    "PastRunSeqEncoder",
    "RetrospectiveJockeyAttributionEngine",
    "SequencePairClashNet",
    "verify_stage_a_clocks",
]
