"""Odds-free Stage A neural architecture: Past-Run Sequence + Direct Symmetric PairClash Set-Transformer.

Design principles:
  1. Strictly odds-free: consumes only pre-race runner attributes, chronological past-run sequences
     (up to K=8 prior starts), symmetric head-to-head pair features, and race context.
  2. Permutation equivariance: shuffling the runner slots within a race leaves every runner's
     win probability and every unordered pair's quinella probability invariant (up to float tolerance).
  3. Direct symmetric PairClash head: scores unordered pairs (i, j) via symmetric invariants
     [h_i + h_j, |h_i - h_j|, h_i * h_j, e_ij] combined with an edge-biased Set-Transformer.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence


DEFAULT_MAX_FIELD = 18
DEFAULT_SEQ_K = 8


def _largest_divisor_leq(dim: int, max_heads: int = 4) -> int:
    """Return the largest positive divisor of `dim` that is <= `max_heads`."""
    d = max(1, int(dim))
    cap = min(max(1, int(max_heads)), d)
    for h in range(cap, 0, -1):
        if d % h == 0:
            return h
    return 1


def build_upper_pair_indices(max_field: int = DEFAULT_MAX_FIELD) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return index tensors (pair_i, pair_j) for all unordered pairs 0 <= i < j < max_field."""
    ii, jj = [], []
    for i in range(max_field):
        for j in range(i + 1, max_field):
            ii.append(i)
            jj.append(j)
    return torch.tensor(ii, dtype=torch.long), torch.tensor(jj, dtype=torch.long)


class _TemporalSelfAttnBlock(nn.Module):
    """Pre-norm multi-head self-attention across a runner's K past runs (strictly masked, NaN-safe)."""

    def __init__(self, d_seq: int = 64, n_heads: int = 4, dropout: float = 0.15):
        super().__init__()
        if d_seq % n_heads != 0:
            raise ValueError(f"d_seq ({d_seq}) must be divisible by n_heads ({n_heads})")
        self.d_seq = int(d_seq)
        self.n_heads = int(n_heads)
        self.d_head = self.d_seq // self.n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)

        self.norm1 = nn.LayerNorm(self.d_seq)
        self.qkv = nn.Linear(self.d_seq, 3 * self.d_seq, bias=False)
        self.out_proj = nn.Linear(self.d_seq, self.d_seq)
        self.drop = nn.Dropout(float(dropout))
        self.norm2 = nn.LayerNorm(self.d_seq)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_seq, self.d_seq * 2),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.d_seq * 2, self.d_seq),
            nn.Dropout(float(dropout)),
        )

    def forward(self, x: torch.Tensor, seq_mask: torch.Tensor) -> torch.Tensor:
        n_rows, k_len, _ = x.shape
        mf = seq_mask.unsqueeze(-1).to(x.dtype)
        h = self.norm1(x) * mf
        qkv = self.qkv(h).view(n_rows, k_len, 3, self.n_heads, self.d_head)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        has_any = seq_mask.any(dim=-1, keepdim=True)
        safe_key = seq_mask.clone()
        safe_key[:, 0] = safe_key[:, 0] | (~has_any[:, 0])
        scores = scores.masked_fill(~safe_key[:, None, None, :], -1e9)
        attn = self.drop(torch.softmax(scores.float(), dim=-1).to(x.dtype))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(n_rows, k_len, self.d_seq)
        x = (x + self.drop(self.out_proj(out))) * mf
        x = (x + self.ffn(self.norm2(x) * mf)) * mf
        return x


class PastRunSeqEncoder(nn.Module):
    """Encodes [N, K, D_seq] past runs via chronological GRU + Temporal Transformer + Target Cross-Attention.

    Input ordering convention: index 0 is the most recent prior start (lag 1), index K-1 is oldest.
    The GRU processes valid steps strictly from oldest -> most recent, then fuses with masked mean
    and target-race conditioned cross-attention over the sequence memory.
    """

    def __init__(
        self,
        d_in: int = 24,
        k_runs: int = DEFAULT_SEQ_K,
        d_seq: int = 64,
        d_cond: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        if d_seq % n_heads != 0:
            raise ValueError(f"d_seq ({d_seq}) must be divisible by n_heads ({n_heads})")
        self.k_runs = int(k_runs)
        self.d_seq = int(d_seq)
        self.n_heads = int(n_heads)
        self.d_head = self.d_seq // self.n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)

        self.token_proj = nn.Sequential(
            nn.Linear(int(d_in), self.d_seq),
            nn.LayerNorm(self.d_seq),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.lag_emb = nn.Embedding(self.k_runs, self.d_seq)
        self.gru = nn.GRU(self.d_seq, self.d_seq, num_layers=1, batch_first=True)
        self.temp_blocks = nn.ModuleList(
            _TemporalSelfAttnBlock(self.d_seq, n_heads=int(n_heads), dropout=float(dropout))
            for _ in range(int(n_layers))
        )
        self.mem_norm = nn.LayerNorm(self.d_seq)

        self.cond_q = nn.Sequential(nn.LayerNorm(int(d_cond)), nn.Linear(int(d_cond), self.d_seq))
        self.mem_k = nn.Linear(self.d_seq, self.d_seq, bias=False)
        self.mem_v = nn.Linear(self.d_seq, self.d_seq, bias=False)
        self.cross_out = nn.Linear(self.d_seq, self.d_seq)

        self.fuse = nn.Sequential(
            nn.Linear(3 * self.d_seq + 1, self.d_seq),
            nn.LayerNorm(self.d_seq),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.d_seq, self.d_seq),
            nn.LayerNorm(self.d_seq),
        )

    def forward(
        self,
        seq_x: torch.Tensor,
        seq_mask: torch.Tensor,
        cond_ctx: torch.Tensor,
    ) -> torch.Tensor:
        n_v, k_len, _ = seq_x.shape
        device = seq_x.device
        mf = seq_mask.unsqueeze(-1).to(seq_x.dtype)
        lengths = seq_mask.long().sum(dim=-1)
        has_hist = lengths > 0
        has_hist_f = has_hist.unsqueeze(-1).to(seq_x.dtype)

        lags = torch.arange(k_len, device=device)
        tok = (self.token_proj(seq_x) + self.lag_emb(lags).unsqueeze(0)) * mf

        # 1. Causal GRU running strictly chronologically (oldest -> most recent)
        gru_last = tok.new_zeros((n_v, self.d_seq))
        if has_hist.any():
            nz_idx = torch.nonzero(has_hist, as_tuple=False).squeeze(-1)
            nz_len = lengths[nz_idx]
            nz_tok = tok[nz_idx]
            t_grid = torch.arange(k_len, device=device).unsqueeze(0)
            src_idx = (nz_len.unsqueeze(1) - 1 - t_grid).clamp(min=0, max=k_len - 1)
            chrono_tok = torch.gather(nz_tok, 1, src_idx.unsqueeze(-1).expand(-1, -1, self.d_seq))
            packed = pack_padded_sequence(
                chrono_tok,
                nz_len.cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            _, h_n = self.gru(packed)
            gru_last[nz_idx] = h_n.squeeze(0).to(gru_last.dtype)

        # 2. Temporal self-attention across past runs
        mem = tok
        for blk in self.temp_blocks:
            mem = blk(mem, seq_mask)
        mem = self.mem_norm(mem) * mf

        # 3. Masked mean summary
        denom = lengths.clamp(min=1).unsqueeze(-1).to(seq_x.dtype)
        mean_pool = mem.sum(dim=1) / denom * has_hist_f

        # 4. Target-race conditioned cross-attention over past runs
        q = self.cond_q(cond_ctx).view(n_v, self.n_heads, 1, self.d_head)
        k = self.mem_k(mem).view(n_v, k_len, self.n_heads, self.d_head).transpose(1, 2)
        v = self.mem_v(mem).view(n_v, k_len, self.n_heads, self.d_head).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        safe_key = seq_mask.clone()
        safe_key[:, 0] = safe_key[:, 0] | (~has_hist)
        scores = scores.masked_fill(~safe_key[:, None, None, :], -1e9)
        attn = torch.softmax(scores.float(), dim=-1).to(seq_x.dtype)
        cross = torch.matmul(attn, v).squeeze(2).reshape(n_v, self.d_seq)
        cross = self.cross_out(cross) * has_hist_f

        fused = torch.cat([gru_last, mean_pool, cross, has_hist_f], dim=-1)
        return self.fuse(fused) * has_hist_f


class PreNormEdgeSetTransformerBlock(nn.Module):
    """Permutation-equivariant Set-Transformer block with symmetric pairwise edge attention bias."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, d_edge: int = 32, dropout: float = 0.15):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)

        self.norm1 = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.edge_bias = nn.Linear(int(d_edge), self.n_heads, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.drop = nn.Dropout(float(dropout))

        self.norm2 = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 2),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.d_model * 2, self.d_model),
            nn.Dropout(float(dropout)),
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        edge_mat: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_slots, _ = x.shape
        mf = mask.unsqueeze(-1).to(x.dtype)
        h = self.norm1(x) * mf

        qkv = self.qkv(h).view(bsz, n_slots, 3, self.n_heads, self.d_head)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        bias = self.edge_bias(edge_mat).permute(0, 3, 1, 2)  # [B, H, N, N]
        scores = scores + bias

        has_any = mask.any(dim=-1, keepdim=True)
        safe_key = mask.clone()
        safe_key[:, 0] = safe_key[:, 0] | (~has_any[:, 0])
        scores = scores.masked_fill(~safe_key[:, None, None, :], -1e9)

        attn = self.drop(torch.softmax(scores.float(), dim=-1).to(x.dtype))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, n_slots, self.d_model)
        x = (x + self.drop(self.out_proj(out))) * mf
        x = (x + self.ffn(self.norm2(x) * mf)) * mf
        return x


class SequencePairClashNet(nn.Module):
    """End-to-end odds-free Stage A runner & direct-pair probability network.

    Combines:
      - Tabular runner encoder (numerical + missingness indicators + optional categorical embeddings)
      - PastRunSeqEncoder (chronological GRU + Temporal Transformer + Target Cross-Attention)
      - Edge-biased Set-Transformer across all starters in the race
      - Symmetric PairClash head producing exact unordered pair (quinella) probabilities
      - Multi-task auxiliary heads (win logits, place logits, physical pace/speed targets)
    """

    def __init__(
        self,
        n_num: int,
        d_seq_in: int = 24,
        d_pair_feat: int = 12,
        d_race_ctx: int = 8,
        cat_specs: Sequence[Tuple[int, int]] = (),
        max_field: int = DEFAULT_MAX_FIELD,
        k_runs: int = DEFAULT_SEQ_K,
        d_tab: int = 96,
        d_seq: int = 64,
        d_edge: int = 32,
        d_model: int = 128,
        d_pair_hidden: int = 96,
        n_heads: Optional[int] = None,
        n_attn_layers: int = 2,
        n_phys_targets: int = 5,
        dropout: float = 0.15,
        use_harville_base: bool = True,
    ):
        super().__init__()
        self.n_num = int(n_num)
        self.d_pair_feat = int(d_pair_feat)
        self.d_race_ctx = int(d_race_ctx)
        self.max_field = int(max_field)
        self.d_tab = int(d_tab)
        self.d_seq = int(d_seq)
        self.d_edge = int(d_edge)
        self.d_model = int(d_model)
        self.use_harville_base = bool(use_harville_base)
        if n_heads is None:
            self.seq_n_heads = _largest_divisor_leq(self.d_seq, 4)
            self.attn_n_heads = _largest_divisor_leq(self.d_model, 4)
            self.n_heads = self.seq_n_heads
        else:
            req_heads = int(n_heads)
            self.seq_n_heads = (
                req_heads if self.d_seq % req_heads == 0 else _largest_divisor_leq(self.d_seq, req_heads)
            )
            self.attn_n_heads = req_heads
            self.n_heads = req_heads

        pair_i, pair_j = build_upper_pair_indices(self.max_field)
        self.register_buffer("pair_i", pair_i, persistent=False)
        self.register_buffer("pair_j", pair_j, persistent=False)

        self.cat_embeddings = nn.ModuleList(
            nn.Embedding(int(card), int(dim), padding_idx=0) for card, dim in cat_specs
        )
        cat_dim = sum(int(dim) for _, dim in cat_specs)

        self.tab_encoder = nn.Sequential(
            nn.Linear(2 * self.n_num + cat_dim, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(160, self.d_tab),
            nn.LayerNorm(self.d_tab),
            nn.SiLU(),
        )

        self.seq_encoder = PastRunSeqEncoder(
            d_in=int(d_seq_in),
            k_runs=int(k_runs),
            d_seq=self.d_seq,
            d_cond=self.d_tab + self.d_race_ctx,
            n_heads=self.seq_n_heads,
            n_layers=2,
            dropout=float(dropout),
        )
        self.gate_seq = nn.Parameter(torch.tensor(0.25))

        self.edge_enc = nn.Sequential(
            nn.LayerNorm(self.d_pair_feat),
            nn.Linear(self.d_pair_feat, self.d_edge),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.d_edge, self.d_edge),
            nn.LayerNorm(self.d_edge),
        )

        ctx_in_dim = self.d_tab + self.d_seq + self.d_race_ctx
        self.ctx_in_proj = nn.Sequential(
            nn.Linear(ctx_in_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
        )
        self.attn_blocks = nn.ModuleList(
            PreNormEdgeSetTransformerBlock(
                d_model=self.d_model,
                n_heads=self.attn_n_heads,
                d_edge=self.d_edge,
                dropout=float(dropout),
            )
            for _ in range(int(n_attn_layers))
        )
        self.ctx_norm = nn.LayerNorm(self.d_model)

        self.base_win_head = nn.Linear(self.d_tab, 1)
        self.ctx_win_head = nn.Linear(self.d_model, 1)
        self.ctx_place_head = nn.Linear(self.d_model + self.d_race_ctx, 1)
        self.phys_aux_head = nn.Sequential(
            nn.Linear(self.d_model, 64),
            nn.SiLU(),
            nn.Linear(64, int(n_phys_targets)),
        )

        pair_in_dim = 3 * self.d_model + self.d_edge
        self.pair_mlp = nn.Sequential(
            nn.LayerNorm(pair_in_dim),
            nn.Linear(pair_in_dim, int(d_pair_hidden)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(d_pair_hidden), int(d_pair_hidden) // 2),
            nn.LayerNorm(int(d_pair_hidden) // 2),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.pair_out = nn.Linear(int(d_pair_hidden) // 2, 1)
        self.pair_edge_skip = nn.Linear(self.d_pair_feat, 1, bias=False)

    def _scatter_symmetric_edges(self, edge_vec: torch.Tensor, valid_pair: torch.Tensor) -> torch.Tensor:
        bsz = edge_vec.shape[0]
        edge_mat = edge_vec.new_zeros((bsz, self.max_field, self.max_field, self.d_edge))
        masked_e = edge_vec * valid_pair.unsqueeze(-1).to(edge_vec.dtype)
        edge_mat[:, self.pair_i, self.pair_j, :] = masked_e
        edge_mat[:, self.pair_j, self.pair_i, :] = masked_e
        return edge_mat

    def forward(
        self,
        x_num: torch.Tensor,
        x_miss: torch.Tensor,
        mask: torch.Tensor,
        seq_x: torch.Tensor,
        seq_mask: torch.Tensor,
        pair_feat: torch.Tensor,
        race_ctx: torch.Tensor,
        x_cat: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass.

        Shapes:
          x_num:     [B, M, n_num]
          x_miss:    [B, M, n_num]
          mask:      [B, M] bool (True for valid starter)
          seq_x:     [B, M, K, d_seq_in]
          seq_mask:  [B, M, K] bool
          pair_feat: [B, P, d_pair_feat] where P = M*(M-1)//2 matching (pair_i, pair_j)
          race_ctx:  [B, d_race_ctx]
          x_cat:     optional [B, M, n_cat] long
        """
        bsz, n_slots, _ = x_num.shape
        if n_slots != self.max_field:
            raise ValueError(f"Expected n_slots={self.max_field}, got {n_slots}")

        mf = mask.unsqueeze(-1).to(x_num.dtype)
        parts = [x_num, x_miss]
        if self.cat_embeddings and x_cat is not None:
            for col_idx, emb in enumerate(self.cat_embeddings):
                parts.append(emb(x_cat[:, :, col_idx]))
        h_tab = self.tab_encoder(torch.cat(parts, dim=-1)) * mf

        race_ctx_exp = race_ctx.unsqueeze(1).expand(bsz, n_slots, self.d_race_ctx)
        cond_ctx = torch.cat([h_tab, race_ctx_exp], dim=-1)

        flat_mask = mask.reshape(-1)
        h_seq_flat = h_tab.new_zeros((bsz * n_slots, self.d_seq))
        if flat_mask.any():
            h_seq_valid = self.seq_encoder(
                seq_x.reshape(-1, seq_x.shape[2], seq_x.shape[3])[flat_mask],
                seq_mask.reshape(-1, seq_mask.shape[2])[flat_mask],
                cond_ctx.reshape(-1, cond_ctx.shape[-1])[flat_mask],
            )
            h_seq_flat[flat_mask] = h_seq_valid
        h_seq = h_seq_flat.view(bsz, n_slots, self.d_seq) * mf

        valid_pair = mask[:, self.pair_i] & mask[:, self.pair_j]
        edge_vec = self.edge_enc(pair_feat) * valid_pair.unsqueeze(-1).to(x_num.dtype)
        edge_mat = self._scatter_symmetric_edges(edge_vec, valid_pair)

        h_in = torch.cat([h_tab, self.gate_seq * h_seq, race_ctx_exp], dim=-1)
        h = self.ctx_in_proj(h_in) * mf
        for blk in self.attn_blocks:
            h = blk(h, mask, edge_mat)
        h = self.ctx_norm(h) * mf

        win_logits = (self.base_win_head(h_tab) + self.ctx_win_head(h)).squeeze(-1)
        win_logits = win_logits.masked_fill(~mask, -1e9)
        win_probs = torch.softmax(win_logits.float(), dim=-1).to(x_num.dtype) * mask.to(x_num.dtype)

        place_logits = self.ctx_place_head(torch.cat([h, race_ctx_exp], dim=-1)).squeeze(-1)
        place_probs = torch.sigmoid(place_logits) * mask.to(x_num.dtype)

        # Direct symmetric PairClash logits
        h_i = h[:, self.pair_i, :]
        h_j = h[:, self.pair_j, :]
        pair_sym = torch.cat([h_i + h_j, torch.abs(h_i - h_j), h_i * h_j, edge_vec], dim=-1)
        pair_res = self.pair_out(self.pair_mlp(pair_sym)).squeeze(-1)
        pair_skip = self.pair_edge_skip(pair_feat).squeeze(-1)
        if self.use_harville_base:
            p_w = win_probs.float()
            p_i = p_w[:, self.pair_i]
            p_j = p_w[:, self.pair_j]
            denom_i = torch.clamp(1.0 - p_i, min=1e-6)
            denom_j = torch.clamp(1.0 - p_j, min=1e-6)
            p_harville = p_i * (p_j / denom_i) + p_j * (p_i / denom_j)
            base_pair = torch.log(torch.clamp(p_harville, min=1e-12)).to(x_num.dtype)
        else:
            base_pair = win_logits[:, self.pair_i] + win_logits[:, self.pair_j]
        pair_logits = (base_pair + pair_res + pair_skip).masked_fill(~valid_pair, -1e9)
        pair_probs = torch.softmax(pair_logits.float(), dim=-1).to(x_num.dtype) * valid_pair.to(x_num.dtype)

        phys_pred = self.phys_aux_head(h) * mf

        return {
            "win_logits": win_logits,
            "win_probs": win_probs,
            "place_logits": place_logits,
            "place_probs": place_probs,
            "pair_logits": pair_logits,
            "pair_probs": pair_probs,
            "valid_pair": valid_pair,
            "phys_pred": phys_pred,
        }
