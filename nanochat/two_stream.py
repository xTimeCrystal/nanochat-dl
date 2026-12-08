"""Asymmetric Two-Stream Residual Backbones (non-looped, torch.compile-friendly).

Splits sublayer writes and depth reads across two streams (e.g. an additive stream
paired with an AttnRes softmax bank, or two separate AttnRes banks), optionally letting
one stream dynamically query the other's bank or giving Attention V a separate depth read.

Round 1 modes:
  - mlp_add_attn_ar      : additive token stream t = e + sum(u^m); static AttnRes over Attn outputs {a^m}
  - attn_add_mlp_ar      : flipped — additive context stream c = sum(a^m); static AttnRes over {e, u^m}
  - mlp_add_dynq_attn_ar : additive token stream t dynamically queries Attn bank: q = w + P(norm(t))/sqrt(D)
  - attn_add_dynq_mlp_ar : flipped — additive context stream c dynamically queries Token/MLP bank {e, u^m}
  - emb_add_dynq_bank    : protected embedding e outside softmax dynamically queries full computed bank {o^m}
  - delta_ar             : symmetric hybrid control (Delta AttnRes): additive sum(e, o^m) + static AttnRes({e, o^m})
  - soft_token_attn_ar   : token stream t = e + sum(u^m) + sum(tanh(gamma_l) * a^m) + static AttnRes({a^m})
  - dual_ar_split        : two separate static AttnRes banks, one over {e, u^m} and one over {a^m}
  - dual_ar_crossq       : two AttnRes banks; token-bank read r_U dynamically queries Attn bank {a^m}

Round 2 modes (zero / <0.4% FLOPs, scale-balanced & RD-AttnRes value-path):
  - dual_ar_gated        : dual_ar_split + learned per-read balance scalar: rms_norm(r_U + exp(g_s) * r_A)
  - dual_ar_crossq_lr32  : dual_ar_crossq with rank-32 low-rank dynamic cross-query (16x cheaper than D x D)
  - rms_mlp_add_attn_ar  : RMSNorm-balanced mlp_add_attn_ar: rms_norm(rms_norm(t) + exp(g_s) * r_A)
  - rms_attn_add_mlp_ar  : RMSNorm-balanced attn_add_mlp_ar: rms_norm(r_U + exp(g_s) * c / sqrt(rms(c)^2 + 1))
  - rms_delta_ar         : RMSNorm-balanced Delta AttnRes: rms_norm(rms_norm(s) + exp(g_s) * r)
  - attn_res_rd_val      : RD-AttnRes — full AttnRes bank with a separate static depth-read for Attention W_V
  - dual_ar_rd_val       : dual_ar_split with a separate static depth-read for Attention W_V (over {e, u} + {a})

Round 3 modes (zero extra FLOPs extensions of Round 2 winners):
  - dual_ar_rd_val_gated : dual_ar_rd_val + learned per-read balance scalars on both context and value reads
  - dual_ar_rd_qkv       : dual_ar_split with separate static dual-bank depth-reads for BOTH K and V (Q/K/V decoupled)
  - attn_res_rd_qkv      : full AttnRes bank with separate static depth-reads for BOTH K and V (Q/K/V decoupled)
  - dual_ar_mh_rd_val    : dual_ar_rd_val with channel-grouped (per-head) value depth-reads over {e, u} and {a}

Round 4 modes (zero extra FLOPs — QKV-gated, token-conditioned value gate, and clean ablations of 0.920537):
  - dual_ar_rd_qkv_gated    : dual_ar_rd_qkv + separate exp(g) balance gates on Q/MLP, K, and V (clamped [-6, 6])
  - dual_ar_rd_val_tok_gate : dual_ar_rd_val_gated + per-token e-conditioned scalar gate on W_V: exp(g_l + <u_l, norm(e)>/sqrt(C))
  - dual_ar_rd_val_only_u   : hard-typed value ablation — gated dual ctx, W_V reads ONLY {e, u} bank (0% {a})
  - dual_ar_rd_val_vg_only  : gate ablation — ungated dual ctx, gated W_V (val_balance_gates only)

Round 5 modes (zero extra FLOPs — systematic exploration of the 0.9165 only_u breakthrough):
  - attn_res_rd_val_only_u        : single-bank AttnRes for Q/K/MLP/Final + W_V reads ONLY {e, u} (o_v[0::2]) (+3.6k scalars!)
  - dual_ar_rd_val_only_e         : Kerce & Fox control — gated dual ctx, W_V reads ONLY raw embedding e (0% {u}, 0% {a})
  - dual_ar_rd_qk_gated_v_only_u  : decoupled gated Q & K dual-bank + {e, u}-only W_V
  - dual_ar_rd_val_only_u_ungated : ungated dual-bank ctx (r_u + r_a) + {e, u}-only W_V
  - dual_ar_rd_kv_only_u          : gated dual-bank Q/MLP + BOTH K and V read ONLY {e, u}
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


TWO_STREAM_MODES = (
    # Round 1
    "mlp_add_attn_ar",
    "attn_add_mlp_ar",
    "mlp_add_dynq_attn_ar",
    "attn_add_dynq_mlp_ar",
    "emb_add_dynq_bank",
    "delta_ar",
    "soft_token_attn_ar",
    "dual_ar_split",
    "dual_ar_crossq",
    # Round 2
    "dual_ar_gated",
    "dual_ar_crossq_lr32",
    "rms_mlp_add_attn_ar",
    "rms_attn_add_mlp_ar",
    "rms_delta_ar",
    "attn_res_rd_val",
    "dual_ar_rd_val",
    # Round 3
    "dual_ar_rd_val_gated",
    "dual_ar_rd_qkv",
    "attn_res_rd_qkv",
    "dual_ar_mh_rd_val",
    # Round 4
    "dual_ar_rd_qkv_gated",
    "dual_ar_rd_val_tok_gate",
    "dual_ar_rd_val_only_u",
    "dual_ar_rd_val_vg_only",
    # Round 5
    "attn_res_rd_val_only_u",
    "dual_ar_rd_val_only_e",
    "dual_ar_rd_qk_gated_v_only_u",
    "dual_ar_rd_val_only_u_ungated",
    "dual_ar_rd_kv_only_u",
)


def _rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def _soft_unit_norm(x: torch.Tensor) -> torch.Tensor:
    """Smoothly bounds rms(x) to <= 1 while remaining exact 0 when x == 0 (safe for zero-init c_proj)."""
    ms = x.float().square().mean(dim=-1, keepdim=True)
    return (x.float() * torch.rsqrt(ms + 1.0)).to(x.dtype)


def _ar_read_static(bank_v: list[torch.Tensor], bank_k: list[torch.Tensor], w: torch.Tensor) -> torch.Tensor:
    """Softmax depth-read of `bank_v` using pre-normed keys `bank_k` and static query `w` (C,)."""
    n = len(bank_v)
    if n == 1:
        return bank_v[0]
    wf = w.float()
    scores = torch.stack([(k.float() * wf).sum(dim=-1) for k in bank_k], dim=0)  # (K, B, T)
    alpha = F.softmax(scores, dim=0).to(bank_v[0].dtype)
    out = alpha[0].unsqueeze(-1) * bank_v[0]
    for m in range(1, n):
        out = out + alpha[m].unsqueeze(-1) * bank_v[m]
    return out


def _ar_read_static_mh(bank_v: list[torch.Tensor], bank_k: list[torch.Tensor], w: torch.Tensor, n_head: int) -> torch.Tensor:
    """Channel-grouped (per-head) softmax depth-read of `bank_v` using pre-normed keys `bank_k` and static query `w` (C,)."""
    n = len(bank_v)
    if n == 1:
        return bank_v[0]
    B, T, C = bank_v[0].shape
    hd = C // n_head
    wf = w.float().view(n_head, hd)  # (H, hd)
    scores = torch.stack([(k.view(B, T, n_head, hd).float() * wf).sum(dim=-1) for k in bank_k], dim=0)  # (K, B, T, H)
    alpha = F.softmax(scores, dim=0).to(bank_v[0].dtype)  # (K, B, T, H)
    out = alpha[0].unsqueeze(-1) * bank_v[0].view(B, T, n_head, hd)
    for m in range(1, n):
        out = out + alpha[m].unsqueeze(-1) * bank_v[m].view(B, T, n_head, hd)
    return out.reshape(B, T, C)


def _ar_read_dyn(bank_v: list[torch.Tensor], bank_k: list[torch.Tensor], q: torch.Tensor) -> torch.Tensor:
    """Softmax depth-read of `bank_v` using pre-normed keys `bank_k` and per-token query `q` (B, T, C) fp32."""
    n = len(bank_v)
    if n == 1:
        return bank_v[0]
    scores = torch.stack([(k.float() * q).sum(dim=-1) for k in bank_k], dim=0)  # (K, B, T)
    alpha = F.softmax(scores, dim=0).to(bank_v[0].dtype)
    out = alpha[0].unsqueeze(-1) * bank_v[0]
    for m in range(1, n):
        out = out + alpha[m].unsqueeze(-1) * bank_v[m]
    return out


class TwoStreamBackbone(nn.Module):
    """Drop-in replacement for AttnResBackbone implementing asymmetric 2-stream residual modes."""

    def __init__(self, blocks: nn.ModuleList, model_dim: int, mode: str, linear_cls, n_head: int = 1):
        super().__init__()
        assert mode in TWO_STREAM_MODES, f"Unknown two_stream_mode: {mode}"
        assert len(blocks) % 2 == 0 and len(blocks) >= 2
        assert model_dim % n_head == 0, f"model_dim ({model_dim}) must be divisible by n_head ({n_head})"
        self.blocks = blocks
        self.model_dim = model_dim
        self.n_head = n_head
        self.n_layer = len(blocks) // 2
        self.mode = mode
        self.inv_sqrt_d = 1.0 / math.sqrt(model_dim)
        n_reads = len(blocks) + 1  # s = 0..2L-1 before each sublayer, plus s = 2L final readout

        # Exact counts of >=2-slot bank reads so ZERO parameters ever get dead gradients.
        n_q_primary = 0
        n_q_secondary = 0
        n_q_key_a = 0
        n_q_key_b = 0
        n_q_val_a = 0
        n_q_val_b = 0
        n_val_gate_w = 0
        n_bal_gates = 0
        n_key_bal_gates = 0
        n_val_bal_gates = 0

        if mode in ("mlp_add_attn_ar", "mlp_add_dynq_attn_ar", "soft_token_attn_ar", "rms_mlp_add_attn_ar"):
            n_q_primary = max(0, n_reads - 3)
            if mode == "rms_mlp_add_attn_ar":
                # Applies whenever a_v is non-empty: s = 1..2L (count = 2L)
                n_bal_gates = len(blocks)
        elif mode in ("attn_add_mlp_ar", "attn_add_dynq_mlp_ar", "emb_add_dynq_bank", "rms_attn_add_mlp_ar"):
            n_q_primary = max(0, n_reads - 2)
            if mode == "rms_attn_add_mlp_ar":
                n_bal_gates = len(blocks)  # s = 1..2L where add_stream is non-None
        elif mode in ("delta_ar", "rms_delta_ar"):
            n_q_primary = max(0, n_reads - 1)
            if mode == "rms_delta_ar":
                n_bal_gates = len(blocks)  # s = 1..2L where s != r
        elif mode in ("dual_ar_split", "dual_ar_crossq", "dual_ar_gated", "dual_ar_crossq_lr32",
                      "dual_ar_rd_val", "dual_ar_rd_val_gated", "dual_ar_rd_qkv", "dual_ar_mh_rd_val",
                      "dual_ar_rd_qkv_gated", "dual_ar_rd_val_tok_gate", "dual_ar_rd_val_only_u", "dual_ar_rd_val_vg_only",
                      "dual_ar_rd_val_only_e", "dual_ar_rd_qk_gated_v_only_u", "dual_ar_rd_val_only_u_ungated", "dual_ar_rd_kv_only_u"):
            n_q_primary = max(0, n_reads - 2)   # u_bank (s >= 2)
            n_q_secondary = max(0, n_reads - 3) # a_bank (s >= 3)
            if mode in ("dual_ar_gated", "dual_ar_rd_val_gated", "dual_ar_rd_qkv_gated",
                        "dual_ar_rd_val_tok_gate", "dual_ar_rd_val_only_u",
                        "dual_ar_rd_val_only_e", "dual_ar_rd_qk_gated_v_only_u", "dual_ar_rd_kv_only_u"):
                n_bal_gates = len(blocks)       # s = 1..2L where a_v is non-empty
            if mode in ("dual_ar_rd_val", "dual_ar_rd_val_gated", "dual_ar_rd_qkv", "dual_ar_mh_rd_val",
                        "dual_ar_rd_qkv_gated", "dual_ar_rd_val_tok_gate", "dual_ar_rd_val_vg_only"):
                # Value read runs at Attention layers l = 1..L-1 (s = 2, 4, ..., 2L-2):
                #   u_bank has >= 2 slots for l >= 1 (count = L - 1)
                #   a_bank has >= 2 slots for l >= 2 (count = L - 2)
                n_q_val_a = max(0, self.n_layer - 1)
                n_q_val_b = max(0, self.n_layer - 2)
            elif mode in ("dual_ar_rd_val_only_u", "dual_ar_rd_qk_gated_v_only_u",
                          "dual_ar_rd_val_only_u_ungated", "dual_ar_rd_kv_only_u"):
                n_q_val_a = max(0, self.n_layer - 1)
            if mode in ("dual_ar_rd_val_gated", "dual_ar_rd_qkv_gated", "dual_ar_rd_val_tok_gate", "dual_ar_rd_val_vg_only"):
                n_val_bal_gates = max(0, self.n_layer - 1)  # l = 1..L-1 where a_v is non-empty
            if mode == "dual_ar_rd_val_tok_gate":
                n_val_gate_w = max(0, self.n_layer - 1)
            if mode in ("dual_ar_rd_qkv", "dual_ar_rd_qkv_gated", "dual_ar_rd_qk_gated_v_only_u"):
                n_q_key_a = max(0, self.n_layer - 1)
                n_q_key_b = max(0, self.n_layer - 2)
            elif mode == "dual_ar_rd_kv_only_u":
                n_q_key_a = max(0, self.n_layer - 1)
            if mode in ("dual_ar_rd_qkv_gated", "dual_ar_rd_qk_gated_v_only_u"):
                n_key_bal_gates = max(0, self.n_layer - 1)
        elif mode in ("attn_res_rd_val", "attn_res_rd_qkv", "attn_res_rd_val_only_u"):
            # Primary full AttnRes over all_bank (s >= 1, count = 2L);
            # Separate Value (and optionally Key) reads at Attention layers l = 1..L-1
            n_q_primary = max(0, n_reads - 1)
            n_q_val_a = max(0, self.n_layer - 1)
            if mode == "attn_res_rd_qkv":
                n_q_key_a = max(0, self.n_layer - 1)
        else:
            raise ValueError(mode)

        self.pseudo_queries = nn.Parameter(torch.zeros(n_q_primary, model_dim))
        self.pseudo_queries_b = nn.Parameter(torch.zeros(n_q_secondary, model_dim)) if n_q_secondary > 0 else None
        self.key_queries_a = nn.Parameter(torch.zeros(n_q_key_a, model_dim)) if n_q_key_a > 0 else None
        self.key_queries_b = nn.Parameter(torch.zeros(n_q_key_b, model_dim)) if n_q_key_b > 0 else None
        self.val_queries_a = nn.Parameter(torch.zeros(n_q_val_a, model_dim)) if n_q_val_a > 0 else None
        self.val_queries_b = nn.Parameter(torch.zeros(n_q_val_b, model_dim)) if n_q_val_b > 0 else None
        self.val_gate_w = nn.Parameter(torch.zeros(n_val_gate_w, model_dim)) if n_val_gate_w > 0 else None

        # Dynamic cross-stream query projections P_s
        self.query_projs = nn.ModuleList()
        self.query_projs_down = nn.ModuleList()
        self.query_projs_up = nn.ModuleList()
        if mode in ("mlp_add_dynq_attn_ar", "attn_add_dynq_mlp_ar", "emb_add_dynq_bank"):
            self.query_projs = nn.ModuleList([linear_cls(model_dim, model_dim, bias=False) for _ in range(n_q_primary)])
        elif mode == "dual_ar_crossq":
            self.query_projs = nn.ModuleList([linear_cls(model_dim, model_dim, bias=False) for _ in range(n_q_secondary)])
        elif mode == "dual_ar_crossq_lr32":
            rank = 32
            self.query_projs_down = nn.ModuleList([linear_cls(model_dim, rank, bias=False) for _ in range(n_q_secondary)])
            self.query_projs_up = nn.ModuleList([linear_cls(rank, model_dim, bias=False) for _ in range(n_q_secondary)])

        # Learned per-layer / per-read scalar gates
        self.attn_write_gates = nn.Parameter(torch.zeros(self.n_layer)) if mode == "soft_token_attn_ar" else None
        self.balance_gates = nn.Parameter(torch.zeros(n_bal_gates)) if n_bal_gates > 0 else None
        self.key_balance_gates = nn.Parameter(torch.zeros(n_key_bal_gates)) if n_key_bal_gates > 0 else None
        self.val_balance_gates = nn.Parameter(torch.zeros(n_val_bal_gates)) if n_val_bal_gates > 0 else None
        self._gate_clamp = 6.0 if mode in ("dual_ar_rd_qkv_gated", "dual_ar_rd_val_tok_gate", "dual_ar_rd_val_only_u",
                                           "dual_ar_rd_val_vg_only", "dual_ar_rd_val_only_e", "dual_ar_rd_qk_gated_v_only_u",
                                           "dual_ar_rd_kv_only_u") else 4.0

    @torch.no_grad()
    def init_weights(self):
        torch.nn.init.zeros_(self.pseudo_queries)
        if self.pseudo_queries_b is not None:
            torch.nn.init.zeros_(self.pseudo_queries_b)
        if self.key_queries_a is not None:
            torch.nn.init.zeros_(self.key_queries_a)
        if self.key_queries_b is not None:
            torch.nn.init.zeros_(self.key_queries_b)
        if self.val_queries_a is not None:
            torch.nn.init.zeros_(self.val_queries_a)
        if self.val_queries_b is not None:
            torch.nn.init.zeros_(self.val_queries_b)
        if self.val_gate_w is not None:
            torch.nn.init.zeros_(self.val_gate_w)
        for proj in self.query_projs:
            torch.nn.init.zeros_(proj.weight)
        if len(self.query_projs_down) > 0:
            s = (3.0 ** 0.5) * (self.model_dim ** -0.5)
            for p_dn, p_up in zip(self.query_projs_down, self.query_projs_up):
                torch.nn.init.uniform_(p_dn.weight, -s, s)
                torch.nn.init.zeros_(p_up.weight)
        if self.attn_write_gates is not None:
            torch.nn.init.zeros_(self.attn_write_gates)
        if self.balance_gates is not None:
            torch.nn.init.zeros_(self.balance_gates)
        if self.key_balance_gates is not None:
            torch.nn.init.zeros_(self.key_balance_gates)
        if self.val_balance_gates is not None:
            torch.nn.init.zeros_(self.val_balance_gates)

    def attn_res_params(self) -> list[nn.Parameter]:
        ps = [self.pseudo_queries]
        if self.pseudo_queries_b is not None:
            ps.append(self.pseudo_queries_b)
        if self.key_queries_a is not None:
            ps.append(self.key_queries_a)
        if self.key_queries_b is not None:
            ps.append(self.key_queries_b)
        if self.val_queries_a is not None:
            ps.append(self.val_queries_a)
        if self.val_queries_b is not None:
            ps.append(self.val_queries_b)
        if self.val_gate_w is not None:
            ps.append(self.val_gate_w)
        return ps

    def gate_params(self) -> list[nn.Parameter]:
        ps = []
        if self.attn_write_gates is not None:
            ps.append(self.attn_write_gates)
        if self.balance_gates is not None:
            ps.append(self.balance_gates)
        if self.key_balance_gates is not None:
            ps.append(self.key_balance_gates)
        if self.val_balance_gates is not None:
            ps.append(self.val_balance_gates)
        return ps

    def non_matrix_params(self) -> list[nn.Parameter]:
        return self.attn_res_params() + self.gate_params()

    def _bal(self, idx: int, dtype: torch.dtype) -> torch.Tensor:
        c = self._gate_clamp
        return torch.exp(self.balance_gates[idx].float().clamp(-c, c)).to(dtype)

    def _key_bal(self, idx: int, dtype: torch.dtype) -> torch.Tensor:
        c = self._gate_clamp
        return torch.exp(self.key_balance_gates[idx].float().clamp(-c, c)).to(dtype)

    def _val_bal(self, idx: int, dtype: torch.dtype) -> torch.Tensor:
        c = self._gate_clamp
        return torch.exp(self.val_balance_gates[idx].float().clamp(-c, c)).to(dtype)

    def _read(self, mode: str, s: int, e: torch.Tensor, add_stream: torch.Tensor | None,
              u_v: list[torch.Tensor], u_k: list[torch.Tensor],
              a_v: list[torch.Tensor], a_k: list[torch.Tensor],
              o_v: list[torch.Tensor], o_k: list[torch.Tensor]) -> torch.Tensor:
        if mode in ("mlp_add_attn_ar", "soft_token_attn_ar"):
            if not a_v:
                h = add_stream
            elif len(a_v) == 1:
                h = add_stream + a_v[0]
            else:
                h = add_stream + _ar_read_static(a_v, a_k, self.pseudo_queries[s - 3])
            return _rms_norm(h)

        if mode == "rms_mlp_add_attn_ar":
            t_hat = _rms_norm(add_stream)
            if not a_v:
                return t_hat
            r_a = a_v[0] if len(a_v) == 1 else _ar_read_static(a_v, a_k, self.pseudo_queries[s - 3])
            return _rms_norm(t_hat + self._bal(s - 1, t_hat.dtype) * r_a)

        if mode == "attn_add_mlp_ar":
            r_u = u_v[0] if len(u_v) == 1 else _ar_read_static(u_v, u_k, self.pseudo_queries[s - 2])
            h = r_u if add_stream is None else add_stream + r_u
            return _rms_norm(h)

        if mode == "rms_attn_add_mlp_ar":
            r_u = u_v[0] if len(u_v) == 1 else _ar_read_static(u_v, u_k, self.pseudo_queries[s - 2])
            if add_stream is None:
                return _rms_norm(r_u)
            return _rms_norm(r_u + self._bal(s - 1, r_u.dtype) * _soft_unit_norm(add_stream))

        if mode == "mlp_add_dynq_attn_ar":
            if not a_v:
                h = add_stream
            elif len(a_v) == 1:
                h = add_stream + a_v[0]
            else:
                qi = s - 3
                q = self.pseudo_queries[qi].float() + self.query_projs[qi](_rms_norm(add_stream)).float() * self.inv_sqrt_d
                h = add_stream + _ar_read_dyn(a_v, a_k, q)
            return _rms_norm(h)

        if mode == "attn_add_dynq_mlp_ar":
            if len(u_v) == 1:
                r_u = u_v[0]
            else:
                qi = s - 2
                q = self.pseudo_queries[qi].float() + self.query_projs[qi](_rms_norm(add_stream)).float() * self.inv_sqrt_d
                r_u = _ar_read_dyn(u_v, u_k, q)
            h = r_u if add_stream is None else add_stream + r_u
            return _rms_norm(h)

        if mode == "emb_add_dynq_bank":
            if not o_v:
                h = e
            elif len(o_v) == 1:
                h = e + o_v[0]
            else:
                qi = s - 2
                q = self.pseudo_queries[qi].float() + self.query_projs[qi](_rms_norm(e)).float() * self.inv_sqrt_d
                h = e + _ar_read_dyn(o_v, o_k, q)
            return _rms_norm(h)

        if mode == "delta_ar":
            r = o_v[0] if len(o_v) == 1 else _ar_read_static(o_v, o_k, self.pseudo_queries[s - 1])
            return _rms_norm(add_stream + r)

        if mode == "rms_delta_ar":
            s_hat = _rms_norm(add_stream)
            if len(o_v) == 1:
                return s_hat
            r = _ar_read_static(o_v, o_k, self.pseudo_queries[s - 1])
            return _rms_norm(s_hat + self._bal(s - 1, s_hat.dtype) * r)

        if mode in ("attn_res_rd_val", "attn_res_rd_qkv", "attn_res_rd_val_only_u"):
            r = o_v[0] if len(o_v) == 1 else _ar_read_static(o_v, o_k, self.pseudo_queries[s - 1])
            return _rms_norm(r)

        if mode in ("dual_ar_split", "dual_ar_rd_val", "dual_ar_rd_qkv", "dual_ar_mh_rd_val",
                    "dual_ar_rd_val_vg_only", "dual_ar_rd_val_only_u_ungated"):
            r_u = u_v[0] if len(u_v) == 1 else _ar_read_static(u_v, u_k, self.pseudo_queries[s - 2])
            if not a_v:
                h = r_u
            elif len(a_v) == 1:
                h = r_u + a_v[0]
            else:
                h = r_u + _ar_read_static(a_v, a_k, self.pseudo_queries_b[s - 3])
            return _rms_norm(h)

        if mode in ("dual_ar_gated", "dual_ar_rd_val_gated", "dual_ar_rd_qkv_gated",
                    "dual_ar_rd_val_tok_gate", "dual_ar_rd_val_only_u",
                    "dual_ar_rd_val_only_e", "dual_ar_rd_qk_gated_v_only_u", "dual_ar_rd_kv_only_u"):
            r_u = u_v[0] if len(u_v) == 1 else _ar_read_static(u_v, u_k, self.pseudo_queries[s - 2])
            if not a_v:
                return _rms_norm(r_u)
            r_a = a_v[0] if len(a_v) == 1 else _ar_read_static(a_v, a_k, self.pseudo_queries_b[s - 3])
            return _rms_norm(r_u + self._bal(s - 1, r_u.dtype) * r_a)

        if mode == "dual_ar_crossq":
            r_u = u_v[0] if len(u_v) == 1 else _ar_read_static(u_v, u_k, self.pseudo_queries[s - 2])
            if not a_v:
                h = r_u
            elif len(a_v) == 1:
                h = r_u + a_v[0]
            else:
                qi = s - 3
                q = self.pseudo_queries_b[qi].float() + self.query_projs[qi](_rms_norm(r_u)).float() * self.inv_sqrt_d
                h = r_u + _ar_read_dyn(a_v, a_k, q)
            return _rms_norm(h)

        if mode == "dual_ar_crossq_lr32":
            r_u = u_v[0] if len(u_v) == 1 else _ar_read_static(u_v, u_k, self.pseudo_queries[s - 2])
            if not a_v:
                h = r_u
            elif len(a_v) == 1:
                h = r_u + a_v[0]
            else:
                qi = s - 3
                dq = self.query_projs_up[qi](self.query_projs_down[qi](_rms_norm(r_u)))
                q = self.pseudo_queries_b[qi].float() + dq.float() * self.inv_sqrt_d
                h = r_u + _ar_read_dyn(a_v, a_k, q)
            return _rms_norm(h)

        raise ValueError(mode)

    def _read_key(self, mode: str, layer_idx: int,
                  u_v: list[torch.Tensor], u_k: list[torch.Tensor],
                  a_v: list[torch.Tensor], a_k: list[torch.Tensor],
                  o_v: list[torch.Tensor], o_k: list[torch.Tensor]) -> torch.Tensor | None:
        if layer_idx == 0:
            return None  # only 1 slot (e) at layer 0 -> identical to h
        if mode == "attn_res_rd_qkv":
            return _rms_norm(_ar_read_static(o_v, o_k, self.key_queries_a[layer_idx - 1]))
        if mode == "dual_ar_rd_qkv":
            r_u = _ar_read_static(u_v, u_k, self.key_queries_a[layer_idx - 1])
            r_a = a_v[0] if len(a_v) == 1 else _ar_read_static(a_v, a_k, self.key_queries_b[layer_idx - 2])
            return _rms_norm(r_u + r_a)
        if mode in ("dual_ar_rd_qkv_gated", "dual_ar_rd_qk_gated_v_only_u"):
            r_u = _ar_read_static(u_v, u_k, self.key_queries_a[layer_idx - 1])
            r_a = a_v[0] if len(a_v) == 1 else _ar_read_static(a_v, a_k, self.key_queries_b[layer_idx - 2])
            return _rms_norm(r_u + self._key_bal(layer_idx - 1, r_u.dtype) * r_a)
        if mode == "dual_ar_rd_kv_only_u":
            return _rms_norm(_ar_read_static(u_v, u_k, self.key_queries_a[layer_idx - 1]))
        return None

    def _read_val(self, mode: str, layer_idx: int,
                  u_v: list[torch.Tensor], u_k: list[torch.Tensor],
                  a_v: list[torch.Tensor], a_k: list[torch.Tensor],
                  o_v: list[torch.Tensor], o_k: list[torch.Tensor]) -> torch.Tensor | None:
        if layer_idx == 0:
            return None  # only 1 slot (e) at layer 0 -> identical to h
        if mode in ("attn_res_rd_val", "attn_res_rd_qkv"):
            return _rms_norm(_ar_read_static(o_v, o_k, self.val_queries_a[layer_idx - 1]))
        if mode == "attn_res_rd_val_only_u":
            # o_v[0::2] = [e, u_0, u_1, ..., u_{l-1}] (even indices = embedding + MLP outputs only)
            return _rms_norm(_ar_read_static(o_v[0::2], o_k[0::2], self.val_queries_a[layer_idx - 1]))
        if mode in ("dual_ar_rd_val", "dual_ar_rd_qkv"):
            r_u = _ar_read_static(u_v, u_k, self.val_queries_a[layer_idx - 1])
            r_a = a_v[0] if len(a_v) == 1 else _ar_read_static(a_v, a_k, self.val_queries_b[layer_idx - 2])
            return _rms_norm(r_u + r_a)
        if mode in ("dual_ar_rd_val_gated", "dual_ar_rd_qkv_gated", "dual_ar_rd_val_vg_only"):
            r_u = _ar_read_static(u_v, u_k, self.val_queries_a[layer_idx - 1])
            r_a = a_v[0] if len(a_v) == 1 else _ar_read_static(a_v, a_k, self.val_queries_b[layer_idx - 2])
            return _rms_norm(r_u + self._val_bal(layer_idx - 1, r_u.dtype) * r_a)
        if mode == "dual_ar_rd_val_tok_gate":
            r_u = _ar_read_static(u_v, u_k, self.val_queries_a[layer_idx - 1])
            r_a = a_v[0] if len(a_v) == 1 else _ar_read_static(a_v, a_k, self.val_queries_b[layer_idx - 2])
            c = self._gate_clamp
            g_tok = self.val_balance_gates[layer_idx - 1].float() + (
                (u_k[0].float() * self.val_gate_w[layer_idx - 1].float()).sum(dim=-1, keepdim=True) * self.inv_sqrt_d
            )
            scale = torch.exp(g_tok.clamp(-c, c)).to(r_u.dtype)
            return _rms_norm(r_u + scale * r_a)
        if mode in ("dual_ar_rd_val_only_u", "dual_ar_rd_qk_gated_v_only_u",
                    "dual_ar_rd_val_only_u_ungated", "dual_ar_rd_kv_only_u"):
            return _rms_norm(_ar_read_static(u_v, u_k, self.val_queries_a[layer_idx - 1]))
        if mode == "dual_ar_rd_val_only_e":
            return u_k[0]  # _rms_norm(e) directly (raw token embedding only, 0% {u}, 0% {a})
        if mode == "dual_ar_mh_rd_val":
            r_u = _ar_read_static_mh(u_v, u_k, self.val_queries_a[layer_idx - 1], self.n_head)
            r_a = a_v[0] if len(a_v) == 1 else _ar_read_static_mh(a_v, a_k, self.val_queries_b[layer_idx - 2], self.n_head)
            return _rms_norm(r_u + r_a)
        return None

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        mode = self.mode
        e = x
        add_stream: torch.Tensor | None = None
        u_v: list[torch.Tensor] = []
        u_k: list[torch.Tensor] = []
        a_v: list[torch.Tensor] = []
        a_k: list[torch.Tensor] = []
        o_v: list[torch.Tensor] = []
        o_k: list[torch.Tensor] = []

        if mode in ("mlp_add_attn_ar", "mlp_add_dynq_attn_ar", "soft_token_attn_ar", "rms_mlp_add_attn_ar", "delta_ar", "rms_delta_ar"):
            add_stream = e
        if mode in ("attn_add_mlp_ar", "attn_add_dynq_mlp_ar", "rms_attn_add_mlp_ar",
                    "dual_ar_split", "dual_ar_crossq", "dual_ar_gated", "dual_ar_crossq_lr32",
                    "dual_ar_rd_val", "dual_ar_rd_val_gated", "dual_ar_rd_qkv", "dual_ar_mh_rd_val",
                    "dual_ar_rd_qkv_gated", "dual_ar_rd_val_tok_gate", "dual_ar_rd_val_only_u", "dual_ar_rd_val_vg_only",
                    "dual_ar_rd_val_only_e", "dual_ar_rd_qk_gated_v_only_u", "dual_ar_rd_val_only_u_ungated", "dual_ar_rd_kv_only_u"):
            u_v.append(e)
            u_k.append(_rms_norm(e))
        if mode in ("delta_ar", "rms_delta_ar", "attn_res_rd_val", "attn_res_rd_qkv", "attn_res_rd_val_only_u"):
            o_v.append(e)
            o_k.append(_rms_norm(e))

        is_rd_val = mode in ("attn_res_rd_val", "dual_ar_rd_val", "dual_ar_rd_val_gated",
                             "dual_ar_rd_qkv", "attn_res_rd_qkv", "dual_ar_mh_rd_val",
                             "dual_ar_rd_qkv_gated", "dual_ar_rd_val_tok_gate",
                             "dual_ar_rd_val_only_u", "dual_ar_rd_val_vg_only",
                             "attn_res_rd_val_only_u", "dual_ar_rd_val_only_e",
                             "dual_ar_rd_qk_gated_v_only_u", "dual_ar_rd_val_only_u_ungated", "dual_ar_rd_kv_only_u")
        is_rd_key = mode in ("dual_ar_rd_qkv", "attn_res_rd_qkv", "dual_ar_rd_qkv_gated",
                             "dual_ar_rd_qk_gated_v_only_u", "dual_ar_rd_kv_only_u")

        for s, block in enumerate(self.blocks):
            h = self._read(mode, s, e, add_stream, u_v, u_k, a_v, a_k, o_v, o_k)
            is_attn = (s % 2 == 0)
            if is_attn and (is_rd_val or is_rd_key):
                layer_idx = s // 2
                h_k = self._read_key(mode, layer_idx, u_v, u_k, a_v, a_k, o_v, o_k) if is_rd_key else None
                h_v = self._read_val(mode, layer_idx, u_v, u_k, a_v, a_k, o_v, o_k) if is_rd_val else None
                y = block(h, *args, x_k=h_k, x_v=h_v, **kwargs)
            else:
                y = block(h, *args, **kwargs)

            if mode in ("mlp_add_attn_ar", "mlp_add_dynq_attn_ar", "rms_mlp_add_attn_ar"):
                if is_attn:
                    a_v.append(y)
                    a_k.append(_rms_norm(y))
                else:
                    add_stream = add_stream + y
            elif mode == "soft_token_attn_ar":
                if is_attn:
                    a_v.append(y)
                    a_k.append(_rms_norm(y))
                    g = torch.tanh(self.attn_write_gates[s // 2]).to(y.dtype)
                    add_stream = add_stream + g * y
                else:
                    add_stream = add_stream + y
            elif mode in ("attn_add_mlp_ar", "attn_add_dynq_mlp_ar", "rms_attn_add_mlp_ar"):
                if is_attn:
                    add_stream = y if add_stream is None else add_stream + y
                else:
                    u_v.append(y)
                    u_k.append(_rms_norm(y))
            elif mode in ("emb_add_dynq_bank", "attn_res_rd_val", "attn_res_rd_qkv", "attn_res_rd_val_only_u"):
                o_v.append(y)
                o_k.append(_rms_norm(y))
            elif mode in ("delta_ar", "rms_delta_ar"):
                add_stream = add_stream + y
                o_v.append(y)
                o_k.append(_rms_norm(y))
            elif mode in ("dual_ar_split", "dual_ar_crossq", "dual_ar_gated", "dual_ar_crossq_lr32",
                          "dual_ar_rd_val", "dual_ar_rd_val_gated", "dual_ar_rd_qkv", "dual_ar_mh_rd_val",
                          "dual_ar_rd_qkv_gated", "dual_ar_rd_val_tok_gate", "dual_ar_rd_val_only_u", "dual_ar_rd_val_vg_only",
                          "dual_ar_rd_val_only_e", "dual_ar_rd_qk_gated_v_only_u", "dual_ar_rd_val_only_u_ungated", "dual_ar_rd_kv_only_u"):
                if is_attn:
                    a_v.append(y)
                    a_k.append(_rms_norm(y))
                else:
                    u_v.append(y)
                    u_k.append(_rms_norm(y))

        return self._read(mode, len(self.blocks), e, add_stream, u_v, u_k, a_v, a_k, o_v, o_k)
