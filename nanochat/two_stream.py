"""Asymmetric Two-Stream Residual Backbones (non-looped, torch.compile-friendly).

Splits sublayer writes and depth reads across two streams (e.g. an additive stream
paired with an AttnRes softmax bank, or two separate AttnRes banks), optionally letting
one stream dynamically query the other's bank.

Supported modes (`two_stream_mode`):
  - mlp_add_attn_ar      : additive token stream t = e + sum(u^m); static AttnRes over Attn outputs {a^m}
  - attn_add_mlp_ar      : flipped — additive context stream c = sum(a^m); static AttnRes over {e, u^m}
  - mlp_add_dynq_attn_ar : additive token stream t dynamically queries Attn bank: q = w + P(norm(t))/sqrt(D)
  - attn_add_dynq_mlp_ar : flipped — additive context stream c dynamically queries Token/MLP bank {e, u^m}
  - emb_add_dynq_bank    : protected embedding e outside softmax dynamically queries full computed bank {o^m}
  - delta_ar             : symmetric hybrid control (Delta AttnRes): additive sum(e, o^m) + static AttnRes({e, o^m})
  - soft_token_attn_ar   : token stream t = e + sum(u^m) + sum(tanh(gamma_l) * a^m) + static AttnRes({a^m})
  - dual_ar_split        : two separate static AttnRes banks, one over {e, u^m} and one over {a^m}
  - dual_ar_crossq       : two AttnRes banks; token-bank read r_U dynamically queries Attn bank {a^m}
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


TWO_STREAM_MODES = (
    "mlp_add_attn_ar",
    "attn_add_mlp_ar",
    "mlp_add_dynq_attn_ar",
    "attn_add_dynq_mlp_ar",
    "emb_add_dynq_bank",
    "delta_ar",
    "soft_token_attn_ar",
    "dual_ar_split",
    "dual_ar_crossq",
)


def _rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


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
    """Drop-in replacement for AttnResBackbone implementing asymmetric 2-stream residual modes.

    Exposes `.blocks` (2*n_layer sublayers alternating AttnResAttention, AttnResMLP),
    `.init_weights()`, `.attn_res_params()`, and `.gate_params()` so GPT optimizer/FLOP/param
    accounting works cleanly without any dead/unused parameters.
    """

    def __init__(self, blocks: nn.ModuleList, model_dim: int, mode: str, linear_cls):
        super().__init__()
        assert mode in TWO_STREAM_MODES, f"Unknown two_stream_mode: {mode}"
        assert len(blocks) % 2 == 0 and len(blocks) >= 2
        self.blocks = blocks
        self.model_dim = model_dim
        self.n_layer = len(blocks) // 2
        self.mode = mode
        self.inv_sqrt_d = 1.0 / math.sqrt(model_dim)
        n_reads = len(blocks) + 1  # s = 0..2L-1 before each sublayer, plus s = 2L final readout

        # Determine exact number of >=2-slot bank reads so ZERO parameters ever get dead gradients.
        # Slot counts at read index s (0 = before Attn_0, 1 = before MLP_0, 2 = before Attn_1, ...):
        #   a_bank: len = (s + 1) // 2  -> >= 2 for s >= 3  (count = 2L - 2)
        #   u_bank: len = 1 + s // 2    -> >= 2 for s >= 2  (count = 2L - 1)
        #   o_bank: len = s             -> >= 2 for s >= 2  (count = 2L - 1)
        #   all_bank (with e): len = s+1 -> >= 2 for s >= 1 (count = 2L)
        if mode in ("mlp_add_attn_ar", "mlp_add_dynq_attn_ar", "soft_token_attn_ar"):
            n_q_primary = max(0, n_reads - 3)
            n_q_secondary = 0
        elif mode in ("attn_add_mlp_ar", "attn_add_dynq_mlp_ar", "emb_add_dynq_bank"):
            n_q_primary = max(0, n_reads - 2)
            n_q_secondary = 0
        elif mode == "delta_ar":
            n_q_primary = max(0, n_reads - 1)
            n_q_secondary = 0
        elif mode in ("dual_ar_split", "dual_ar_crossq"):
            # primary = u_bank (s >= 2), secondary = a_bank (s >= 3)
            n_q_primary = max(0, n_reads - 2)
            n_q_secondary = max(0, n_reads - 3)
        else:
            raise ValueError(mode)

        self.pseudo_queries = nn.Parameter(torch.zeros(n_q_primary, model_dim))
        self.pseudo_queries_b = nn.Parameter(torch.zeros(n_q_secondary, model_dim)) if n_q_secondary > 0 else None

        # Dynamic cross-stream query projections P_s (zero-init -> uniform softmax at step 0).
        if mode in ("mlp_add_dynq_attn_ar", "attn_add_dynq_mlp_ar", "emb_add_dynq_bank"):
            self.query_projs = nn.ModuleList([linear_cls(model_dim, model_dim, bias=False) for _ in range(n_q_primary)])
        elif mode == "dual_ar_crossq":
            self.query_projs = nn.ModuleList([linear_cls(model_dim, model_dim, bias=False) for _ in range(n_q_secondary)])
        else:
            self.query_projs = nn.ModuleList()

        # Soft lesser write from Attention into Token stream (tanh(gamma_l), init 0 -> exact mlp_add_attn_ar at init).
        if mode == "soft_token_attn_ar":
            self.attn_write_gates = nn.Parameter(torch.zeros(self.n_layer))
        else:
            self.attn_write_gates = None

    @torch.no_grad()
    def init_weights(self):
        torch.nn.init.zeros_(self.pseudo_queries)
        if self.pseudo_queries_b is not None:
            torch.nn.init.zeros_(self.pseudo_queries_b)
        for proj in self.query_projs:
            torch.nn.init.zeros_(proj.weight)
        if self.attn_write_gates is not None:
            torch.nn.init.zeros_(self.attn_write_gates)

    def attn_res_params(self) -> list[nn.Parameter]:
        ps = [self.pseudo_queries]
        if self.pseudo_queries_b is not None:
            ps.append(self.pseudo_queries_b)
        return ps

    def gate_params(self) -> list[nn.Parameter]:
        return [self.attn_write_gates] if self.attn_write_gates is not None else []

    def non_matrix_params(self) -> list[nn.Parameter]:
        return self.attn_res_params() + self.gate_params()

    def _read(self, mode: str, s: int, e: torch.Tensor, add_stream: torch.Tensor | None,
              u_v: list[torch.Tensor], u_k: list[torch.Tensor],
              a_v: list[torch.Tensor], a_k: list[torch.Tensor],
              o_v: list[torch.Tensor], o_k: list[torch.Tensor]) -> torch.Tensor:
        if mode in ("mlp_add_attn_ar", "soft_token_attn_ar"):
            # add_stream = t = e + sum u^m (+ soft sum a^m); bank = a_v
            if not a_v:
                h = add_stream
            elif len(a_v) == 1:
                h = add_stream + a_v[0]
            else:
                h = add_stream + _ar_read_static(a_v, a_k, self.pseudo_queries[s - 3])
            return _rms_norm(h)

        if mode == "attn_add_mlp_ar":
            # add_stream = c = sum a^m (None before Attn_0); bank = u_v = [e, u^0, ...]
            r_u = u_v[0] if len(u_v) == 1 else _ar_read_static(u_v, u_k, self.pseudo_queries[s - 2])
            h = r_u if add_stream is None else add_stream + r_u
            return _rms_norm(h)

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
                # e is already normed (or norm(e) after smear)
                q = self.pseudo_queries[qi].float() + self.query_projs[qi](_rms_norm(e)).float() * self.inv_sqrt_d
                h = e + _ar_read_dyn(o_v, o_k, q)
            return _rms_norm(h)

        if mode == "delta_ar":
            # add_stream = e + sum o^m; o_v = [e, o^0, ...]
            r = o_v[0] if len(o_v) == 1 else _ar_read_static(o_v, o_k, self.pseudo_queries[s - 1])
            return _rms_norm(add_stream + r)

        if mode == "dual_ar_split":
            r_u = u_v[0] if len(u_v) == 1 else _ar_read_static(u_v, u_k, self.pseudo_queries[s - 2])
            if not a_v:
                h = r_u
            elif len(a_v) == 1:
                h = r_u + a_v[0]
            else:
                h = r_u + _ar_read_static(a_v, a_k, self.pseudo_queries_b[s - 3])
            return _rms_norm(h)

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

        raise ValueError(mode)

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

        if mode in ("mlp_add_attn_ar", "mlp_add_dynq_attn_ar", "soft_token_attn_ar", "delta_ar"):
            add_stream = e
        if mode in ("attn_add_mlp_ar", "attn_add_dynq_mlp_ar", "dual_ar_split", "dual_ar_crossq"):
            u_v.append(e)
            u_k.append(_rms_norm(e))
        if mode == "delta_ar":
            o_v.append(e)
            o_k.append(_rms_norm(e))

        for s, block in enumerate(self.blocks):
            h = self._read(mode, s, e, add_stream, u_v, u_k, a_v, a_k, o_v, o_k)
            y = block(h, *args, **kwargs)
            is_attn = (s % 2 == 0)

            if mode in ("mlp_add_attn_ar", "mlp_add_dynq_attn_ar"):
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
            elif mode in ("attn_add_mlp_ar", "attn_add_dynq_mlp_ar"):
                if is_attn:
                    add_stream = y if add_stream is None else add_stream + y
                else:
                    u_v.append(y)
                    u_k.append(_rms_norm(y))
            elif mode == "emb_add_dynq_bank":
                o_v.append(y)
                o_k.append(_rms_norm(y))
            elif mode == "delta_ar":
                add_stream = add_stream + y
                o_v.append(y)
                o_k.append(_rms_norm(y))
            elif mode in ("dual_ar_split", "dual_ar_crossq"):
                if is_attn:
                    a_v.append(y)
                    a_k.append(_rms_norm(y))
                else:
                    u_v.append(y)
                    u_k.append(_rms_norm(y))

        return self._read(mode, len(self.blocks), e, add_stream, u_v, u_k, a_v, a_k, o_v, o_k)
