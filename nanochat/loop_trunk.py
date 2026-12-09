"""
Clean Looped Attention Residuals (InfiLoop) trunk for paper scaling and ablation studies.

Core mechanism (all modes are exact bit-for-bit R=1 identity with zero overhead):
  1. "infiloop_salpha_rot" (recommended clean default):
     O(1)-memory streaming log-max InfiLoop bank (Jacobi pass-wise update, 1-to-1 per Core sublayer)
     paired with 100% O(C)-equivariant scalar-alpha orthogonal tangent-space cross-pass read:
       h_hat  = RMSNorm(h_self)
       h_orth = h_cross - <h_cross, h_hat>_rms * h_hat
       tok_g  = 2 * sigmoid(<h_hat, w_gate> + b_gate)
       h_out  = RMSNorm(h_hat + tanh(alpha_scalar) * tok_g * h_orth)
  2. "infiloop_rot":
     Same orthogonal tangent-space rotation with per-channel alpha (C,) (ablation vs scalar alpha).
  3. "infiloop_mh":
     Multi-head O(d_h)^H-equivariant streaming bank (H = n_head) + per-head scalar tangent rotation,
     plain uniform beta initialization by default (optional mh_logspace=True for multi-timescale ablation).
  4. Controlled paper ablation modes:
     - "infiloop_gated": additive cross-pass update without tangent projection (radial-drift ablation).
     - "cross_gated":    1-pass-only bank without streaming InfiLoop recurrence.
     - "infiloop_gs":    Gauss-Seidel in-place slot update (vs Jacobi pass-boundary update).

Supports:
  - Prelude-Core-Coda partitioning: Prelude [0, loop_start), Core [loop_start, loop_end), Coda [loop_end, n_layer).
  - 1-step implicit differentiation (`deq_grad > 0`: no-grad on early passes, live grad on terminal `deq_grad` passes).
  - Decay ablations (`decay_type`: "dynamic" | "static" | "none").
"""

import math
from contextlib import nullcontext
import torch
import torch.nn as nn
import torch.nn.functional as F

VALID_LOOP_MODES = (
    "infiloop_salpha_rot",
    "infiloop_rot",
    "infiloop_mh",
    "infiloop_gated",
    "cross_gated",
    "infiloop_gs",
)

VALID_DECAY_TYPES = ("dynamic", "static", "none")

VALID_CROSS_MODES = ("standard", "split_cross", "v_self_only")

SUPPORTED_LOOP_TWO_STREAM_MODES = (
    "attn_res_rd_val",
    "attn_res_rd_qkv",
    "attn_res_rd_val_only_u",
    "dual_ar_split",
    "dual_ar_gated",
    "dual_ar_rd_val",
    "dual_ar_rd_val_gated",
    "dual_ar_rd_qkv",
    "dual_ar_rd_qkv_gated",
    "dual_ar_rd_val_only_u",
    "dual_ar_rd_val_vg_only",
    "dual_ar_rd_qk_gated_v_only_u",
    "dual_ar_rd_val_only_u_ungated",
    "dual_ar_rd_kv_only_u",
)


def _beta_bias_for(target_beta: float) -> float:
    """Exact bias b so exp(-(softplus(b) + 1e-4)) == target_beta."""
    x = -math.log(target_beta) - 1e-4
    assert x > 0.0, f"target_beta={target_beta} too close to 1.0"
    return math.log(math.expm1(x))


@torch.compile(dynamic=True)
def _cross_res_rot_compiled(
    h_self: torch.Tensor,    # (B, T, C)
    bank: torch.Tensor,      # (J, B, T, C) frozen cross-pass bank
    q: torch.Tensor,         # (C,)
    alpha: torch.Tensor,     # (1,) for salpha_rot or (C,) for rot
    w_gate: torch.Tensor,    # (C,)
    b_gate: torch.Tensor,    # (1,)
) -> torch.Tensor:
    """Orthogonal tangent-space cross-pass read on the RMSNorm sphere (exact fixed point h_cross == h_hat)."""
    C = h_self.size(-1)
    k = F.rms_norm(bank.float(), (C,))
    logits = torch.einsum("jbtc,c->jbt", k, q.float())
    w = torch.softmax(logits, dim=0).unsqueeze(-1)
    h_cross = F.rms_norm((w * bank.float()).sum(dim=0), (C,))
    h_hat = F.rms_norm(h_self.float(), (C,))
    proj = (h_cross * h_hat).mean(dim=-1, keepdim=True)
    h_orth = h_cross - proj * h_hat
    tok_g = 2.0 * torch.sigmoid((h_hat * w_gate.float().view(1, 1, C)).sum(dim=-1, keepdim=True) + b_gate.float())
    gate = torch.tanh(alpha.float()).view(1, 1, -1) * tok_g
    return F.rms_norm(h_hat + gate * h_orth, (C,)).to(h_self.dtype)


@torch.compile(dynamic=True)
def _cross_res_split_rot_compiled(
    h_self: torch.Tensor,    # (B, T, C)
    bank_u: torch.Tensor,    # (n_core, B, T, C) frozen cross-pass MLP/token bank
    bank_a: torch.Tensor,    # (n_core, B, T, C) frozen cross-pass Attention scratchpad bank
    q_u: torch.Tensor,       # (C,)
    alpha_u: torch.Tensor,   # (1,) or (C,)
    wg_u: torch.Tensor,      # (C,)
    bg_u: torch.Tensor,      # (1,)
    q_a: torch.Tensor,       # (C,)
    alpha_a: torch.Tensor,   # (1,) or (C,)
    wg_a: torch.Tensor,      # (C,)
    bg_a: torch.Tensor,      # (1,)
) -> torch.Tensor:
    """Split orthogonal tangent-space cross-pass read over typed {H_u (MLP), H_a (Attn)} banks."""
    C = h_self.size(-1)
    h_hat = F.rms_norm(h_self.float(), (C,))

    ku = F.rms_norm(bank_u.float(), (C,))
    wu = torch.softmax(torch.einsum("jbtc,c->jbt", ku, q_u.float()), dim=0).unsqueeze(-1)
    h_u = F.rms_norm((wu * bank_u.float()).sum(dim=0), (C,))
    h_u_orth = h_u - (h_u * h_hat).mean(dim=-1, keepdim=True) * h_hat
    gu = torch.tanh(alpha_u.float()).view(1, 1, -1) * (
        2.0 * torch.sigmoid((h_hat * wg_u.float().view(1, 1, C)).sum(dim=-1, keepdim=True) + bg_u.float())
    )

    ka = F.rms_norm(bank_a.float(), (C,))
    wa = torch.softmax(torch.einsum("jbtc,c->jbt", ka, q_a.float()), dim=0).unsqueeze(-1)
    h_a = F.rms_norm((wa * bank_a.float()).sum(dim=0), (C,))
    h_a_orth = h_a - (h_a * h_hat).mean(dim=-1, keepdim=True) * h_hat
    ga = torch.tanh(alpha_a.float()).view(1, 1, -1) * (
        2.0 * torch.sigmoid((h_hat * wg_a.float().view(1, 1, C)).sum(dim=-1, keepdim=True) + bg_a.float())
    )

    return F.rms_norm(h_hat + gu * h_u_orth + ga * h_a_orth, (C,)).to(h_self.dtype)


@torch.compile(dynamic=True)
def _cross_res_gated_compiled(
    h_self: torch.Tensor,    # (B, T, C)
    bank: torch.Tensor,      # (J, B, T, C)
    q: torch.Tensor,         # (C,)
    alpha: torch.Tensor,     # (C,)
    w_gate: torch.Tensor,    # (C,)
    b_gate: torch.Tensor,    # (1,)
) -> torch.Tensor:
    """Additive token-gated cross-pass read (without tangent projection; radial-drift ablation)."""
    C = h_self.size(-1)
    k = F.rms_norm(bank.float(), (C,))
    logits = torch.einsum("jbtc,c->jbt", k, q.float())
    w = torch.softmax(logits, dim=0).unsqueeze(-1)
    h_cross = F.rms_norm((w * bank.float()).sum(dim=0), (C,))
    h_hat = F.rms_norm(h_self.float(), (C,))
    tok_g = 2.0 * torch.sigmoid((h_hat * w_gate.float().view(1, 1, C)).sum(dim=-1, keepdim=True) + b_gate.float())
    gate = torch.tanh(alpha.float()).view(1, 1, -1) * tok_g
    return F.rms_norm(h_hat + gate * h_cross, (C,)).to(h_self.dtype)


@torch.compile(dynamic=True)
def _cross_res_mh_rot_compiled(
    h_self: torch.Tensor,    # (B, T, C)
    bank: torch.Tensor,      # (J, B, T, C)
    q: torch.Tensor,         # (H, hd)
    alpha: torch.Tensor,     # (H,) scalar per head
    w_gate: torch.Tensor,    # (H, hd)
    b_gate: torch.Tensor,    # (H,)
) -> torch.Tensor:
    """Multi-head O(d_h)^H-equivariant orthogonal tangent-space cross-pass read."""
    B, T, C = h_self.shape
    H, hd = q.shape
    J = bank.size(0)
    b32 = bank.float().view(J, B, T, H, hd)
    k = F.rms_norm(b32, (hd,))
    logits = (k * q.float().view(1, 1, 1, H, hd)).sum(dim=-1)
    w = torch.softmax(logits, dim=0).unsqueeze(-1)
    h_cross = F.rms_norm((w * b32).sum(dim=0), (hd,))
    h_s = F.rms_norm(h_self.float(), (C,)).view(B, T, H, hd)
    h_hat = F.rms_norm(h_s, (hd,))
    proj = (h_cross * h_hat).mean(dim=-1, keepdim=True)
    h_orth = h_cross - proj * h_hat
    tok_g = 2.0 * torch.sigmoid(
        (h_hat * w_gate.float().view(1, 1, H, hd)).sum(dim=-1, keepdim=True) + b_gate.float().view(1, 1, H, 1)
    )
    gate = torch.tanh(alpha.float()).view(1, 1, H, 1) * tok_g
    return F.rms_norm((h_s + gate * h_orth).view(B, T, C), (C,)).to(h_self.dtype)


@torch.compile(dynamic=True)
def _infiloop_step_compiled(
    z_t: torch.Tensor,       # (J, B, T, C)
    m_prev: torch.Tensor,    # (J, B, T) fp32
    d_prev: torch.Tensor,    # (J, B, T) fp32
    n_prev: torch.Tensor,    # (J, B, T, C) fp32
    h_prev: torch.Tensor,    # (J, B, T, C) bf16
    q: torch.Tensor,         # (J, C)
    w_z: torch.Tensor,       # (J, C)
    w_h: torch.Tensor,       # (J, C)
    b_beta: torch.Tensor,    # (J,)
    decay_mode: int = 0,     # 0=dynamic, 1=static, 2=none (beta=1)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Overflow-proof O(1)-memory streaming log-sum-exp InfiLoop update per Core sublayer slot."""
    J, B, T, C = z_t.shape
    z32 = z_t.float()
    z_norm = F.rms_norm(z32, (C,))
    s_t = (z_norm * q.float().view(J, 1, 1, C)).sum(dim=-1)
    if decay_mode == 2:
        log_beta = torch.zeros_like(s_t)
    elif decay_mode == 1:
        log_beta = -(F.softplus(b_beta.float().view(J, 1, 1).expand(J, B, T)) + 1e-4)
    else:
        h_norm = F.rms_norm(h_prev.float(), (C,))
        decay_arg = (
            (z_norm * w_z.float().view(J, 1, 1, C)).sum(dim=-1)
            + (h_norm * w_h.float().view(J, 1, 1, C)).sum(dim=-1)
            + b_beta.float().view(J, 1, 1)
        )
        log_beta = -(F.softplus(decay_arg) + 1e-4)
    m_dec = m_prev + log_beta
    m_new = torch.maximum(m_dec, s_t)
    w_old = torch.exp(m_dec - m_new)
    w_new = torch.exp(s_t - m_new)
    d_new = w_old * d_prev + w_new
    n_new = w_old.unsqueeze(-1) * n_prev + w_new.unsqueeze(-1) * z32
    h_new = (n_new / d_new.unsqueeze(-1)).to(z_t.dtype)
    return m_new, d_new, n_new, h_new, log_beta


@torch.compile(dynamic=True)
def _infiloop_mh_step_compiled(
    z_t: torch.Tensor,       # (J, B, T, C)
    m_prev: torch.Tensor,    # (J, B, T, H) fp32
    d_prev: torch.Tensor,    # (J, B, T, H) fp32
    n_prev: torch.Tensor,    # (J, B, T, H, hd) fp32
    h_prev: torch.Tensor,    # (J, B, T, C) bf16
    q: torch.Tensor,         # (J, H, hd)
    w_z: torch.Tensor,       # (J, H, hd)
    w_h: torch.Tensor,       # (J, H, hd)
    b_beta: torch.Tensor,    # (J, H)
    decay_mode: int = 0,     # 0=dynamic, 1=static, 2=none (beta=1)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Multi-head O(d_h)^H-equivariant streaming log-sum-exp InfiLoop update."""
    J, B, T, C = z_t.shape
    H, hd = q.shape[1], q.shape[2]
    z32 = z_t.float().view(J, B, T, H, hd)
    z_norm = F.rms_norm(z32, (hd,))
    s_t = (z_norm * q.float().view(J, 1, 1, H, hd)).sum(dim=-1)
    if decay_mode == 2:
        log_beta = torch.zeros_like(s_t)
    elif decay_mode == 1:
        log_beta = -(F.softplus(b_beta.float().view(J, 1, 1, H).expand(J, B, T, H)) + 1e-4)
    else:
        h_norm = F.rms_norm(h_prev.float().view(J, B, T, H, hd), (hd,))
        decay_arg = (
            (z_norm * w_z.float().view(J, 1, 1, H, hd)).sum(dim=-1)
            + (h_norm * w_h.float().view(J, 1, 1, H, hd)).sum(dim=-1)
            + b_beta.float().view(J, 1, 1, H)
        )
        log_beta = -(F.softplus(decay_arg) + 1e-4)
    m_dec = m_prev + log_beta
    m_new = torch.maximum(m_dec, s_t)
    w_old = torch.exp(m_dec - m_new)
    w_new = torch.exp(s_t - m_new)
    d_new = w_old * d_prev + w_new
    n_new = w_old.unsqueeze(-1) * n_prev + w_new.unsqueeze(-1) * z32
    h_new = (n_new / d_new.unsqueeze(-1)).view(J, B, T, C).to(z_t.dtype)
    return m_new, d_new, n_new, h_new, log_beta


class LoopedAttnResTrunk(nn.Module):
    """Test-time-scalable Looped Attention Residuals controller for AttnResBackbone."""

    def __init__(self, config):
        super().__init__()
        assert config.loop_mode in VALID_LOOP_MODES, f"Unknown loop_mode={config.loop_mode!r}; valid: {VALID_LOOP_MODES}"
        assert config.loop_decay_type in VALID_DECAY_TYPES, f"Unknown loop_decay_type={config.loop_decay_type!r}"
        assert 0 <= config.loop_start < config.loop_end <= config.n_layer, (
            f"Invalid loop range [{config.loop_start}, {config.loop_end}) for n_layer={config.n_layer}"
        )
        self.mode = config.loop_mode
        self.decay_type = config.loop_decay_type
        self._decay_code = {"dynamic": 0, "static": 1, "none": 2}[self.decay_type]
        self.loop_start = config.loop_start
        self.loop_end = config.loop_end
        self.n_layer = config.n_layer
        self.n_embd = config.n_embd
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.beta_init = config.loop_beta_init
        self.mh_logspace = getattr(config, "loop_mh_logspace", False)
        self.two_stream_mode = getattr(config, "two_stream_mode", "")
        self.cross_mode = getattr(config, "loop_cross_mode", "standard")
        assert self.cross_mode in VALID_CROSS_MODES, f"Unknown loop_cross_mode={self.cross_mode!r}; valid: {VALID_CROSS_MODES}"

        self._is_mh = self.mode == "infiloop_mh"
        self._is_infiloop = self.mode != "cross_gated"
        self._is_rot = self.mode in ("infiloop_salpha_rot", "infiloop_rot", "infiloop_mh")
        self._is_gs = self.mode == "infiloop_gs"
        self._beta_bias_init = _beta_bias_for(self.beta_init)

        self._is_two_stream = bool(self.two_stream_mode)
        self._is_split_cross = self._is_two_stream and (self.cross_mode == "split_cross")
        self._ts_is_rd_val = False
        self._ts_is_rd_key = False
        self._ts_v_only_u = False
        self._ts_k_only_u = False
        self._ts_v_has_cross = False
        if self._is_two_stream:
            assert self.two_stream_mode in SUPPORTED_LOOP_TWO_STREAM_MODES, (
                f"two_stream_mode={self.two_stream_mode!r} not supported with loop_mode; supported: {SUPPORTED_LOOP_TWO_STREAM_MODES}"
            )
            assert self.mode in ("infiloop_salpha_rot", "infiloop_rot"), (
                f"Looped two-stream currently supports infiloop_salpha_rot / infiloop_rot (got {self.mode!r})"
            )
            self._ts_is_rd_val = self.two_stream_mode not in ("dual_ar_split", "dual_ar_gated")
            self._ts_is_rd_key = self.two_stream_mode in (
                "attn_res_rd_qkv", "dual_ar_rd_qkv", "dual_ar_rd_qkv_gated",
                "dual_ar_rd_qk_gated_v_only_u", "dual_ar_rd_kv_only_u",
            )
            self._ts_v_only_u = self.two_stream_mode in (
                "attn_res_rd_val_only_u", "dual_ar_rd_val_only_u",
                "dual_ar_rd_qk_gated_v_only_u", "dual_ar_rd_val_only_u_ungated", "dual_ar_rd_kv_only_u",
            )
            self._ts_k_only_u = self.two_stream_mode == "dual_ar_rd_kv_only_u"
            self._ts_v_has_cross = self._ts_is_rd_val and (self.cross_mode != "v_self_only")

        n_reads = 2 * (config.n_layer - config.loop_start) + 1  # Core sublayers + Coda sublayers + final readout
        n_attn_reads = config.n_layer - config.loop_start       # Core + Coda attention layers
        j_slots = 2 * (config.loop_end - config.loop_start)     # One streaming slot per Core sublayer

        if self._is_mh:
            H, hd = self.n_head, self.head_dim
            self.cross_q = nn.Parameter(torch.zeros(n_reads, H, hd))
            self.cross_alpha = nn.Parameter(torch.zeros(n_reads, H))
            self.cross_gate_w = nn.Parameter(torch.zeros(n_reads, H, hd))
            self.cross_gate_b = nn.Parameter(torch.zeros(n_reads, H))
            self.infi_q = nn.Parameter(torch.zeros(j_slots, H, hd))
            if self.decay_type != "none":
                self.infi_b_beta = nn.Parameter(torch.full((j_slots, H), self._beta_bias_init))
            if self.decay_type == "dynamic":
                self.infi_w_z = nn.Parameter(torch.zeros(j_slots, H, hd))
                self.infi_w_h = nn.Parameter(torch.zeros(j_slots, H, hd))
        else:
            alpha_dim = 1 if self.mode == "infiloop_salpha_rot" else config.n_embd
            self.cross_q = nn.Parameter(torch.zeros(n_reads, config.n_embd))
            self.cross_alpha = nn.Parameter(torch.zeros(n_reads, alpha_dim))
            self.cross_gate_w = nn.Parameter(torch.zeros(n_reads, config.n_embd))
            self.cross_gate_b = nn.Parameter(torch.zeros(n_reads, 1))
            if self._is_split_cross:
                # Secondary cross-pass rotation over H_a (Attention scratchpad slots) while primary reads H_u (MLP slots)
                self.cross_q_a = nn.Parameter(torch.zeros(n_reads, config.n_embd))
                self.cross_alpha_a = nn.Parameter(torch.zeros(n_reads, alpha_dim))
                self.cross_gate_w_a = nn.Parameter(torch.zeros(n_reads, config.n_embd))
                self.cross_gate_b_a = nn.Parameter(torch.zeros(n_reads, 1))
            if self._ts_is_rd_key:
                self.cross_k_q = nn.Parameter(torch.zeros(n_attn_reads, config.n_embd))
                self.cross_k_alpha = nn.Parameter(torch.zeros(n_attn_reads, alpha_dim))
                self.cross_k_gate_w = nn.Parameter(torch.zeros(n_attn_reads, config.n_embd))
                self.cross_k_gate_b = nn.Parameter(torch.zeros(n_attn_reads, 1))
                if self._is_split_cross and not self._ts_k_only_u:
                    self.cross_k_q_a = nn.Parameter(torch.zeros(n_attn_reads, config.n_embd))
                    self.cross_k_alpha_a = nn.Parameter(torch.zeros(n_attn_reads, alpha_dim))
                    self.cross_k_gate_w_a = nn.Parameter(torch.zeros(n_attn_reads, config.n_embd))
                    self.cross_k_gate_b_a = nn.Parameter(torch.zeros(n_attn_reads, 1))
            if self._ts_v_has_cross:
                self.cross_v_q = nn.Parameter(torch.zeros(n_attn_reads, config.n_embd))
                self.cross_v_alpha = nn.Parameter(torch.zeros(n_attn_reads, alpha_dim))
                self.cross_v_gate_w = nn.Parameter(torch.zeros(n_attn_reads, config.n_embd))
                self.cross_v_gate_b = nn.Parameter(torch.zeros(n_attn_reads, 1))
                if self._is_split_cross and not self._ts_v_only_u:
                    self.cross_v_q_a = nn.Parameter(torch.zeros(n_attn_reads, config.n_embd))
                    self.cross_v_alpha_a = nn.Parameter(torch.zeros(n_attn_reads, alpha_dim))
                    self.cross_v_gate_w_a = nn.Parameter(torch.zeros(n_attn_reads, config.n_embd))
                    self.cross_v_gate_b_a = nn.Parameter(torch.zeros(n_attn_reads, 1))
            if self._is_infiloop:
                self.infi_q = nn.Parameter(torch.zeros(j_slots, config.n_embd))
                if self.decay_type != "none":
                    self.infi_b_beta = nn.Parameter(torch.full((j_slots,), self._beta_bias_init))
                if self.decay_type == "dynamic":
                    self.infi_w_z = nn.Parameter(torch.zeros(j_slots, config.n_embd))
                    self.infi_w_h = nn.Parameter(torch.zeros(j_slots, config.n_embd))

        object.__setattr__(self, "_compiled_blocks", None)
        object.__setattr__(self, "_compiled_shape", None)
        object.__setattr__(self, "_last_beta_stats", None)
        object.__setattr__(self, "_last_mh_beta_stats", None)

    @torch.no_grad()
    def init_weights(self):
        nn.init.zeros_(self.cross_q)
        nn.init.zeros_(self.cross_alpha)
        s = (self.head_dim if self._is_mh else self.n_embd) ** -0.5
        nn.init.uniform_(self.cross_gate_w, -s, s)
        nn.init.zeros_(self.cross_gate_b)
        if self._is_split_cross:
            nn.init.zeros_(self.cross_q_a)
            nn.init.zeros_(self.cross_alpha_a)
            nn.init.uniform_(self.cross_gate_w_a, -s, s)
            nn.init.zeros_(self.cross_gate_b_a)
        if self._ts_is_rd_key:
            nn.init.zeros_(self.cross_k_q)
            nn.init.zeros_(self.cross_k_alpha)
            nn.init.uniform_(self.cross_k_gate_w, -s, s)
            nn.init.zeros_(self.cross_k_gate_b)
            if self._is_split_cross and not self._ts_k_only_u:
                nn.init.zeros_(self.cross_k_q_a)
                nn.init.zeros_(self.cross_k_alpha_a)
                nn.init.uniform_(self.cross_k_gate_w_a, -s, s)
                nn.init.zeros_(self.cross_k_gate_b_a)
        if self._ts_v_has_cross:
            nn.init.zeros_(self.cross_v_q)
            nn.init.zeros_(self.cross_v_alpha)
            nn.init.uniform_(self.cross_v_gate_w, -s, s)
            nn.init.zeros_(self.cross_v_gate_b)
            if self._is_split_cross and not self._ts_v_only_u:
                nn.init.zeros_(self.cross_v_q_a)
                nn.init.zeros_(self.cross_v_alpha_a)
                nn.init.uniform_(self.cross_v_gate_w_a, -s, s)
                nn.init.zeros_(self.cross_v_gate_b_a)
        if self._is_infiloop:
            nn.init.zeros_(self.infi_q)
            if self.decay_type != "none":
                if self._is_mh and self.mh_logspace:
                    H = self.n_head
                    betas = [0.30] if H == 1 else [0.30 * ((0.96 / 0.30) ** (h / (H - 1))) for h in range(H)]
                    for h, b_tgt in enumerate(betas):
                        self.infi_b_beta[:, h].fill_(_beta_bias_for(b_tgt))
                else:
                    nn.init.constant_(self.infi_b_beta, self._beta_bias_init)
            if self.decay_type == "dynamic":
                nn.init.zeros_(self.infi_w_z)
                nn.init.zeros_(self.infi_w_h)

    def compile_blocks(self, h_backbone):
        """Compile individual AttnRes blocks once for fast looped forward/backward."""
        object.__setattr__(self, "_compiled_blocks", [torch.compile(blk, dynamic=False) for blk in h_backbone.blocks])
        object.__setattr__(self, "_compiled_shape", None)

    @torch.compiler.disable
    def _mix_cross(self, read_idx: int, h_self: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
        rel = read_idx - 2 * self.loop_start
        if self._is_split_cross:
            bank_a, bank_u = bank[0::2], bank[1::2]
            args = (
                h_self, bank_u, bank_a,
                self.cross_q[rel], self.cross_alpha[rel], self.cross_gate_w[rel], self.cross_gate_b[rel],
                self.cross_q_a[rel], self.cross_alpha_a[rel], self.cross_gate_w_a[rel], self.cross_gate_b_a[rel],
            )
            if torch.is_grad_enabled():
                return torch.utils.checkpoint.checkpoint(_cross_res_split_rot_compiled, *args, use_reentrant=False)
            return _cross_res_split_rot_compiled(*args)
        q, alpha, wg, bg = self.cross_q[rel], self.cross_alpha[rel], self.cross_gate_w[rel], self.cross_gate_b[rel]
        if self._is_mh:
            fn = _cross_res_mh_rot_compiled
        elif self._is_rot:
            fn = _cross_res_rot_compiled
        else:
            fn = _cross_res_gated_compiled
        if torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(fn, h_self, bank, q, alpha, wg, bg, use_reentrant=False)
        return fn(h_self, bank, q, alpha, wg, bg)

    @torch.compiler.disable
    def _mix_cross_k(self, layer_idx: int, h_self: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
        rel = layer_idx - self.loop_start
        if self._ts_k_only_u:
            bank_use = bank[1::2]
            args = (h_self, bank_use, self.cross_k_q[rel], self.cross_k_alpha[rel], self.cross_k_gate_w[rel], self.cross_k_gate_b[rel])
            if torch.is_grad_enabled():
                return torch.utils.checkpoint.checkpoint(_cross_res_rot_compiled, *args, use_reentrant=False)
            return _cross_res_rot_compiled(*args)
        if self._is_split_cross:
            bank_a, bank_u = bank[0::2], bank[1::2]
            args = (
                h_self, bank_u, bank_a,
                self.cross_k_q[rel], self.cross_k_alpha[rel], self.cross_k_gate_w[rel], self.cross_k_gate_b[rel],
                self.cross_k_q_a[rel], self.cross_k_alpha_a[rel], self.cross_k_gate_w_a[rel], self.cross_k_gate_b_a[rel],
            )
            if torch.is_grad_enabled():
                return torch.utils.checkpoint.checkpoint(_cross_res_split_rot_compiled, *args, use_reentrant=False)
            return _cross_res_split_rot_compiled(*args)
        args = (h_self, bank, self.cross_k_q[rel], self.cross_k_alpha[rel], self.cross_k_gate_w[rel], self.cross_k_gate_b[rel])
        if torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(_cross_res_rot_compiled, *args, use_reentrant=False)
        return _cross_res_rot_compiled(*args)

    @torch.compiler.disable
    def _mix_cross_v(self, layer_idx: int, h_self: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
        rel = layer_idx - self.loop_start
        if self._ts_v_only_u:
            bank_u = bank[1::2]
            args = (h_self, bank_u, self.cross_v_q[rel], self.cross_v_alpha[rel], self.cross_v_gate_w[rel], self.cross_v_gate_b[rel])
            if torch.is_grad_enabled():
                return torch.utils.checkpoint.checkpoint(_cross_res_rot_compiled, *args, use_reentrant=False)
            return _cross_res_rot_compiled(*args)
        if self._is_split_cross:
            bank_a, bank_u = bank[0::2], bank[1::2]
            args = (
                h_self, bank_u, bank_a,
                self.cross_v_q[rel], self.cross_v_alpha[rel], self.cross_v_gate_w[rel], self.cross_v_gate_b[rel],
                self.cross_v_q_a[rel], self.cross_v_alpha_a[rel], self.cross_v_gate_w_a[rel], self.cross_v_gate_b_a[rel],
            )
            if torch.is_grad_enabled():
                return torch.utils.checkpoint.checkpoint(_cross_res_split_rot_compiled, *args, use_reentrant=False)
            return _cross_res_split_rot_compiled(*args)
        args = (h_self, bank, self.cross_v_q[rel], self.cross_v_alpha[rel], self.cross_v_gate_w[rel], self.cross_v_gate_b[rel])
        if torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(_cross_res_rot_compiled, *args, use_reentrant=False)
        return _cross_res_rot_compiled(*args)

    @torch.compiler.disable
    def _infiloop_init(self, z0: torch.Tensor):
        J, B, T, C = z0.shape
        if self._is_mh:
            z32 = z0.float().view(J, B, T, self.n_head, self.head_dim)
            s0 = (F.rms_norm(z32, (self.head_dim,)) * self.infi_q.float().view(J, 1, 1, self.n_head, self.head_dim)).sum(dim=-1)
            return s0, torch.ones_like(s0), z32, z0
        z32 = z0.float()
        s0 = (F.rms_norm(z32, (C,)) * self.infi_q.float().view(J, 1, 1, C)).sum(dim=-1)
        return s0, torch.ones_like(s0), z32, z0

    @torch.compiler.disable
    def _infiloop_update(self, z_t, m_prev, d_prev, n_prev, h_prev):
        fn = _infiloop_mh_step_compiled if self._is_mh else _infiloop_step_compiled
        wz = self.infi_w_z if self.decay_type == "dynamic" else self.infi_q
        wh = self.infi_w_h if self.decay_type == "dynamic" else self.infi_q
        bb = self.infi_b_beta if self.decay_type != "none" else self.infi_q[..., 0]
        if torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(
                fn, z_t, m_prev, d_prev, n_prev, h_prev, self.infi_q, wz, wh, bb, self._decay_code, use_reentrant=False
            )
        return fn(z_t, m_prev, d_prev, n_prev, h_prev, self.infi_q, wz, wh, bb, self._decay_code)

    @torch.compiler.disable
    def _infiloop_update_slot(self, m: int, y, m_prev, d_prev, n_prev, h_prev):
        """Single-slot update for Gauss-Seidel ablation."""
        wz = self.infi_w_z[m:m + 1] if self.decay_type == "dynamic" else self.infi_q[m:m + 1]
        wh = self.infi_w_h[m:m + 1] if self.decay_type == "dynamic" else self.infi_q[m:m + 1]
        bb = self.infi_b_beta[m:m + 1] if self.decay_type != "none" else self.infi_q[m:m + 1, 0]
        args = (
            y.unsqueeze(0), m_prev.unsqueeze(0), d_prev.unsqueeze(0), n_prev.unsqueeze(0), h_prev.unsqueeze(0),
            self.infi_q[m:m + 1], wz, wh, bb, self._decay_code,
        )
        out = torch.utils.checkpoint.checkpoint(_infiloop_step_compiled, *args, use_reentrant=False) if torch.is_grad_enabled() else _infiloop_step_compiled(*args)
        return tuple(t.squeeze(0) for t in out)

    def _run_coda(self, stream, blocks, e2: int, nb: int, ves, cos_sin, cross_bank):
        for j in range(e2, nb):
            inp = stream.read()
            if cross_bank is not None:
                inp = self._mix_cross(j, inp, cross_bank)
            stream.add(blocks[j](inp, ves, cos_sin, None))
        h_out = stream.read()
        if cross_bank is not None:
            h_out = self._mix_cross(nb, h_out, cross_bank)
        return h_out

    def _forward_two_stream(self, h_backbone, x, ves, cos_sin, kv_cache=None, passes: int = 1, deq_grad: int = 0):
        """Looped InfiLoop + Asymmetric Two-Stream Residuals (bit-for-bit TwoStreamBackbone when passes == 1)."""
        from nanochat.two_stream import _rms_norm

        raw_blocks = h_backbone.blocks
        cur_shape = (x.shape[0], x.shape[1])
        if self.training and self._compiled_blocks is not None and self._compiled_shape is None:
            object.__setattr__(self, "_compiled_shape", cur_shape)
        use_compiled = (self._compiled_blocks is not None) and (self.training or cur_shape == self._compiled_shape)
        blocks = self._compiled_blocks if use_compiled else raw_blocks
        nb = len(blocks)
        s2, e2 = 2 * self.loop_start, 2 * self.loop_end
        mode = h_backbone.mode
        is_single_o = mode in ("attn_res_rd_val", "attn_res_rd_qkv", "attn_res_rd_val_only_u")
        is_rd_val = self._ts_is_rd_val
        is_rd_key = self._ts_is_rd_key
        e = x

        def _append_out(j: int, y: torch.Tensor, u_v, u_k, a_v, a_k, o_v, o_k):
            if is_single_o:
                o_v.append(y)
                o_k.append(_rms_norm(y))
            elif j % 2 == 0:
                a_v.append(y)
                a_k.append(_rms_norm(y))
            else:
                u_v.append(y)
                u_k.append(_rms_norm(y))

        def _run_sublayer(j: int, u_v, u_k, a_v, a_k, o_v, o_k, cross_bank, kv_c):
            h_self = h_backbone._read(mode, j, e, None, u_v, u_k, a_v, a_k, o_v, o_k)
            h = self._mix_cross(j, h_self, cross_bank) if cross_bank is not None else h_self
            if (j % 2 == 0) and (is_rd_val or is_rd_key):
                layer_idx = j // 2
                h_k = h_backbone._read_key(mode, layer_idx, u_v, u_k, a_v, a_k, o_v, o_k) if is_rd_key else None
                h_v = h_backbone._read_val(mode, layer_idx, u_v, u_k, a_v, a_k, o_v, o_k) if is_rd_val else None
                if cross_bank is not None:
                    if is_rd_key:
                        h_k = self._mix_cross_k(layer_idx, h_k if h_k is not None else h_self, cross_bank)
                    if self._ts_v_has_cross:
                        h_v = self._mix_cross_v(layer_idx, h_v if h_v is not None else h_self, cross_bank)
                y = blocks[j](h, ves, cos_sin, kv_c, x_k=h_k, x_v=h_v)
            else:
                y = blocks[j](h, ves, cos_sin, kv_c)
            _append_out(j, y, u_v, u_k, a_v, a_k, o_v, o_k)
            return y

        # Fast path: R=1 is bit-for-bit identical to non-looped TwoStreamBackbone
        u_v: list[torch.Tensor] = []
        u_k: list[torch.Tensor] = []
        a_v: list[torch.Tensor] = []
        a_k: list[torch.Tensor] = []
        o_v: list[torch.Tensor] = []
        o_k: list[torch.Tensor] = []
        if is_single_o:
            o_v.append(e)
            o_k.append(_rms_norm(e))
        else:
            u_v.append(e)
            u_k.append(_rms_norm(e))

        if passes == 1:
            for j in range(nb):
                _run_sublayer(j, u_v, u_k, a_v, a_k, o_v, o_k, None, kv_cache)
            return h_backbone._read(mode, nb, e, None, u_v, u_k, a_v, a_k, o_v, o_k)

        assert kv_cache is None, "Multi-pass KV-cache inference uses terminal-pass caching."

        # Run Prelude [0, s2) once with full gradients (shared undecayed anchor across all passes)
        for j in range(s2):
            _run_sublayer(j, u_v, u_k, a_v, a_k, o_v, o_k, None, None)
        u_pre_v, u_pre_k = list(u_v), list(u_k)
        a_pre_v, a_pre_k = list(a_v), list(a_k)
        o_pre_v, o_pre_k = list(o_v), list(o_k)

        first_grad_pass = 0 if (not self.training or deq_grad <= 0) else max(0, passes - deq_grad)
        beta_log = [] if (self._is_infiloop and not self.training) else None

        bank = m_st = d_st = n_st = h_cons = None
        for p in range(passes):
            last = (p == passes - 1)
            grad_on = (not self.training) or (p >= first_grad_pass)
            core_outs = []
            ctx = nullcontext() if grad_on else torch.no_grad()
            with ctx:
                u_v, u_k = list(u_pre_v), list(u_pre_k)
                a_v, a_k = list(a_pre_v), list(a_pre_k)
                o_v, o_k = list(o_pre_v), list(o_pre_k)
                cross_in = bank if p > 0 else None
                for j in range(s2, e2):
                    y = _run_sublayer(j, u_v, u_k, a_v, a_k, o_v, o_k, cross_in, None)
                    core_outs.append(y)

                z_p = torch.stack(core_outs, dim=0)
                if p == 0:
                    m_st, d_st, n_st, h_cons = self._infiloop_init(z_p)
                else:
                    m_st, d_st, n_st, h_cons, log_b = self._infiloop_update(z_p, m_st, d_st, n_st, h_cons)
                    if beta_log is not None:
                        bv = torch.exp(log_b.detach())
                        beta_log.append((p, bv.mean().item(), bv.std().item(), bv.min().item(), bv.max().item()))
                bank = h_cons

            if last:
                object.__setattr__(self, "_last_beta_stats", beta_log)
                for j in range(e2, nb):
                    _run_sublayer(j, u_v, u_k, a_v, a_k, o_v, o_k, bank, None)
                h_out = h_backbone._read(mode, nb, e, None, u_v, u_k, a_v, a_k, o_v, o_k)
                return self._mix_cross(nb, h_out, bank)

            if self.training and deq_grad > 0 and p < passes - deq_grad:
                bank = bank.detach()
                m_st, d_st, n_st, h_cons = m_st.detach(), d_st.detach(), n_st.detach(), h_cons.detach()

    @torch.compiler.disable
    def forward(self, h_backbone, x, ves, cos_sin, kv_cache=None, passes: int = 1, deq_grad: int = 0):
        """Run looped AttnRes trunk for `passes` Core iterations (bit-for-bit standard AttnRes when passes == 1)."""
        if self._is_two_stream:
            return self._forward_two_stream(h_backbone, x, ves, cos_sin, kv_cache=kv_cache, passes=passes, deq_grad=deq_grad)
        from nanochat.attn_res import _Stream

        raw_blocks = h_backbone.blocks
        cur_shape = (x.shape[0], x.shape[1])
        if self.training and self._compiled_blocks is not None and self._compiled_shape is None:
            object.__setattr__(self, "_compiled_shape", cur_shape)
        use_compiled = (self._compiled_blocks is not None) and (self.training or cur_shape == self._compiled_shape)
        blocks = self._compiled_blocks if use_compiled else raw_blocks
        nb = len(blocks)
        s2, e2 = 2 * self.loop_start, 2 * self.loop_end
        U = F.pad(h_backbone.pseudo_queries.float(), (0, 0, 1, 0))

        # Fast path: R=1 is bit-for-bit identical to unmodified AttnResBackbone
        if passes == 1:
            stream = _Stream(x, U, h_backbone.starts, h_backbone.norm_input, h_backbone.norm_keys, h_backbone.norm_output)
            for j in range(nb):
                stream.add(blocks[j](stream.read(), ves, cos_sin, kv_cache))
            return stream.read()

        assert kv_cache is None, "Multi-pass KV-cache inference uses eval_shared_kv_ar.py (terminal-pass O(L) caching)."

        # Run Prelude once with full gradients (shared undecayed anchor across all passes)
        stream_pre = _Stream(x, U[:s2 + 1], h_backbone.starts[:s2], h_backbone.norm_input, h_backbone.norm_keys, h_backbone.norm_output)
        prelude = []
        for j in range(s2):
            y = blocks[j](stream_pre.read(), ves, cos_sin, None)
            stream_pre.add(y)
            prelude.append(y)

        first_grad_pass = 0 if (not self.training or deq_grad <= 0) else max(0, passes - deq_grad)
        beta_log = [] if (self._is_infiloop and not self.training) else None
        mh_beta_log = [] if (self._is_mh and not self.training) else None

        def _new_pass_stream(n_end: int):
            st = _Stream(x, U[:n_end + 1], h_backbone.starts[:n_end], h_backbone.norm_input, h_backbone.norm_keys, h_backbone.norm_output)
            for j in range(s2):
                st.read()
                st.add(prelude[j])
            return st

        # Gauss-Seidel ablation path (in-place immediate slot update)
        if self._is_gs:
            m_slots = d_slots = n_slots = h_slots = None
            for p in range(passes):
                last = (p == passes - 1)
                grad_on = (not self.training) or (p >= first_grad_pass)
                ctx = nullcontext() if grad_on else torch.no_grad()
                with ctx:
                    stream = _new_pass_stream(nb if last else e2)
                    if p == 0:
                        core_outs = []
                        for j in range(s2, e2):
                            y = blocks[j](stream.read(), ves, cos_sin, None)
                            stream.add(y)
                            core_outs.append(y)
                        m0, d0, n0, h0 = self._infiloop_init(torch.stack(core_outs, dim=0))
                        m_slots, d_slots, n_slots, h_slots = [list(t.unbind(0)) for t in (m0, d0, n0, h0)]
                    else:
                        log_b_slots = [] if beta_log is not None else None
                        for j in range(s2, e2):
                            m = j - s2
                            inp = self._mix_cross(j, stream.read(), torch.stack(h_slots, dim=0))
                            y = blocks[j](inp, ves, cos_sin, None)
                            stream.add(y)
                            mn, dn, nn_s, hn, lb = self._infiloop_update_slot(m, y, m_slots[m], d_slots[m], n_slots[m], h_slots[m])
                            m_slots[m], d_slots[m], n_slots[m], h_slots[m] = mn, dn, nn_s, hn
                            if log_b_slots is not None:
                                log_b_slots.append(lb.detach())
                        if beta_log is not None:
                            bv = torch.exp(torch.stack(log_b_slots, dim=0))
                            beta_log.append((p, bv.mean().item(), bv.std().item(), bv.min().item(), bv.max().item()))
                        if last:
                            object.__setattr__(self, "_last_beta_stats", beta_log)
                            return self._run_coda(stream, blocks, e2, nb, ves, cos_sin, torch.stack(h_slots, dim=0))
                if self.training and deq_grad > 0 and p < passes - deq_grad:
                    m_slots = [t.detach() for t in m_slots]
                    d_slots = [t.detach() for t in d_slots]
                    n_slots = [t.detach() for t in n_slots]
                    h_slots = [t.detach() for t in h_slots]

        # Jacobi pass-boundary InfiLoop & Cross-AttnRes path
        bank = m_st = d_st = n_st = h_cons = None
        for p in range(passes):
            last = (p == passes - 1)
            grad_on = (not self.training) or (p >= first_grad_pass)
            core_outs = []
            ctx = nullcontext() if grad_on else torch.no_grad()
            with ctx:
                stream = _new_pass_stream(nb if last else e2)
                for j in range(s2, e2):
                    inp = stream.read()
                    if p > 0:
                        inp = self._mix_cross(j, inp, bank)
                    y = blocks[j](inp, ves, cos_sin, None)
                    stream.add(y)
                    core_outs.append(y)

                if self._is_infiloop:
                    z_p = torch.stack(core_outs, dim=0)
                    if p == 0:
                        m_st, d_st, n_st, h_cons = self._infiloop_init(z_p)
                    else:
                        m_st, d_st, n_st, h_cons, log_b = self._infiloop_update(z_p, m_st, d_st, n_st, h_cons)
                        if beta_log is not None:
                            bv = torch.exp(log_b.detach())
                            beta_log.append((p, bv.mean().item(), bv.std().item(), bv.min().item(), bv.max().item()))
                            if mh_beta_log is not None:
                                mh_beta_log.append((p, bv.mean(dim=(0, 1, 2)).cpu().tolist()))
                    bank = h_cons
                elif not last:
                    bank = torch.stack(core_outs, dim=0)

            if last:
                object.__setattr__(self, "_last_beta_stats", beta_log)
                object.__setattr__(self, "_last_mh_beta_stats", mh_beta_log)
                return self._run_coda(stream, blocks, e2, nb, ves, cos_sin, bank)

            if self.training and deq_grad > 0 and p < passes - deq_grad:
                bank = bank.detach()
                if self._is_infiloop:
                    m_st, d_st, n_st, h_cons = m_st.detach(), d_st.detach(), n_st.detach(), h_cons.detach()
