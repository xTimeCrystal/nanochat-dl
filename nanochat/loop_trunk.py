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
  5. "infiloop_adaptive": infiloop_salpha_rot with a per-token number of passes. After each Core pass every token still
     looping samples whether to run another one, Bernoulli(sigmoid(<RMSNorm(h_end), halt_w> + halt_b)) with h_end its
     end-of-pass state (the Coda's first mixture). Later passes run only the tokens still looping, gathered: attention reads
     every other token's keys/values from the last pass that token completed. Trained with REINFORCE (gpt.py): `rollouts`
     samples of the decisions per sequence share the Prelude and pass 1, each is the others' baseline.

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
    "infiloop_adaptive",
)

ADAPTIVE_BLOCK = 128  # flex-attention block size of the gathered passes


def _continue_prob_for(target_passes: float, max_passes: int) -> float:
    """Continue probability c whose geometric pass count, capped at max_passes, has mean target_passes:
    E[passes] = sum_{k<max_passes} c^k (bisection; the mean grows with c)."""
    assert 1.0 <= target_passes < max_passes, f"need 1 <= target_passes={target_passes} < max_passes={max_passes}"
    lo, hi = 0.0, 1.0
    for _ in range(60):
        c = 0.5 * (lo + hi)
        lo, hi = (c, hi) if sum(c ** k for k in range(max_passes)) < target_passes else (lo, c)
    return 0.5 * (lo + hi)


def _gathered_block_mask(rows: torch.Tensor, pos: torch.Tensor, n_rows: int, T: int, window: int):
    """Flex-attention mask of gathered queries over every token's keys: query i (token pos[i] of row rows[i], sorted by
    (row, pos)) reads the keys of its own row at positions pos[i] - window .. pos[i] (all up to pos[i] if window < 0: the
    layer's flash-attention window); the keys are n_rows rows of T (a multiple of the block size; positions past the
    sequence are padding, never read), row-major.
    A query block lists, per row it holds, that row's key blocks up to its latest query: nothing outside them is read."""
    from torch.nn.attention.flex_attention import BlockMask
    BS, dev, N = ADAPTIVE_BLOCK, rows.device, rows.numel()
    nqb, nkb = (N + BS - 1) // BS, n_rows * T // BS
    last = rows * T + pos                                       # flat key index of each query's own token
    # per (query block, row): the last key block a query of that row in the block reads (-1: none); no host sync
    reach = torch.full((nqb * n_rows,), -1, dtype=last.dtype, device=dev).scatter_reduce_(
        0, torch.arange(N, device=dev) // BS * n_rows + rows, last // BS, "amax").view(nqb, n_rows)
    kb = torch.arange(nkb, device=dev)
    needed = kb <= reach[:, kb // (T // BS)]                    # (nqb, nkb): key block kb of its row, up to the reach
    kv_num = needed.sum(-1, dtype=torch.int32)
    kv_idx = torch.argsort((~needed).to(torch.int8), dim=-1, stable=True).int()  # the needed blocks first, ascending
    first = rows * T if window < 0 else torch.maximum(rows * T, last - window)  # (the kernels wrap a partial last
    # block's query rows into range: no padding to whole blocks)

    def mask_mod(b, h, q_idx, kv_idx_):
        return (kv_idx_ <= last[q_idx]) & (kv_idx_ >= first[q_idx])

    return BlockMask.from_kv_blocks(kv_num[None, None], kv_idx[None, None], BLOCK_SIZE=BS, mask_mod=mask_mod,
                                    seq_lengths=(N, n_rows * T))

VALID_DECAY_TYPES = ("dynamic", "static", "none")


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

        self._is_mh = self.mode == "infiloop_mh"
        self._is_infiloop = self.mode != "cross_gated"
        self._is_rot = self.mode in ("infiloop_salpha_rot", "infiloop_rot", "infiloop_mh", "infiloop_adaptive")
        self._is_gs = self.mode == "infiloop_gs"
        self._is_adaptive = self.mode == "infiloop_adaptive"
        self.max_passes = config.loop_max_passes
        self.target_passes = config.loop_target_passes
        self._beta_bias_init = _beta_bias_for(self.beta_init)

        n_reads = 2 * (config.n_layer - config.loop_start) + 1  # Core sublayers + Coda sublayers + final readout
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
            alpha_dim = 1 if self.mode in ("infiloop_salpha_rot", "infiloop_adaptive") else config.n_embd
            self.cross_q = nn.Parameter(torch.zeros(n_reads, config.n_embd))
            self.cross_alpha = nn.Parameter(torch.zeros(n_reads, alpha_dim))
            self.cross_gate_w = nn.Parameter(torch.zeros(n_reads, config.n_embd))
            self.cross_gate_b = nn.Parameter(torch.zeros(n_reads, 1))
            if self._is_infiloop:
                self.infi_q = nn.Parameter(torch.zeros(j_slots, config.n_embd))
                if self.decay_type != "none":
                    self.infi_b_beta = nn.Parameter(torch.full((j_slots,), self._beta_bias_init))
                if self.decay_type == "dynamic":
                    self.infi_w_z = nn.Parameter(torch.zeros(j_slots, config.n_embd))
                    self.infi_w_h = nn.Parameter(torch.zeros(j_slots, config.n_embd))

        if self._is_adaptive:  # the halting readout of the end-of-pass state, and the pass budget's dual variable
            assert self.decay_type == "dynamic" and config.n_kv_head == config.n_head and not config.value_embeds
            self.halt_w = nn.Parameter(torch.zeros(config.n_embd))
            self.halt_b = nn.Parameter(torch.zeros(1))
            self.register_buffer("halt_lambda", torch.zeros(1))  # cost per pass (nats/token), dual ascent in base_train

        object.__setattr__(self, "_compiled_blocks", None)
        object.__setattr__(self, "_compiled_kv", None)
        object.__setattr__(self, "_compiled_pass", None)  # infiloop_adaptive's gathered pass (dynamic shapes)
        object.__setattr__(self, "_compiled_shape", None)
        object.__setattr__(self, "_last_beta_stats", None)
        object.__setattr__(self, "_last_mh_beta_stats", None)
        object.__setattr__(self, "_adaptive_aux", None)  # last adaptive forward: per-token log-prob of its decisions, passes
        object.__setattr__(self, "_adaptive_acc", None)  # pass-count totals of the training forwards since the last read

    @torch.no_grad()
    def init_weights(self):
        nn.init.zeros_(self.cross_q)
        nn.init.zeros_(self.cross_alpha)
        s = (self.head_dim if self._is_mh else self.n_embd) ** -0.5
        nn.init.uniform_(self.cross_gate_w, -s, s)
        nn.init.zeros_(self.cross_gate_b)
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
        if self._is_adaptive:  # start at the budget: every token continues with the c whose mean pass count is the target
            nn.init.zeros_(self.halt_w)
            c = _continue_prob_for(self.target_passes, self.max_passes)
            self.halt_b.fill_(math.log(c / (1.0 - c)))
            self.halt_lambda.zero_()

    def compile_blocks(self, h_backbone):
        """Compile individual AttnRes blocks once for fast looped forward/backward."""
        object.__setattr__(self, "_compiled_blocks", [torch.compile(blk, dynamic=False) for blk in h_backbone.blocks])
        object.__setattr__(self, "_compiled_shape", None)
        if self._is_adaptive:  # pass 1's attention also returns its keys/values
            object.__setattr__(self, "_compiled_kv", {j: torch.compile(blk.forward_kv, dynamic=False)
                                                      for j, blk in enumerate(h_backbone.blocks) if hasattr(blk, "forward_kv")})

    @torch.compiler.disable
    def _mix_cross(self, read_idx: int, h_self: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
        rel = read_idx - 2 * self.loop_start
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

    def _gathered_pass(self, blocks, U, x0, prelude, state, k_buf, v_buf, rows, pos, n_rows: int, cos_sin):
        """One Core pass of the gathered tokens (n of them), traced whole by torch.compile with n symbolic (the block
        mask is built in here for that: built outside, its token count would be a constant and every pass recompile).
        The AttnRes reads are those of attn_res._Stream (full AttnRes: mixture i reads the input and the outputs of blocks
        0..i-1, softmax of u_i . RMSNorm(v_k), RMSNorm of the sum), written out for the compiler. Returns the Core
        outputs (J, n, C), the bank state, the keys/values buffers and the end-of-pass state (the Coda's first mixture)."""
        s2, e2 = 2 * self.loop_start, 2 * self.loop_end
        C = x0.size(-1)
        bmasks = {w: _gathered_block_mask(rows, pos, n_rows, k_buf[s2].size(1), w)  # one per attention window
                  for w in sorted({blocks[j].window_size[0] for j in range(s2, e2, 2)})}

        def read(srcs, i):
            v = torch.stack(srcs, 0).float()  # (i + 1, n, C)
            w = torch.softmax((F.rms_norm(v, (C,)) * U[i]).sum(-1), dim=0)
            return F.rms_norm((w.unsqueeze(-1) * v).sum(0), (C,)).to(x0.dtype)

        srcs, zs = [x0, *prelude], []
        k_buf, v_buf = dict(k_buf), dict(v_buf)
        for j in range(s2, e2):
            rel = j - s2
            inp = _cross_res_rot_compiled(read(srcs, j).unsqueeze(0), state[3], self.cross_q[rel], self.cross_alpha[rel],
                                          self.cross_gate_w[rel], self.cross_gate_b[rel]).squeeze(0)
            if j % 2 == 0:
                y, k_buf[j], v_buf[j] = blocks[j].forward_gathered(inp, rows, pos, k_buf[j], v_buf[j],
                                                                   bmasks[blocks[j].window_size[0]], cos_sin)
            else:
                y = blocks[j](inp, {}, cos_sin, None)
            srcs.append(y)
            zs.append(y)
        z = torch.stack(zs, 0)
        state = _infiloop_step_compiled(z.unsqueeze(1), *state, self.infi_q, self.infi_w_z, self.infi_w_h, self.infi_b_beta, 0)[:4]
        return z, state, k_buf, v_buf, read(srcs, e2)

    @torch.compiler.disable
    def _forward_adaptive(self, h_backbone, x, ves, cos_sin, max_passes: int, rollouts: int):
        """infiloop_adaptive: every token runs pass 1, then samples after each pass whether to run another (at most
        max_passes). Pass p > 1 runs only the tokens still looping, gathered (their stream, bank and Core blocks; attention
        over every token's latest keys/values), so a token's extra passes cost that token alone. `rollouts` independent
        samples of the decisions share the Prelude and pass 1; the Coda runs per rollout. Returns (rollouts * B, T, C);
        self._adaptive_aux: per token, the summed log-probability of its decisions and its pass count, (rollouts, B, T)."""
        from nanochat.attn_res import _Stream
        assert self.training or rollouts == 1
        B, T, C = x.shape
        blocks = h_backbone.blocks  # the gathered passes (their shapes change every pass): uncompiled
        if self.training and self._compiled_blocks is not None and self._compiled_shape is None:
            object.__setattr__(self, "_compiled_shape", (B, T))
        # the full passes: compiled at the training shape (training, and the evaluations at that shape)
        compiled = self._compiled_blocks is not None and (self.training or (B, T) == self._compiled_shape)
        full = self._compiled_blocks if compiled else blocks
        full_kv = self._compiled_kv if compiled else {j: blk.forward_kv for j, blk in enumerate(blocks) if hasattr(blk, "forward_kv")}
        nb, s2, e2 = len(blocks), 2 * self.loop_start, 2 * self.loop_end
        J = e2 - s2
        U = F.pad(h_backbone.pseudo_queries.float(), (0, 0, 1, 0))
        norms = (h_backbone.norm_input, h_backbone.norm_keys, h_backbone.norm_output)
        N, G, dev = B * T, rollouts, x.device
        Tp = -(-T // ADAPTIVE_BLOCK) * ADAPTIVE_BLOCK  # the keys/values buffers' rows: whole flex-attention blocks

        def decide(h):  # sample "run another pass" from the end-of-pass state h (n, C): (decision, its log-probability)
            logit = (F.rms_norm(h.float(), (C,)) * self.halt_w.float()).sum(-1) + self.halt_b.float()
            more = torch.rand_like(logit) < torch.sigmoid(logit.detach())
            return more, torch.where(more, F.logsigmoid(logit), F.logsigmoid(-logit))

        # Prelude and pass 1 over every token, once for all rollouts; the stream ends at the Coda's first mixture
        stream = _Stream(x, U[:e2 + 1], h_backbone.starts[:e2], *norms)
        prelude = []
        for j in range(s2):
            y = full[j](stream.read(), ves, cos_sin, None)
            stream.add(y)
            prelude.append(y.reshape(N, C))
        z1, k_buf, v_buf = [], {}, {}
        for j in range(s2, e2):
            inp = stream.read()
            if j % 2 == 0:  # attention: its keys/values are where the later passes start
                y, k_buf[j], v_buf[j] = full_kv[j](inp, ves, cos_sin)
            else:
                y = full[j](inp, ves, cos_sin, None)
            stream.add(y)
            z1.append(y.reshape(N, C))
        z1 = torch.stack(z1, 0)  # (J, N, C)
        m0, d0, n0, h0 = self._infiloop_init(z1.unsqueeze(1))  # (m, d, n, h) of the bank, each (J, 1, N, ...)
        state = (m0, d0 + 0 * m0, n0, h0)  # d0 (ones) in the graph like every later d: one compiled pass graph, not two

        def split(more):  # positions of the tokens that run another pass, then of those that stop, each ascending
            n_more = int(more.sum())  # the one host sync of a pass: the sizes of the next one
            order = torch.argsort((~more).to(torch.int8), stable=True)
            return order[:n_more], order[n_more:]

        tok = torch.arange(N, device=dev).repeat(G)  # flat id g * N + i -> its token i
        if max_passes > 1:
            more, logp = decide(stream.read().reshape(N, C).repeat(G, 1))
        else:
            more, logp = torch.zeros(G * N, dtype=torch.bool, device=dev), torch.zeros(G * N, device=dev)
        act, stop = split(more)  # flat ids (as tok's positions): still looping, ascending, i.e. sorted by (row, position)
        # each token's final pass: its Core outputs and bank, gathered pass by pass for the Coda
        fin_ids, fin_z, fin_h = [stop], [z1.index_select(1, tok[stop])], [state[3][:, 0].index_select(1, tok[stop])]
        fin_p = [torch.ones_like(stop)]
        state = tuple(t.index_select(2, tok[act]) for t in state)
        if act.numel():  # (G * B, Tp, H, D): each rollout's latest keys/values (positions T.. are padding, never read)
            k_buf = {j: F.pad(k, (0, 0, 0, 0, 0, Tp - T)).repeat(G, 1, 1, 1) for j, k in k_buf.items()}
            v_buf = {j: F.pad(v, (0, 0, 0, 0, 0, Tp - T)).repeat(G, 1, 1, 1) for j, v in v_buf.items()}
        x_flat = x.reshape(N, C)
        if self._compiled_pass is None:
            # a few graphs, not one per pass: the token count is symbolic, but the first bank state has no gradient
            # and small and large counts take different kernels. Past the recompile limit dynamo would run the pass
            # uncompiled (flex attention's slow reference path), so the limit is raised well above that count.
            torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
            object.__setattr__(self, "_compiled_pass", torch.compile(self._gathered_pass, dynamic=True))
        for p in range(2, max_passes + 1):
            if not act.numel():
                break
            i_act, rows, pos = act % N, act // T, act % T
            z, state, k_buf, v_buf, h_end = self._compiled_pass(
                blocks, U, x_flat.index_select(0, i_act), [t.index_select(0, i_act) for t in prelude], state, k_buf, v_buf,
                rows, pos, G * B, cos_sin)  # z (J, n, C)
            if p < max_passes:
                more, lp = decide(h_end)
                logp = logp.index_add(0, act, lp)
            else:
                more = torch.zeros_like(act, dtype=torch.bool)
            keep, drop = split(more)  # positions within this pass's tokens
            fin_ids.append(act.index_select(0, drop)); fin_z.append(z.index_select(1, drop))
            fin_h.append(state[3][:, 0].index_select(1, drop)); fin_p.append(torch.full_like(drop, p))
            act = act.index_select(0, keep)
            state = tuple(t.index_select(2, keep) for t in state)

        # Coda per rollout, over every token's final pass (its stream replays the Prelude and that pass's Core outputs)
        order = torch.cat(fin_ids)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(order.numel(), device=dev)
        z_fin = torch.cat(fin_z, 1)[:, inv].view(J, G * B, T, C)
        h_fin = torch.cat(fin_h, 1)[:, inv].view(J, G * B, T, C)
        st = _Stream(x.repeat(G, 1, 1), U, h_backbone.starts, *norms)
        for j in range(s2):
            st.read()
            st.add(prelude[j].view(B, T, C).repeat(G, 1, 1))
        for jj in range(J):
            st.read()
            st.add(z_fin[jj])
        out = self._run_coda(st, full, e2, nb, ves, cos_sin, h_fin)
        passes = torch.cat(fin_p)[inv].float()
        object.__setattr__(self, "_adaptive_aux", dict(logp=logp.view(G, B, T), passes=passes.view(G, B, T)))
        with torch.no_grad():  # pass counts summed over the forwards since the last read: total, tokens, histogram 0..max
            hist = torch.zeros(self.max_passes + 1, device=dev).index_add_(0, passes.long().clamp(max=self.max_passes), torch.ones_like(passes))
            acc = torch.cat([passes.sum()[None], torch.full((1,), float(passes.numel()), device=dev), hist])
            object.__setattr__(self, "_adaptive_acc", acc if self._adaptive_acc is None else self._adaptive_acc + acc)
        return out

    def pop_adaptive_stats(self):
        """The pass counts of the training forwards since the last call, [total, tokens, histogram 0..max], and a reset."""
        acc = self._adaptive_acc
        object.__setattr__(self, "_adaptive_acc", None)
        return acc

    @torch.compiler.disable
    def forward(self, h_backbone, x, ves, cos_sin, kv_cache=None, passes: int = 1, deq_grad: int = 0, rollouts: int = 1):
        """Run looped AttnRes trunk for `passes` Core iterations (bit-for-bit standard AttnRes when passes == 1).
        infiloop_adaptive: `passes` caps each token's passes; `rollouts` samples of the decisions (training)."""
        from nanochat.attn_res import _Stream

        if self._is_adaptive:
            assert kv_cache is None, "infiloop_adaptive: generation with per-pass KV caches is not implemented"
            return self._forward_adaptive(h_backbone, x, ves, cos_sin, passes, rollouts)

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
