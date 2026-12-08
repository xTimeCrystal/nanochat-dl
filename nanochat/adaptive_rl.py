"""Adaptive Looped Attention Residuals trained via Direct-Path Baseline REINFORCE (infiloop_rl).

Design (inspired by Dauncey & Wattenhofer, ICLR 2026 — early-exit baseline + time discounting):
  - Prelude [0, loop_start), Core [loop_start, loop_end), Coda [loop_end, n_layer).
  - Supports both:
      * min_passes == 0: every token decides after Prelude whether to enter Core (p >= 1) or
        skip straight Prelude -> Coda (p == 0). Easy tokens pay zero Core compute, allowing
        true average passes == 1.0 (e.g. half at p=0, rest at p=1,2,3,...).
      * min_passes == 1: every token runs Core pass 1 (dense FlashAttn), then decides whether
        to run passes 2..max_passes on a smaller Core (e.g. target mean 2.0 on half-size Core).
  - Halting policy: pure linear readout from end-of-pass RMSNormed state (no controller),
    trained with REINFORCE using the ACTUAL Prelude -> Coda direct path (0 Core passes) as
    an unbiased G=1 variance-reduction baseline:
        step_cost_t = (L_final_t - L_direct_t) + halt_lambda * passes_t
        G_t = sum_{j >= 0} gamma^j * step_cost_{t+j}
    with unclamped equality dual ascent on halt_lambda to strictly hold E[passes] == target_passes.
  - Gathered multi-pass execution via compiled dynamic flex_attention: only still-looping tokens
    run Core pass p; stopped tokens' latest K/V caches are carried untouched; p==0 tokens are
    masked out of Core attention (while always participating in Prelude and Coda attention).
  - Full backpropagation through all executed passes.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanochat.loop_trunk import (
    _beta_bias_for,
    _cross_res_rot_compiled,
    _infiloop_step_compiled,
)

ADAPTIVE_BLOCK = 128


def discounted_suffix_sum(x: torch.Tensor, gamma: float) -> torch.Tensor:
    """s[..., t] = sum_{u >= t} gamma^(u - t) x[..., u] along last dim (fp32)."""
    if gamma <= 0.0:
        return x
    T = x.size(-1)
    K = min(T, max(1, int(math.ceil(math.log(1e-7) / math.log(gamma)))))
    w = gamma ** torch.arange(K, device=x.device, dtype=x.dtype)
    y = F.conv1d(F.pad(x.reshape(-1, 1, T), (0, K - 1)), w.view(1, 1, K))
    return y.view(x.shape)


def _continue_prob_for(target_passes: float, min_passes: int, max_passes: int) -> float:
    """Geometric continue prob c in (0, 1) such that min_passes + sum_{k=1..max-min} c^k == target_passes."""
    extra_target = target_passes - min_passes
    max_extra = max_passes - min_passes
    assert 0.0 < extra_target < max_extra, (
        f"Need min_passes ({min_passes}) < target_passes ({target_passes}) < max_passes ({max_passes})"
    )
    lo, hi = 0.0, 1.0
    for _ in range(60):
        c = 0.5 * (lo + hi)
        val = sum(c ** k for k in range(1, max_extra + 1))
        lo, hi = (c, hi) if val < extra_target else (lo, c)
    return 0.5 * (lo + hi)


def _gathered_block_mask(
    rows: torch.Tensor,
    pos: torch.Tensor,
    kv_valid_flat: torch.Tensor,
    n_rows: int,
    Tp: int,
    window: int,
):
    """Flex-attention BlockMask for gathered queries (rows, pos) over (n_rows, Tp) carried KV cache.

    Query i (row=rows[i], pos=pos[i]) attends causally within its own row and window ONLY to
    key positions where kv_valid_flat[kv_idx] is True (i.e. tokens that have executed >= 1 Core pass).
    Every query's own position is guaranteed valid so no softmax row is ever empty.
    """
    from torch.nn.attention.flex_attention import BlockMask

    BS, dev, N = ADAPTIVE_BLOCK, rows.device, rows.numel()
    nqb, nkb = (N + BS - 1) // BS, n_rows * Tp // BS
    last = rows * Tp + pos
    reach = torch.full((nqb * n_rows,), -1, dtype=last.dtype, device=dev).scatter_reduce_(
        0, torch.arange(N, device=dev) // BS * n_rows + rows, last // BS, "amax"
    ).view(nqb, n_rows)
    kb = torch.arange(nkb, device=dev)
    needed = kb <= reach[:, kb // (Tp // BS)]
    kv_num = needed.sum(-1, dtype=torch.int32)
    kv_idx = torch.argsort((~needed).to(torch.int8), dim=-1, stable=True).int()
    first = rows * Tp if window < 0 else torch.maximum(rows * Tp, last - window)

    def mask_mod(b, h, q_idx, kv_idx_):
        return (kv_idx_ <= last[q_idx]) & (kv_idx_ >= first[q_idx]) & kv_valid_flat[kv_idx_]

    return BlockMask.from_kv_blocks(
        kv_num[None, None], kv_idx[None, None], BLOCK_SIZE=BS, mask_mod=mask_mod, seq_lengths=(N, n_rows * Tp)
    )


def _attn_res_read_1d(srcs: list[torch.Tensor], u: torch.Tensor) -> torch.Tensor:
    """AttnRes softmax read over list of (..., C) tensors using query u (C,)."""
    C = u.size(-1)
    v = torch.stack(srcs, dim=0).float()
    k = F.rms_norm(v, (C,), eps=1e-6)
    w = torch.softmax((k * u.float()).sum(dim=-1), dim=0)
    return F.rms_norm((w.unsqueeze(-1) * v).sum(dim=0), (C,), eps=1e-6).to(srcs[0].dtype)


def _attn_res_read_masked(
    anchor_srcs: list[torch.Tensor],
    core_srcs: list[torch.Tensor] | None,
    has_core: torch.Tensor | None,  # (B, T) bool
    u: torch.Tensor,                # (C,)
) -> torch.Tensor:
    """AttnRes read for Coda: anchor_srcs always valid; core_srcs masked out where ~has_core."""
    if core_srcs is None or has_core is None:
        return _attn_res_read_1d(anchor_srcs, u)
    C = u.size(-1)
    n_anc = len(anchor_srcs)
    v = torch.stack(anchor_srcs + core_srcs, dim=0).float()  # (K, B, T, C)
    k = F.rms_norm(v, (C,), eps=1e-6)
    logits = (k * u.float()).sum(dim=-1)  # (K, B, T)
    # Mask Core slots for p == 0 tokens so their Coda read is bit-for-bit Prelude -> Coda direct
    core_mask = (~has_core).unsqueeze(0).expand(len(core_srcs), -1, -1)
    logits = torch.cat([logits[:n_anc], logits[n_anc:].masked_fill(core_mask, -1e9)], dim=0)
    w = torch.softmax(logits, dim=0)
    return F.rms_norm((w.unsqueeze(-1) * v).sum(dim=0), (C,), eps=1e-6).to(anchor_srcs[0].dtype)


class AdaptiveDirectRLTrunk(nn.Module):
    """Adaptive per-token Looped AttnRes trunk with actual Prelude->Coda direct-path baseline."""

    def __init__(self, config):
        super().__init__()
        assert 0 < config.loop_start < config.loop_end < config.n_layer, (
            f"infiloop_rl requires non-empty Prelude, Core, and Coda: got {config.loop_start}:{config.loop_end} for L={config.n_layer}"
        )
        assert not config.value_embeds, "infiloop_rl requires --no-value-embeds"
        assert config.n_kv_head == config.n_head, "infiloop_rl requires n_kv_head == n_head"
        assert config.loop_min_passes in (0, 1), f"loop_min_passes must be 0 or 1, got {config.loop_min_passes}"

        self.mode = "infiloop_rl"
        self.loop_start = config.loop_start
        self.loop_end = config.loop_end
        self.n_layer = config.n_layer
        self.n_embd = config.n_embd
        self.min_passes = config.loop_min_passes
        self.max_passes = config.loop_max_passes
        self.target_passes = config.loop_target_passes
        self.aux_direct = config.loop_aux_direct
        self.beta_init = config.loop_beta_init
        self._beta_bias_init = _beta_bias_for(self.beta_init)

        # Compatibility flags checked by gpt.py / base_train.py
        self._is_rl = True
        self._is_infiloop = True

        n_reads = 2 * (config.n_layer - config.loop_start) + 1
        j_slots = 2 * (config.loop_end - config.loop_start)

        # InfiLoop salpha_rot parameters (exact O(C)-equivariant streaming bank + scalar-alpha tangent rotation)
        self.cross_q = nn.Parameter(torch.zeros(n_reads, config.n_embd))
        self.cross_alpha = nn.Parameter(torch.zeros(n_reads, 1))
        self.cross_gate_w = nn.Parameter(torch.zeros(n_reads, config.n_embd))
        self.cross_gate_b = nn.Parameter(torch.zeros(n_reads, 1))
        self.infi_q = nn.Parameter(torch.zeros(j_slots, config.n_embd))
        self.infi_b_beta = nn.Parameter(torch.full((j_slots,), self._beta_bias_init))
        self.infi_w_z = nn.Parameter(torch.zeros(j_slots, config.n_embd))
        self.infi_w_h = nn.Parameter(torch.zeros(j_slots, config.n_embd))

        # Halting policy: 2 stages when min_passes==0 (stage 0 = enter Core from Prelude, stage 1 = continue after pass p>=1);
        # 1 stage when min_passes==1 (continue after pass p>=1). No controller, pure linear readout.
        n_halt = 2 if self.min_passes == 0 else 1
        self.halt_w = nn.Parameter(torch.zeros(n_halt, config.n_embd))
        self.halt_b = nn.Parameter(torch.zeros(n_halt))
        # Signed equality Lagrange multiplier (nats / pass), updated via unclamped dual ascent in base_train.py
        self.register_buffer("halt_lambda", torch.zeros(1))

        object.__setattr__(self, "_compiled_blocks", None)
        object.__setattr__(self, "_compiled_kv", None)
        object.__setattr__(self, "_compiled_pass1", None)
        object.__setattr__(self, "_compiled_pass_loop", None)
        object.__setattr__(self, "_compiled_shape", None)
        object.__setattr__(self, "_last_beta_stats", None)
        object.__setattr__(self, "_last_mh_beta_stats", None)
        object.__setattr__(self, "_rl_aux", None)
        object.__setattr__(self, "_rl_acc", None)

    @torch.no_grad()
    def init_weights(self):
        nn.init.zeros_(self.cross_q)
        nn.init.zeros_(self.cross_alpha)
        s = self.n_embd ** -0.5
        nn.init.uniform_(self.cross_gate_w, -s, s)
        nn.init.zeros_(self.cross_gate_b)
        nn.init.zeros_(self.infi_q)
        nn.init.constant_(self.infi_b_beta, self._beta_bias_init)
        nn.init.zeros_(self.infi_w_z)
        nn.init.zeros_(self.infi_w_h)
        nn.init.zeros_(self.halt_w)
        c = _continue_prob_for(self.target_passes, self.min_passes, self.max_passes)
        self.halt_b.fill_(math.log(c / (1.0 - c)))
        self.halt_lambda.zero_()

    def compile_blocks(self, h_backbone):
        object.__setattr__(self, "_compiled_blocks", [torch.compile(blk, dynamic=False) for blk in h_backbone.blocks])
        object.__setattr__(self, "_compiled_kv", {
            j: torch.compile(blk.forward_kv, dynamic=False)
            for j, blk in enumerate(h_backbone.blocks) if hasattr(blk, "forward_kv")
        })
        object.__setattr__(self, "_compiled_shape", None)

    def _infiloop_init(self, z0: torch.Tensor):
        # z0: (J, 1, n, C)
        J, C = z0.size(0), z0.size(-1)
        z32 = z0.float()
        s0 = (F.rms_norm(z32, (C,), eps=1e-6) * self.infi_q.float().view(J, 1, 1, C)).sum(dim=-1)
        # Keep d0 in autograd graph so pass-2 compiled graph matches pass-3+
        return s0, torch.ones_like(s0) + 0.0 * s0, z32, z0

    def _mix_cross(self, read_idx: int, h_self: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
        rel = read_idx - 2 * self.loop_start
        q, alpha, wg, bg = self.cross_q[rel], self.cross_alpha[rel], self.cross_gate_w[rel], self.cross_gate_b[rel]
        if torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(_cross_res_rot_compiled, h_self, bank, q, alpha, wg, bg, use_reentrant=False)
        return _cross_res_rot_compiled(h_self, bank, q, alpha, wg, bg)

    def _gathered_pass1(self, blocks, U, x0, prelude, k_buf, v_buf, kv_valid_flat, rows, pos, n_rows: int, cos_sin):
        """Pass 1 over gathered active tokens (used when min_passes == 0; no cross-bank yet)."""
        s2, e2 = 2 * self.loop_start, 2 * self.loop_end
        Tp = k_buf[s2].size(1)
        bmasks = {
            w: _gathered_block_mask(rows, pos, kv_valid_flat, n_rows, Tp, w)
            for w in sorted({blocks[j].window_size[0] for j in range(s2, e2, 2)})
        }
        srcs, zs = [x0, *prelude], []
        k_buf, v_buf = dict(k_buf), dict(v_buf)
        for j in range(s2, e2):
            inp = _attn_res_read_1d(srcs, U[j])
            if j % 2 == 0:
                y, k_buf[j], v_buf[j] = blocks[j].forward_gathered(
                    inp, rows, pos, k_buf[j], v_buf[j], bmasks[blocks[j].window_size[0]], cos_sin
                )
            else:
                y = blocks[j](inp, {}, cos_sin, None)
            srcs.append(y)
            zs.append(y)
        z = torch.stack(zs, dim=0)  # (J, n, C)
        state = self._infiloop_init(z.unsqueeze(1))
        h_end = _attn_res_read_1d(srcs, U[e2])
        return z, state, k_buf, v_buf, h_end

    def _gathered_pass_loop(self, blocks, U, x0, prelude, state, k_buf, v_buf, kv_valid_flat, rows, pos, n_rows: int, cos_sin):
        """Pass p >= 2 over gathered active tokens with InfiLoop cross-read and carried KV cache."""
        s2, e2 = 2 * self.loop_start, 2 * self.loop_end
        Tp = k_buf[s2].size(1)
        bmasks = {
            w: _gathered_block_mask(rows, pos, kv_valid_flat, n_rows, Tp, w)
            for w in sorted({blocks[j].window_size[0] for j in range(s2, e2, 2)})
        }
        srcs, zs = [x0, *prelude], []
        k_buf, v_buf = dict(k_buf), dict(v_buf)
        for j in range(s2, e2):
            rel = j - s2
            inp = _cross_res_rot_compiled(
                _attn_res_read_1d(srcs, U[j]).unsqueeze(0), state[3],
                self.cross_q[rel], self.cross_alpha[rel], self.cross_gate_w[rel], self.cross_gate_b[rel],
            ).squeeze(0)
            if j % 2 == 0:
                y, k_buf[j], v_buf[j] = blocks[j].forward_gathered(
                    inp, rows, pos, k_buf[j], v_buf[j], bmasks[blocks[j].window_size[0]], cos_sin
                )
            else:
                y = blocks[j](inp, {}, cos_sin, None)
            srcs.append(y)
            zs.append(y)
        z = torch.stack(zs, dim=0)
        state = _infiloop_step_compiled(
            z.unsqueeze(1), *state, self.infi_q, self.infi_w_z, self.infi_w_h, self.infi_b_beta, 0
        )[:4]
        h_end = _attn_res_read_1d(srcs, U[e2])
        return z, state, k_buf, v_buf, h_end

    def _run_coda_masked(self, full_blocks, U, x0, prelude, z_fin, h_fin, has_core, ves, cos_sin):
        """Run Coda over all (B, T) tokens; p==0 tokens read ONLY [x0, prelude, coda_outs] (direct path)."""
        e2, nb = 2 * self.loop_end, len(full_blocks)
        anchor = [x0, *prelude]
        core_list = list(z_fin.unbind(0)) if z_fin is not None else None
        for j in range(e2, nb):
            h_self = _attn_res_read_masked(anchor, core_list, has_core, U[j])
            if h_fin is not None and has_core is not None:
                h_rot = self._mix_cross(j, h_self, h_fin)
                inp = torch.where(has_core.unsqueeze(-1), h_rot, h_self)
            else:
                inp = h_self
            y = full_blocks[j](inp, ves, cos_sin, None)
            anchor.append(y)
        h_out = _attn_res_read_masked(anchor, core_list, has_core, U[nb])
        if h_fin is not None and has_core is not None:
            h_rot = self._mix_cross(nb, h_out, h_fin)
            h_out = torch.where(has_core.unsqueeze(-1), h_rot, h_out)
        return h_out

    def pop_rl_stats(self):
        acc = self._rl_acc
        object.__setattr__(self, "_rl_acc", None)
        return acc

    @torch.compiler.disable
    def forward(self, h_backbone, x, ves, cos_sin, kv_cache=None, passes: int = 16, deq_grad: int = 0):
        """Adaptive forward pass. `passes` is the per-token pass cap R (R=0 runs pure Prelude->Coda direct path)."""
        assert kv_cache is None, "infiloop_rl: incremental KV-cache decode not implemented"
        from nanochat.attn_res import _Stream

        B, T, C = x.shape
        N, dev = B * T, x.device
        blocks = h_backbone.blocks
        if self.training and self._compiled_blocks is not None and self._compiled_shape is None:
            object.__setattr__(self, "_compiled_shape", (B, T))
        compiled = self._compiled_blocks is not None and (self.training or (B, T) == self._compiled_shape)
        full = self._compiled_blocks if compiled else blocks
        full_kv = self._compiled_kv if compiled else {
            j: blk.forward_kv for j, blk in enumerate(blocks) if hasattr(blk, "forward_kv")
        }
        s2, e2 = 2 * self.loop_start, 2 * self.loop_end
        J = e2 - s2
        U = F.pad(h_backbone.pseudo_queries.float(), (0, 0, 1, 0))
        norms = (h_backbone.norm_input, h_backbone.norm_keys, h_backbone.norm_output)
        Tp = -(-T // ADAPTIVE_BLOCK) * ADAPTIVE_BLOCK
        max_p = passes

        # 1) Prelude once over all (B, T) tokens
        stream_pre = _Stream(x, U[:s2 + 1], h_backbone.starts[:s2], *norms)
        prelude = []
        for j in range(s2):
            y = full[j](stream_pre.read(), ves, cos_sin, None)
            stream_pre.add(y)
            prelude.append(y)
        h_pre = stream_pre.read()  # (B, T, C)
        prelude_flat = [t.reshape(N, C) for t in prelude]
        x_flat = x.reshape(N, C)

        # Pure R=0 direct path evaluation (Prelude -> Coda)
        if max_p == 0:
            out_dir = self._run_coda_masked(full, U, x, prelude, None, None, None, ves, cos_sin)
            passes_t = torch.zeros(B, T, device=dev)
            object.__setattr__(self, "_rl_aux", dict(logp=None, passes=passes_t, direct_hidden=None))
            with torch.no_grad():
                hist = torch.zeros(self.max_passes + 1, device=dev)
                hist[0] = float(N)
                acc = torch.cat([torch.zeros(1, device=dev), torch.full((1,), float(N), device=dev), hist])
                object.__setattr__(self, "_rl_acc", acc if self._rl_acc is None else self._rl_acc + acc)
            return out_dir

        def decide(h: torch.Tensor, stage: int):
            idx_s = stage if self.halt_w.size(0) > 1 else 0
            # Detach h so noisy REINFORCE policy gradients train (halt_w, halt_b) ONLY and NEVER corrupt
            # Prelude/Core representations or MoE routing (Core gets 100% pure full-backprop LM gradients).
            raw = (F.rms_norm(h.detach().float(), (C,), eps=1e-6) * self.halt_w[idx_s].float()).sum(-1) * (C ** -0.5) + self.halt_b[idx_s].float()
            logit = raw + (raw.clamp(-4.0, 4.0) - raw).detach()
            more = torch.rand_like(logit) < torch.sigmoid(logit.detach())
            lp = torch.where(more, F.logsigmoid(logit), F.logsigmoid(-logit))
            return more, lp

        def split(more: torch.Tensor):
            n_more = int(more.sum())
            order = torch.argsort((~more).to(torch.int8), stable=True)
            return order[:n_more], order[n_more:]

        # Lazy compile dynamic gathered passes
        if self._compiled_pass_loop is None:
            torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
            object.__setattr__(self, "_compiled_pass1", torch.compile(self._gathered_pass1, dynamic=True))
            object.__setattr__(self, "_compiled_pass_loop", torch.compile(self._gathered_pass_loop, dynamic=True))

        fin_ids, fin_z, fin_h, fin_p = [], [], [], []
        logp = torch.zeros(N, device=dev)

        if self.min_passes == 0:
            # Stage 0: decide after Prelude whether to enter Core (p>=1) or skip straight to Coda (p=0)
            more0, lp0 = decide(h_pre.reshape(N, C), stage=0)
            logp = logp + lp0
            act, stop0 = split(more0)
            if stop0.numel():
                fin_ids.append(stop0)
                x_s0 = x_flat.index_select(0, stop0).unsqueeze(0).expand(J, -1, -1)
                fin_z.append(x_s0)
                fin_h.append(x_s0)
                fin_p.append(torch.zeros_like(stop0))

            # Allocate KV buffers & validity mask (False for p==0 tokens)
            kv_valid = torch.zeros(B, Tp, dtype=torch.bool, device=dev)
            k_buf, v_buf, state = {}, {}, None
            if act.numel():
                for j in range(s2, e2, 2):
                    blk = blocks[j]
                    k_buf[j] = x.new_zeros(B, Tp, blk.n_kv_head, blk.head_dim)
                    v_buf[j] = x.new_zeros(B, Tp, blk.n_kv_head, blk.head_dim)
                rows, pos = act // T, act % T
                kv_valid = kv_valid.index_put((rows, pos), torch.ones_like(rows, dtype=torch.bool))
                z1, state, k_buf, v_buf, h_end = self._compiled_pass1(
                    blocks, U, x_flat.index_select(0, act), [t.index_select(0, act) for t in prelude_flat],
                    k_buf, v_buf, kv_valid.view(-1), rows, pos, B, cos_sin
                )
                if max_p > 1:
                    more1, lp1 = decide(h_end, stage=1)
                    logp = logp.index_add(0, act, lp1)
                else:
                    more1 = torch.zeros_like(act, dtype=torch.bool)
                keep, drop = split(more1)
                if drop.numel():
                    fin_ids.append(act.index_select(0, drop))
                    fin_z.append(z1.index_select(1, drop))
                    fin_h.append(state[3][:, 0].index_select(1, drop))
                    fin_p.append(torch.ones_like(drop))
                act = act.index_select(0, keep)
                state = tuple(t.index_select(2, keep) for t in state)
            start_loop_p = 2
        else:
            # min_passes == 1: every token runs pass 1 densely via fast FlashAttention
            stream1 = _Stream(x, U[:e2 + 1], h_backbone.starts[:e2], *norms)
            for j in range(s2):
                stream1.read()
                stream1.add(prelude[j])
            z1_list, k_buf, v_buf = [], {}, {}
            for j in range(s2, e2):
                inp = stream1.read()
                if j % 2 == 0:
                    y, k_buf[j], v_buf[j] = full_kv[j](inp, ves, cos_sin)
                else:
                    y = full[j](inp, ves, cos_sin, None)
                stream1.add(y)
                z1_list.append(y.reshape(N, C))
            z1 = torch.stack(z1_list, dim=0)  # (J, N, C)
            h_end = stream1.read().reshape(N, C)
            state = self._infiloop_init(z1.unsqueeze(1))
            if max_p > 1:
                more1, lp1 = decide(h_end, stage=0)
                logp = logp + lp1
            else:
                more1 = torch.zeros(N, dtype=torch.bool, device=dev)
            act, stop1 = split(more1)
            if stop1.numel():
                fin_ids.append(stop1)
                fin_z.append(z1.index_select(1, stop1))
                fin_h.append(state[3][:, 0].index_select(1, stop1))
                fin_p.append(torch.ones_like(stop1))
            state = tuple(t.index_select(2, act) for t in state)
            kv_valid = torch.zeros(B, Tp, dtype=torch.bool, device=dev)
            kv_valid[:, :T] = True
            if act.numel():
                k_buf = {j: F.pad(k, (0, 0, 0, 0, 0, Tp - T)) for j, k in k_buf.items()}
                v_buf = {j: F.pad(v, (0, 0, 0, 0, 0, Tp - T)) for j, v in v_buf.items()}
            start_loop_p = 2

        # Gathered passes p = 2..max_p over still-looping tokens (carrying halted tokens' KV caches)
        kv_valid_flat = kv_valid.view(-1)
        for p in range(start_loop_p, max_p + 1):
            if not act.numel():
                break
            rows, pos = act // T, act % T
            z, state, k_buf, v_buf, h_end = self._compiled_pass_loop(
                blocks, U, x_flat.index_select(0, act), [t.index_select(0, act) for t in prelude_flat],
                state, k_buf, v_buf, kv_valid_flat, rows, pos, B, cos_sin
            )
            if p < max_p:
                more, lp = decide(h_end, stage=1)
                logp = logp.index_add(0, act, lp)
            else:
                more = torch.zeros_like(act, dtype=torch.bool)
            keep, drop = split(more)
            if drop.numel():
                fin_ids.append(act.index_select(0, drop))
                fin_z.append(z.index_select(1, drop))
                fin_h.append(state[3][:, 0].index_select(1, drop))
                fin_p.append(torch.full_like(drop, p))
            act = act.index_select(0, keep)
            state = tuple(t.index_select(2, keep) for t in state)

        # Scatter final Core outputs & streaming bank back to (J, B, T, C)
        order = torch.cat(fin_ids)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(order.numel(), device=dev)
        z_fin = torch.cat(fin_z, dim=1)[:, inv].view(J, B, T, C)
        h_fin = torch.cat(fin_h, dim=1)[:, inv].view(J, B, T, C)
        passes_t = torch.cat(fin_p)[inv].float().view(B, T)
        has_core = passes_t > 0.5

        # 2) Coda over all (B, T) tokens
        out = self._run_coda_masked(full, U, x, prelude, z_fin, h_fin, has_core, ves, cos_sin)

        # 3) Actual Prelude -> Coda direct path baseline (training only; G=1!)
        direct_hidden = None
        if self.training:
            if self.aux_direct > 0.0:
                # Calibrate Coda direct path (used when min_passes==1) without distorting Prelude
                direct_hidden = self._run_coda_masked(
                    full, U, x.detach(), [t.detach() for t in prelude], None, None, None, ves, cos_sin
                )
            else:
                with torch.no_grad():
                    direct_hidden = self._run_coda_masked(full, U, x, prelude, None, None, None, ves, cos_sin)

        object.__setattr__(self, "_rl_aux", dict(logp=logp.view(B, T), passes=passes_t, direct_hidden=direct_hidden))
        with torch.no_grad():
            hist = torch.zeros(self.max_passes + 1, device=dev).index_add_(
                0, passes_t.reshape(-1).long().clamp(max=self.max_passes), torch.ones(N, device=dev)
            )
            acc = torch.cat([passes_t.sum()[None], torch.full((1,), float(N), device=dev), hist])
            object.__setattr__(self, "_rl_acc", acc if self._rl_acc is None else self._rl_acc + acc)
        return out
