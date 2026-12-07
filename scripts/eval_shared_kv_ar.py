"""
Autoregressive-Simulated Shared-KV Cache Evaluation for Clean Looped AttnRes Models.

Evaluates saved checkpoints on identical validation sequences under three KV-cache regimes:
  1. unshared     (R x KV): Standard parallel forward — each pass p uses its own K^(p), V^(p).
  2. pass0_shared (1 x KV): Pass 0 writes (K^(0), V^(0)); Passes p >= 1 reuse them read-only.
  3. ar_terminal  (1 x KV): True token-by-token autoregressive decode (t = 0 .. T-1) into a single
                            1x KV cache per Core layer. Past positions < t hold committed Pass-(R-1)
                            KV; during pass p = 0..R-1 for token t, slot t holds (k^(p)_t, v^(p)_t)
                            and q^(p)_t attends to [K^(R-1)_{0..t-1}, k^(p)_t]. After pass R-1,
                            slot t remains committed for all future tokens > t.
"""
import argparse
import math
import os
import time
import torch
import torch.nn.functional as F

from nanochat.common import COMPUTE_DTYPE
from nanochat.gpt import apply_rotary_emb, norm
from nanochat.flash_attention import flash_attn


def _routed_cpu(mlp, x: torch.Tensor) -> torch.Tensor:
    k, shape = mlp.num_experts_per_token, x.shape
    xf = x.reshape(-1, shape[-1])
    s = torch.sigmoid(mlp.router(xf).float())
    sel = (s + mlp.bias).topk(k, dim=1).indices
    g = s.gather(1, sel)
    p = g / g.sum(1, keepdim=True)
    xf32, fc, proj = xf.float(), mlp.e_fc.float(), mlp.e_proj.float()
    out = torch.zeros_like(xf32)
    for e in range(mlp.num_experts):
        tok_idx, slot_idx = (sel == e).nonzero(as_tuple=True)
        if tok_idx.numel() == 0:
            continue
        h = F.linear(xf32[tok_idx], fc[e])
        h = F.silu(h) if mlp.activation == "silu" else F.relu(h).square()
        h = h * p[tok_idx, slot_idx].unsqueeze(-1)
        out.index_add_(0, tok_idx, F.linear(h, proj[e]))
    return out.to(x.dtype).view(shape)


def _run_mlp(mlp, x: torch.Tensor) -> torch.Tensor:
    y = mlp.c_fc(x)
    y = F.silu(y) if mlp.activation == "silu" else F.relu(y).square()
    y = mlp.c_proj(y)
    if mlp.num_experts > 0:
        if x.is_cuda and x.dtype == torch.bfloat16:
            from nanochat.moe import routed
            y = y + routed(mlp, x)
        else:
            y = y + _routed_cpu(mlp, x)
    return y


def _attn_qkv(attn, x: torch.Tensor, ve, cos_sin):
    B, T, _ = x.shape
    q = attn.c_q(x).view(B, T, attn.n_head, attn.head_dim)
    k = attn.c_k(x).view(B, T, attn.n_kv_head, attn.head_dim)
    v = attn.c_v(x).view(B, T, attn.n_kv_head, attn.head_dim)
    if ve is not None:
        ve = ve.view(B, T, attn.n_kv_head, attn.head_dim)
        gate = 3 * torch.sigmoid(attn.ve_gate(x[..., :attn.ve_gate_channels]))
        v = v + gate.unsqueeze(-1) * ve
    cos, sin = cos_sin
    q = norm(apply_rotary_emb(q, cos, sin)) * 1.2
    k = norm(apply_rotary_emb(k, cos, sin)) * 1.2
    return q, k, v


def _attn_q_only(attn, x: torch.Tensor, cos_sin):
    B, T, _ = x.shape
    q = attn.c_q(x).view(B, T, attn.n_head, attn.head_dim)
    cos, sin = cos_sin
    return norm(apply_rotary_emb(q, cos, sin)) * 1.2


def _attn_parallel(attn, x: torch.Tensor, ve, cos_sin, reuse_kv=None, save_kv_out: dict | None = None):
    B, T, _ = x.shape
    if reuse_kv is not None:
        q = _attn_q_only(attn, x, cos_sin)
        k, v = reuse_kv
    else:
        q, k, v = _attn_qkv(attn, x, ve, cos_sin)
        if save_kv_out is not None:
            save_kv_out[attn.layer_idx] = (k, v)
    y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=attn.window_size)
    return attn.c_proj(y.contiguous().view(B, T, -1))


def _attn_single_step(attn, x_t: torch.Tensor, ve_t, cos_sin_t, k_buf: torch.Tensor, v_buf: torch.Tensor, t: int, write_kv: bool = True):
    B, _, _ = x_t.shape
    if write_kv:
        q, k, v = _attn_qkv(attn, x_t, ve_t, cos_sin_t)
        k_buf[:, t:t + 1].copy_(k)
        v_buf[:, t:t + 1].copy_(v)
    else:
        q = _attn_q_only(attn, x_t, cos_sin_t)
    w = attn.window_size[0]
    t_lo = 0 if (w < 0 or t + 1 <= w) else (t + 1 - w)
    ks = k_buf[:, t_lo:t + 1]
    vs = v_buf[:, t_lo:t + 1]
    # Expand GQA if needed
    if attn.n_kv_head != attn.n_head:
        rep = attn.n_head // attn.n_kv_head
        ks = ks.repeat_interleave(rep, dim=2)
        vs = vs.repeat_interleave(rep, dim=2)
    y = F.scaled_dot_product_attention(
        q.transpose(1, 2), ks.transpose(1, 2), vs.transpose(1, 2), is_causal=False
    ).transpose(1, 2)
    return attn.c_proj(y.contiguous().view(B, 1, -1))


def _attnres_read_list(srcs: list[torch.Tensor], u: torch.Tensor) -> torch.Tensor:
    if len(srcs) == 1:
        v0 = srcs[0]
        return F.rms_norm(v0.float(), (v0.size(-1),)).to(v0.dtype)
    C = srcs[0].size(-1)
    u32 = u.float()
    logits = [torch.matmul(F.rms_norm(v.float(), (C,)), u32) for v in srcs]
    w = torch.softmax(torch.stack(logits, dim=0), dim=0)
    h = torch.zeros_like(srcs[0], dtype=torch.float32)
    for k, v in enumerate(srcs):
        h.addcmul_(w[k].unsqueeze(-1), v.float())
    return F.rms_norm(h, (C,)).to(srcs[0].dtype)


def _mix_cross_eager(trunk, read_idx: int, h_self: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
    rel = read_idx - 2 * trunk.loop_start
    C = h_self.size(-1)
    if trunk._is_mh:
        H, hd = trunk.n_head, trunk.head_dim
        J = bank.size(0)
        b_shape = bank.shape[:-1] + (H, hd)
        b32 = bank.float().view(b_shape)
        k = F.rms_norm(b32, (hd,))
        q = trunk.cross_q[rel].float().view((1,) * (bank.ndim - 1) + (H, hd))
        logits = (k * q).sum(dim=-1)
        w = torch.softmax(logits, dim=0).unsqueeze(-1)
        h_cross = F.rms_norm((w * b32).sum(dim=0), (hd,))
        h_s = F.rms_norm(h_self.float(), (C,)).view(h_self.shape[:-1] + (H, hd))
        h_hat = F.rms_norm(h_s, (hd,))
        h_orth = h_cross - (h_cross * h_hat).mean(dim=-1, keepdim=True) * h_hat
        wg = trunk.cross_gate_w[rel].float().view((1,) * (h_self.ndim - 1) + (H, hd))
        bg = trunk.cross_gate_b[rel].float().view((1,) * (h_self.ndim - 1) + (H, 1))
        tok_g = 2.0 * torch.sigmoid((h_hat * wg).sum(dim=-1, keepdim=True) + bg)
        alpha = torch.tanh(trunk.cross_alpha[rel].float()).view((1,) * (h_self.ndim - 1) + (H, 1))
        return F.rms_norm((h_s + alpha * tok_g * h_orth).view(h_self.shape), (C,)).to(h_self.dtype)

    b32 = bank.float()
    k = F.rms_norm(b32, (C,))
    logits = torch.matmul(k, trunk.cross_q[rel].float())
    w = torch.softmax(logits, dim=0).unsqueeze(-1)
    h_cross = F.rms_norm((w * b32).sum(dim=0), (C,))
    h_hat = F.rms_norm(h_self.float(), (C,))
    wg = trunk.cross_gate_w[rel].float()
    bg = trunk.cross_gate_b[rel].float()
    tok_g = 2.0 * torch.sigmoid(torch.matmul(h_hat, wg).unsqueeze(-1) + bg)
    gate = torch.tanh(trunk.cross_alpha[rel].float()) * tok_g
    if trunk._is_rot:
        h_orth = h_cross - (h_cross * h_hat).mean(dim=-1, keepdim=True) * h_hat
        return F.rms_norm(h_hat + gate * h_orth, (C,)).to(h_self.dtype)
    return F.rms_norm(h_hat + gate * h_cross, (C,)).to(h_self.dtype)


def _infiloop_init_eager(trunk, z0: torch.Tensor):
    J = z0.size(0)
    C = z0.size(-1)
    if trunk._is_mh:
        H, hd = trunk.n_head, trunk.head_dim
        z32 = z0.float().view(z0.shape[:-1] + (H, hd))
        qv = trunk.infi_q.float().view((J,) + (1,) * (z0.ndim - 2) + (H, hd))
        s0 = (F.rms_norm(z32, (hd,)) * qv).sum(dim=-1)
        return s0, torch.ones_like(s0), z32, z0
    z32 = z0.float()
    qv = trunk.infi_q.float().view((J,) + (1,) * (z0.ndim - 2) + (C,))
    s0 = (F.rms_norm(z32, (C,)) * qv).sum(dim=-1)
    return s0, torch.ones_like(s0), z32, z0


def _infiloop_update_eager(trunk, z_t: torch.Tensor, m_prev, d_prev, n_prev, h_prev):
    J = z_t.size(0)
    C = z_t.size(-1)
    if trunk._is_mh:
        H, hd = trunk.n_head, trunk.head_dim
        z32 = z_t.float().view(z_t.shape[:-1] + (H, hd))
        zn = F.rms_norm(z32, (hd,))
        vs = (J,) + (1,) * (z_t.ndim - 2) + (H, hd)
        bs = (J,) + (1,) * (z_t.ndim - 2) + (H,)
        s_t = (zn * trunk.infi_q.float().view(vs)).sum(dim=-1)
        if trunk.decay_type == "none":
            lb = torch.zeros_like(s_t)
        elif trunk.decay_type == "static":
            lb = -(F.softplus(trunk.infi_b_beta.float().view(bs).expand_as(s_t)) + 1e-4)
        else:
            hn = F.rms_norm(h_prev.float().view(z_t.shape[:-1] + (H, hd)), (hd,))
            darg = (zn * trunk.infi_w_z.float().view(vs)).sum(dim=-1) + (hn * trunk.infi_w_h.float().view(vs)).sum(dim=-1) + trunk.infi_b_beta.float().view(bs)
            lb = -(F.softplus(darg) + 1e-4)
        md = m_prev + lb
        mn = torch.maximum(md, s_t)
        wo, wn = torch.exp(md - mn), torch.exp(s_t - mn)
        dn = wo * d_prev + wn
        nn_s = wo.unsqueeze(-1) * n_prev + wn.unsqueeze(-1) * z32
        return mn, dn, nn_s, (nn_s / dn.unsqueeze(-1)).view(z_t.shape).to(z_t.dtype)

    z32 = z_t.float()
    zn = F.rms_norm(z32, (C,))
    vs = (J,) + (1,) * (z_t.ndim - 2) + (C,)
    bs = (J,) + (1,) * (z_t.ndim - 2)
    s_t = (zn * trunk.infi_q.float().view(vs)).sum(dim=-1)
    if trunk.decay_type == "none":
        lb = torch.zeros_like(s_t)
    elif trunk.decay_type == "static":
        lb = -(F.softplus(trunk.infi_b_beta.float().view(bs).expand_as(s_t)) + 1e-4)
    else:
        hn = F.rms_norm(h_prev.float(), (C,))
        darg = (zn * trunk.infi_w_z.float().view(vs)).sum(dim=-1) + (hn * trunk.infi_w_h.float().view(vs)).sum(dim=-1) + trunk.infi_b_beta.float().view(bs)
        lb = -(F.softplus(darg) + 1e-4)
    md = m_prev + lb
    mn = torch.maximum(md, s_t)
    wo, wn = torch.exp(md - mn), torch.exp(s_t - mn)
    dn = wo * d_prev + wn
    nn_s = wo.unsqueeze(-1) * n_prev + wn.unsqueeze(-1) * z32
    return mn, dn, nn_s, (nn_s / dn.unsqueeze(-1)).to(z_t.dtype)


def _embed_and_smear(model, idx: torch.Tensor):
    x = model.transformer.wte(idx).to(COMPUTE_DTYPE)
    x = norm(x)
    gate = model.smear_lambda.to(x.dtype) * torch.sigmoid(model.smear_gate(x[:, 1:, :24]))
    x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
    ves = {int(i): ve(idx).to(x.dtype) for i, ve in model.value_embeds.items()}
    return x, ves


def _loss_from_hidden(model, h_out: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logits = model.lm_head(h_out)[..., :model.config.vocab_size].float()
    logits = 15.0 * torch.tanh(logits / 15.0)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1, reduction="none").view(targets.shape)


@torch.no_grad()
def forward_parallel_regime(model, idx: torch.Tensor, targets: torch.Tensor, R: int, regime: str) -> torch.Tensor:
    """Exact parallel forward for `unshared` (R x KV) or `pass0_shared` (1 x KV)."""
    assert regime in ("unshared", "pass0_shared")
    trunk = model.loop_trunk
    assert trunk is not None and not trunk._is_gs, "Parallel KV script currently supports Jacobi modes"
    B, T = idx.shape
    cos_sin = model.cos[:, :T], model.sin[:, :T]
    x, ves = _embed_and_smear(model, idx)
    blocks = model.transformer.h.blocks
    nb = len(blocks)
    s2, e2 = 2 * trunk.loop_start, 2 * trunk.loop_end
    U = F.pad(model.transformer.h.pseudo_queries.float(), (0, 0, 1, 0))

    # Prelude
    srcs_pre = [x]
    for j in range(s2):
        inp = _attnres_read_list(srcs_pre, U[j])
        if j % 2 == 0:
            y = _attn_parallel(blocks[j], inp, ves.get(blocks[j].layer_idx), cos_sin)
        else:
            y = _run_mlp(blocks[j], inp)
        srcs_pre.append(y)

    if R == 1:
        srcs = list(srcs_pre)
        for j in range(s2, nb):
            inp = _attnres_read_list(srcs, U[j])
            y = _attn_parallel(blocks[j], inp, ves.get(blocks[j].layer_idx), cos_sin) if j % 2 == 0 else _run_mlp(blocks[j], inp)
            srcs.append(y)
        return _loss_from_hidden(model, _attnres_read_list(srcs, U[nb]), targets)

    saved_kv = {} if regime == "pass0_shared" else None
    bank = m_st = d_st = n_st = h_cons = None
    for p in range(R):
        srcs = list(srcs_pre)
        core_outs = []
        for j in range(s2, e2):
            inp = _attnres_read_list(srcs, U[j])
            if p > 0:
                inp = _mix_cross_eager(trunk, j, inp, bank)
            if j % 2 == 0:
                li = blocks[j].layer_idx
                reuse = saved_kv[li] if (regime == "pass0_shared" and p > 0) else None
                save_d = saved_kv if (regime == "pass0_shared" and p == 0) else None
                y = _attn_parallel(blocks[j], inp, ves.get(li), cos_sin, reuse_kv=reuse, save_kv_out=save_d)
            else:
                y = _run_mlp(blocks[j], inp)
            srcs.append(y)
            core_outs.append(y)
        z_p = torch.stack(core_outs, dim=0)
        if trunk._is_infiloop:
            if p == 0:
                m_st, d_st, n_st, h_cons = _infiloop_init_eager(trunk, z_p)
            else:
                m_st, d_st, n_st, h_cons = _infiloop_update_eager(trunk, z_p, m_st, d_st, n_st, h_cons)
            bank = h_cons
        elif p < R - 1:
            bank = z_p
        if p == R - 1:
            for j in range(e2, nb):
                inp = _mix_cross_eager(trunk, j, _attnres_read_list(srcs, U[j]), bank)
                y = _attn_parallel(blocks[j], inp, ves.get(blocks[j].layer_idx), cos_sin) if j % 2 == 0 else _run_mlp(blocks[j], inp)
                srcs.append(y)
            h_out = _mix_cross_eager(trunk, nb, _attnres_read_list(srcs, U[nb]), bank)
            return _loss_from_hidden(model, h_out, targets)


@torch.no_grad()
def forward_ar_terminal(model, idx: torch.Tensor, targets: torch.Tensor, R: int, write_all_passes: bool = True) -> torch.Tensor:
    """True token-by-token AR simulation with 1x KV cache per Core layer.
    write_all_passes=True  -> `ar_terminal` (commits Pass-(R-1) KV for all future tokens > t).
    write_all_passes=False -> `ar_pass0` (commits Pass-0 KV; must match `pass0_shared` bit-for-bit).
    """
    trunk = model.loop_trunk
    assert trunk is not None and not trunk._is_gs
    B, T = idx.shape
    c = model.config
    cos_all, sin_all = model.cos[:, :T], model.sin[:, :T]
    x, ves = _embed_and_smear(model, idx)
    blocks = model.transformer.h.blocks
    nb = len(blocks)
    s2, e2 = 2 * trunk.loop_start, 2 * trunk.loop_end
    U = F.pad(model.transformer.h.pseudo_queries.float(), (0, 0, 1, 0))

    # Prelude is 1x causal (exact parallel precompute)
    srcs_pre = [x]
    for j in range(s2):
        inp = _attnres_read_list(srcs_pre, U[j])
        y = _attn_parallel(blocks[j], inp, ves.get(blocks[j].layer_idx), (cos_all, sin_all)) if j % 2 == 0 else _run_mlp(blocks[j], inp)
        srcs_pre.append(y)

    # Allocate 1x KV buffers for Core attention layers
    head_dim = c.n_embd // c.n_head
    k_bufs = {li: torch.empty(B, T, c.n_kv_head, head_dim, device=idx.device, dtype=x.dtype) for li in range(trunk.loop_start, trunk.loop_end)}
    v_bufs = {li: torch.empty(B, T, c.n_kv_head, head_dim, device=idx.device, dtype=x.dtype) for li in range(trunk.loop_start, trunk.loop_end)}

    # Token-by-token AR Core execution; store final pass Core outputs and bank for parallel Coda
    J = e2 - s2
    final_core_outs = [torch.empty(B, T, c.n_embd, device=idx.device, dtype=x.dtype) for _ in range(J)]
    final_bank = torch.empty(J, B, T, c.n_embd, device=idx.device, dtype=x.dtype)

    for t in range(T):
        cos_sin_t = (cos_all[:, t:t + 1], sin_all[:, t:t + 1])
        pre_t = [s[:, t:t + 1] for s in srcs_pre]
        bank = m_st = d_st = n_st = h_cons = None
        for p in range(R):
            srcs = list(pre_t)
            core_t = []
            for j in range(s2, e2):
                inp = _attnres_read_list(srcs, U[j])
                if p > 0:
                    inp = _mix_cross_eager(trunk, j, inp, bank)
                if j % 2 == 0:
                    li = blocks[j].layer_idx
                    ve_t = ves[li][:, t:t + 1] if li in ves else None
                    w_kv = write_all_passes or (p == 0)
                    y = _attn_single_step(blocks[j], inp, ve_t, cos_sin_t, k_bufs[li], v_bufs[li], t, write_kv=w_kv)
                else:
                    y = _run_mlp(blocks[j], inp)
                srcs.append(y)
                core_t.append(y)
            z_p = torch.stack(core_t, dim=0)
            if trunk._is_infiloop:
                if p == 0:
                    m_st, d_st, n_st, h_cons = _infiloop_init_eager(trunk, z_p)
                else:
                    m_st, d_st, n_st, h_cons = _infiloop_update_eager(trunk, z_p, m_st, d_st, n_st, h_cons)
                bank = h_cons
            elif p < R - 1:
                bank = z_p
            if p == R - 1:
                for m_idx in range(J):
                    final_core_outs[m_idx][:, t:t + 1].copy_(core_t[m_idx])
                final_bank[:, :, t:t + 1].copy_(bank)

    # Coda is strictly causal on final Core outputs & final bank (parallel exact)
    srcs = list(srcs_pre) + final_core_outs
    for j in range(e2, nb):
        inp = _mix_cross_eager(trunk, j, _attnres_read_list(srcs, U[j]), final_bank)
        y = _attn_parallel(blocks[j], inp, ves.get(blocks[j].layer_idx), (cos_all, sin_all)) if j % 2 == 0 else _run_mlp(blocks[j], inp)
        srcs.append(y)
    h_out = _mix_cross_eager(trunk, nb, _attnres_read_list(srcs, U[nb]), final_bank)
    return _loss_from_hidden(model, h_out, targets)


def main():
    from nanochat.checkpoint_manager import build_model, find_last_step
    from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
    from nanochat.tokenizer import get_token_bytes

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--r-list", type=str, default="2,4,8")
    ap.add_argument("--regimes", type=str, default="unshared,pass0_shared,ar_terminal")
    ap.add_argument("--num-seqs", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=2048)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    step = find_last_step(args.ckpt_dir)
    model, tok, _ = build_model(args.ckpt_dir, step, device, phase="eval")
    model.transformer.wte.to(dtype=COMPUTE_DTYPE)
    model.eval()
    token_bytes = get_token_bytes(device=device)
    vl = tokenizing_distributed_data_loader_bos_bestfit(tok, args.batch_size, args.seq_len, split="val", device=device)
    n_batches = max(1, args.num_seqs // args.batch_size)
    batches = [(b[0].cpu(), b[1].cpu()) for b in (next(vl) for _ in range(n_batches))]
    del vl

    r_list = [int(x) for x in args.r_list.split(",") if x.strip()]
    regimes = [x.strip() for x in args.regimes.split(",") if x.strip()]
    buckets = [(0, 64), (64, 256), (256, 1024), (1024, args.seq_len)]
    ln2 = math.log(2.0)

    print(f"Shared-KV AR Eval: {os.path.basename(args.ckpt_dir.rstrip('/'))} (step={step}, mode={model.config.loop_mode}), seqs={n_batches * args.batch_size} x T={args.seq_len}")
    for R in r_list:
        for reg in regimes:
            t0 = time.time()
            tot_nats = tot_bytes = 0.0
            b_nats = [0.0] * len(buckets)
            b_bytes = [0.0] * len(buckets)
            for x_cpu, y_cpu in batches:
                x, y = x_cpu.to(device), y_cpu.to(device)
                if reg in ("unshared", "pass0_shared"):
                    losses = forward_parallel_regime(model, x, y, R, reg)
                elif reg == "ar_terminal":
                    losses = forward_ar_terminal(model, x, y, R, write_all_passes=True)
                elif reg == "ar_pass0":
                    losses = forward_ar_terminal(model, x, y, R, write_all_passes=False)
                else:
                    raise ValueError(f"Unknown regime {reg}")
                tb = token_bytes[y]
                valid = tb > 0
                tot_nats += losses[valid].double().sum().item()
                tot_bytes += tb[valid].double().sum().item()
                for bi, (lo, hi) in enumerate(buckets):
                    if lo >= losses.size(1):
                        continue
                    sl_l, sl_tb = losses[:, lo:hi], tb[:, lo:hi]
                    m = sl_tb > 0
                    b_nats[bi] += sl_l[m].double().sum().item()
                    b_bytes[bi] += sl_tb[m].double().sum().item()
            bpb = tot_nats / (ln2 * tot_bytes)
            b_str = " | ".join(f"{lo}..{hi-1}:{b_nats[bi]/(ln2*max(b_bytes[bi],1)):.5f}" for bi, (lo, hi) in enumerate(buckets) if b_bytes[bi] > 0)
            print(f"  R={R:2d} | {reg:12s} | bpb={bpb:.6f} | {b_str} [{time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
