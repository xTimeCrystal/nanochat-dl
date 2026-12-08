"""infiloop_adaptive (nanochat/loop_trunk.py): the gathered passes against a dense reference.

The reference runs every token through every pass and freezes a token after its last one: its Core outputs, its bank
and its keys/values stay those of its last pass. With the pass counts the gathered run sampled, both must give the same
output, the same log-probabilities of the decisions and the same gradients. Needs CUDA (the AttnRes and MoE kernels).
"""
import contextlib

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from nanochat.gpt import GPT, GPTConfig, discounted_suffix_sum, norm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def tiny(max_passes=6, rollouts=1, T=256, seed=0, experts=(2, 2)):
    # experts (E, k): the comparisons route every token to all experts, as a top-k flip under rounding differences
    # moves a token's state by a step (the gathered and dense runs round differently), which no tolerance absorbs
    cfg = GPTConfig(sequence_len=T, vocab_size=512, n_layer=4, n_head=2, n_kv_head=2, n_embd=256, window_pattern="L",
                    attn_res=True, shared_intermediate_size=512, num_experts=experts[0], num_experts_per_token=experts[1],
                    moe_intermediate_size=64, loop_mode="infiloop_adaptive", loop_start=1, loop_end=3, loop_deq_grad=0,
                    loop_max_passes=max_passes, loop_target_passes=2.0, loop_rollouts=rollouts)
    torch.manual_seed(seed)
    with torch.device("cuda"):
        m = GPT(cfg)
    m.init_weights()
    with torch.no_grad():  # weights away from init (zero projections, queries and gates would make the test vacuous)
        for name, p in m.named_parameters():
            if name.endswith("halt_b") or name.endswith("wte.weight"):
                continue
            if name.startswith("loop_trunk."):  # loop vectors: O(1) logits against RMS-normed states; alphas well open
                p.normal_(0.0, 1.0 if name.endswith("cross_alpha") else 0.1)
            else:
                p.normal_(0.0, 0.05 if p.dim() >= 2 else 0.5)
    return m


def embed(m, idx):
    x = norm(m.transformer.wte(idx).to(torch.bfloat16))
    gate = m.smear_lambda.to(x.dtype) * torch.sigmoid(m.smear_gate(x[:, 1:, :24]))
    return torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)


def reference(m, idx, n_pass, math_attn=False):
    """Dense run with the given per-token pass counts n_pass (B, T): (trunk output, summed log-probs of the decisions).
    math_attn: the later passes' attention by SDPA's math kernel (the same function, rounded differently)."""
    from nanochat.attn_res import _Stream
    tr, h = m.loop_trunk, m.transformer.h
    blocks = h.blocks
    nb, s2, e2 = len(blocks), 2 * tr.loop_start, 2 * tr.loop_end
    J = e2 - s2
    U = F.pad(h.pseudo_queries.float(), (0, 0, 1, 0))
    norms = (h.norm_input, h.norm_keys, h.norm_output)
    x = embed(m, idx)
    B, T, C = x.shape
    cos_sin = (m.cos[:, :T], m.sin[:, :T])
    P = int(n_pass.max())

    def logit(hh):
        return (F.rms_norm(hh.float(), (C,)) * tr.halt_w.float()).sum(-1) + tr.halt_b.float()

    def decision_logp(lg, p):  # continue if the token runs pass p + 1; nothing after its last pass or at the cap
        cont = n_pass > p
        lp = torch.where(cont, F.logsigmoid(lg), F.logsigmoid(-lg))
        return torch.where(n_pass >= p, lp, 0.0) * (p < tr.max_passes)

    st = _Stream(x, U[:e2 + 1], h.starts[:e2], *norms)
    pre = []
    for j in range(s2):
        y = blocks[j](st.read(), {}, cos_sin, None)
        st.add(y)
        pre.append(y)
    K, V, zs = {}, {}, []
    for j in range(s2, e2):
        inp = st.read()
        if j % 2 == 0:
            y, K[j], V[j] = blocks[j].forward_kv(inp, {}, cos_sin)
        else:
            y = blocks[j](inp, {}, cos_sin, None)
        st.add(y)
        zs.append(y)
    logp = decision_logp(logit(st.read()), 1)
    z_fin = torch.stack(zs, 0)
    state = tr._infiloop_init(z_fin)
    for p in range(2, P + 1):
        act = n_pass >= p
        st = _Stream(x, U[:e2 + 1], h.starts[:e2], *norms)
        for j in range(s2):
            st.read()
            st.add(pre[j])
        zs = []
        for j in range(s2, e2):
            inp = tr._mix_cross(j, st.read(), state[3])
            if j % 2 == 0:
                attn = blocks[j]
                q, k, v = attn._qkv(inp, None, *cos_sin)
                K[j] = torch.where(act[..., None, None], k, K[j])
                V[j] = torch.where(act[..., None, None], v, V[j])
                W, i = attn.window_size[0], torch.arange(T, device=idx.device)  # causal, within the layer's window
                allowed = (i[None] <= i[:, None]) & ((W < 0) | (i[None] >= i[:, None] - W))
                with sdpa_kernel(SDPBackend.MATH) if math_attn else contextlib.nullcontext():
                    yh = F.scaled_dot_product_attention(q.transpose(1, 2), K[j].transpose(1, 2), V[j].transpose(1, 2), attn_mask=allowed)
                y = attn.c_proj(yh.transpose(1, 2).reshape(B, T, C))
            else:
                y = blocks[j](inp, {}, cos_sin, None)
            st.add(y)
            zs.append(y)
        z_new = torch.stack(zs, 0)
        new = tr._infiloop_update(z_new, *state)[:4]
        state = tuple(torch.where(act.view(1, B, T, *([1] * (t.dim() - 3))), a, t) for a, t in zip(new, state))
        z_fin = torch.where(act[None, ..., None], z_new, z_fin)
        logp = logp + decision_logp(logit(st.read()), p)
    st = _Stream(x, U, h.starts, *norms)
    for j in range(s2):
        st.read()
        st.add(pre[j])
    for jj in range(J):
        st.read()
        st.add(z_fin[jj])
    return tr._run_coda(st, blocks, e2, nb, {}, cos_sin, state[3]), logp


def gathered(m, idx, max_passes):
    x = embed(m, idx)
    T = x.shape[1]
    out = m.loop_trunk(m.transformer.h, x, {}, (m.cos[:, :T], m.sin[:, :T]), None, passes=max_passes, rollouts=1)
    return out, m.loop_trunk._adaptive_aux


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


# ~2 passes; most tokens to the cap; T not whole blocks; T past the attention window (the training length, as in CORE)
@pytest.mark.parametrize("bias,T,seq", [(0.0, 256, 256), (3.0, 256, 256), (0.0, 200, 256), (0.0, 200, 128)])
def test_gathered_matches_dense_reference(bias, T, seq):
    m = tiny(max_passes=6, T=seq).eval()
    with torch.no_grad():
        m.loop_trunk.halt_b.fill_(bias)
    idx = torch.randint(0, 512, (3, T), device="cuda")
    torch.manual_seed(1)
    with torch.no_grad():  # as in the evaluations (the gradient test below runs with autograd)
        out, aux = gathered(m, idx, 6)
        n_pass = aux["passes"][0].long()
        assert 1 <= n_pass.min() and n_pass.max() <= 6 and len(n_pass.unique()) > 2  # the passes really differ
        ref_out, ref_logp = reference(m, idx, n_pass)
    assert rel(out, ref_out) < 2e-2, rel(out, ref_out)
    d = (aux["logp"][0] - ref_logp).abs()  # bf16 rounding of a ~1.6-scale halting logit: a few hundredths at most
    assert d.max() < 0.1 and d.mean() < 5e-3, (d.max(), d.mean())


@pytest.mark.parametrize("bias", [0.0, 20.0])  # mixed pass counts; every token to the cap (nothing frozen)
def test_gradients_match_dense_reference(bias):
    # This random-weight loop amplifies rounding: the reference with another attention kernel in the later passes (two
    # correct bf16 implementations of the same function; where the kernels' backward sums in a nondeterministic order, two
    # runs of one reference also differ, by 10-15 %) differs from it by a few percent in the gradients. The gathered run
    # must sit at that floor, not above it.
    m = tiny(max_passes=5).eval()
    with torch.no_grad():
        m.loop_trunk.halt_b.fill_(bias)
    idx = torch.randint(0, 512, (2, 256), device="cuda")
    torch.manual_seed(2)
    out, aux = gathered(m, idx, 5)
    n_pass = aux["passes"][0].long()
    w = torch.randn_like(out, dtype=torch.float32)

    def grads(o, lp):
        m.zero_grad(set_to_none=True)
        ((o.float() * w).sum() + lp.sum()).backward()
        return {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}

    def dist(a, b):
        return (sum(((a[k] - b[k]).norm() ** 2).item() for k in b) / sum((b[k].norm() ** 2).item() for k in b)) ** 0.5

    g_gat = grads(out, aux["logp"])
    g_ref = grads(*reference(m, idx, n_pass))
    g_ref2 = grads(*reference(m, idx, n_pass, math_attn=True))
    assert g_gat.keys() == g_ref.keys()
    assert dist(g_gat, g_ref) < 1.5 * dist(g_ref2, g_ref) + 0.02, (dist(g_gat, g_ref), dist(g_ref2, g_ref))


def test_causal():
    m = tiny(max_passes=6).eval()
    idx = torch.randint(0, 512, (2, 256), device="cuda")
    torch.manual_seed(3)
    out, aux = gathered(m, idx, 6)
    idx2 = idx.clone()
    idx2[:, 200:] = torch.randint(0, 512, (2, 56), device="cuda")
    ref2, _ = reference(m, idx2, aux["passes"][0].long())  # the same decisions on the first 200 tokens
    assert rel(out[:, :200], ref2[:, :200]) < 2e-2


def test_training_step_rollouts():
    m = tiny(max_passes=8, rollouts=2, experts=(8, 2)).train()
    with torch.no_grad():  # the halting readout as initialised: every token continues with the budget's probability
        m.loop_trunk.halt_w.zero_()
    idx = torch.randint(0, 512, (2, 256), device="cuda")
    loss = m(idx, idx.roll(-1, 1))
    aux = m.loop_trunk._adaptive_aux
    assert aux["logp"].shape == (2, 2, 256) and torch.isfinite(loss)
    loss.backward()
    assert m.loop_trunk.halt_w.grad.norm() > 0 and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    acc = m.loop_trunk.pop_adaptive_stats()
    assert acc[1].item() == 2 * 2 * 256 and abs(acc[0].item() / acc[1].item() - 2.0) < 0.3  # starts at the budget


def test_discounted_suffix_sum():
    x = torch.rand(3, 300, dtype=torch.float64)
    ref = torch.stack([sum(0.9 ** (u - t) * x[:, u] for u in range(t, 300)) for t in range(300)], -1)
    assert torch.allclose(discounted_suffix_sum(x, 0.9), ref, atol=1e-6)
