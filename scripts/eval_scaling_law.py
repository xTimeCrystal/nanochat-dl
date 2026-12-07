"""
Evaluate looped checkpoints across R=1..64 at full 9-digit precision with:
  1. Aggregate val bpb AND fixed R=1 difficulty-stratified bpb (bottom-50% easy, top-10% hard, top-1% hardest).
  2. Competing nonlinear fits on R >= 2 (and R >= 3):
       Exponential: L(R) = L_inf + Z * exp(-z * R)
       Power-Law:   L(R) = L_inf + A * R^(-alpha)
  3. Strict 9-digit monotonicity audit across all tested pass counts.
"""
import argparse
import math
import os
import time
import torch
import torch.distributed as dist


def fit_exp_and_power(rs: list[int], ys: list[float]):
    """Pure-Python nonlinear least squares comparing Exponential vs Power-Law fits.
    For fixed L_inf < min(ys):
      Exp: log(y - L_inf) = log(Z) - z * R      (closed-form OLS)
      Pow: log(y - L_inf) = log(A) - a * log(R) (closed-form OLS)
    Refines L_inf directly against linear-space BPB RMSE.
    """
    n = len(rs)
    assert n >= 4, "Need >= 4 R points for scaling-law fit"
    y_min = min(ys)
    y_span = max(ys) - y_min
    if y_span <= 0.0:
        return None, None

    def _ols_linear(xs, log_dy):
        mx = sum(xs) / n
        my = sum(log_dy) / n
        num = sum((x - mx) * (y - my) for x, y in zip(xs, log_dy))
        den = sum((x - mx) ** 2 for x in xs) + 1e-18
        slope = num / den
        intercept = my - slope * mx
        return math.exp(intercept), -slope

    def _fit_family(is_power: bool):
        xs = [math.log(r) for r in rs] if is_power else [float(r) for r in rs]
        best = None
        log_lo = math.log(max(1e-9, y_span * 1e-6))
        log_hi = math.log(max(1e-5, y_span * 20.0))
        grid = [math.exp(log_lo + (log_hi - log_lo) * i / 400.0) for i in range(401)]
        for delta in grid:
            l_inf = y_min - delta
            log_dy = [math.log(max(1e-15, y - l_inf)) for y in ys]
            amp, rate = _ols_linear(xs, log_dy)
            if rate <= 0.0:
                continue
            preds = [l_inf + amp * ((r ** (-rate)) if is_power else math.exp(-rate * r)) for r in rs]
            rmse = math.sqrt(sum((p - y) ** 2 for p, y in zip(preds, ys)) / n)
            if best is None or rmse < best["rmse"]:
                best = dict(l_inf=l_inf, amp=amp, rate=rate, rmse=rmse, preds=preds)
        if best is None:
            return None
        d0 = y_min - best["l_inf"]
        for scale_pow in range(-3, 0):
            step = 10.0 ** scale_pow
            improved = True
            while improved:
                improved = False
                for mult in (1.0 - step, 1.0 + step):
                    d_try = max(1e-10, d0 * mult)
                    l_inf = y_min - d_try
                    log_dy = [math.log(max(1e-15, y - l_inf)) for y in ys]
                    amp, rate = _ols_linear(xs, log_dy)
                    if rate <= 0.0:
                        continue
                    preds = [l_inf + amp * ((r ** (-rate)) if is_power else math.exp(-rate * r)) for r in rs]
                    rmse = math.sqrt(sum((p - y) ** 2 for p, y in zip(preds, ys)) / n)
                    if rmse < best["rmse"]:
                        best = dict(l_inf=l_inf, amp=amp, rate=rate, rmse=rmse, preds=preds)
                        d0 = d_try
                        improved = True
        return best

    return _fit_family(is_power=False), _fit_family(is_power=True)


def main():
    from nanochat.checkpoint_manager import build_model, find_last_step
    from nanochat.common import compute_init, compute_cleanup, print0
    from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
    from nanochat.tokenizer import get_token_bytes

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dirs", nargs="+", required=True)
    ap.add_argument("--r-list", type=str, default="1,2,3,4,6,8,12,16,24,32,64")
    ap.add_argument("--eval-tokens", type=int, default=8 * 524288, help="Tokens to evaluate (default 4.19M; 41943040 for full val)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=2048)
    args = ap.parse_args()

    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init("cuda")
    r_list = [int(x) for x in args.r_list.split(",") if x.strip()]
    assert 1 in r_list, "r_list must include 1 for fixed R=1 difficulty stratification"
    token_bytes = get_token_bytes(device=device)
    tokens_per_step = args.batch_size * args.seq_len * ddp_world_size
    eval_steps = max(1, args.eval_tokens // tokens_per_step)
    print0(f"Scaling-Law Eval: tokens={eval_steps * tokens_per_step:,} ({eval_steps} steps @ B={args.batch_size}x{ddp_world_size}, T={args.seq_len}), r_list={r_list}")

    step0 = find_last_step(args.ckpt_dirs[0])
    _, tok0, _ = build_model(args.ckpt_dirs[0], step0, device, phase="eval")
    vl = tokenizing_distributed_data_loader_bos_bestfit(tok0, args.batch_size, args.seq_len, split="val", device=device)
    batches = []
    for _ in range(eval_steps):
        batch = next(vl)
        batches.append((batch[0].cpu(), batch[1].cpu()))
    del vl
    torch.cuda.empty_cache()

    ln2 = math.log(2.0)

    for ckpt_dir in args.ckpt_dirs:
        name = os.path.basename(ckpt_dir.rstrip("/"))
        step = find_last_step(ckpt_dir)
        model, _, _ = build_model(ckpt_dir, step, device, phase="eval")
        model.transformer.wte.to(dtype=torch.bfloat16)
        model.eval()
        if getattr(model, "loop_trunk", None) is not None:
            model.loop_trunk.compile_blocks(model.transformer.h)
            object.__setattr__(model.loop_trunk, "_compiled_shape", (args.batch_size, args.seq_len))
        print0(f"\n==================== {name} (step={step}, mode={model.config.loop_mode}) ====================")

        r1_losses = []
        with torch.no_grad():
            for x_cpu, y_cpu in batches:
                x, y = x_cpu.to(device), y_cpu.to(device)
                l = model(x, targets=y, loss_reduction="none", loop_passes=1).view(-1).float()
                tb = token_bytes[y.view(-1)]
                valid = tb > 0
                r1_losses.append(l[valid].cpu())
        all_r1 = torch.cat(r1_losses)
        sub_r1 = all_r1[::max(1, all_r1.numel() // 2_000_000)]
        q50 = torch.quantile(sub_r1, 0.50).item()
        q90 = torch.quantile(sub_r1, 0.90).item()
        q99 = torch.quantile(sub_r1, 0.99).item()
        if ddp:
            qs = torch.tensor([q50, q90, q99], device=device)
            dist.all_reduce(qs, op=dist.ReduceOp.AVG)
            q50, q90, q99 = qs.tolist()
        print0(f"  Fixed R=1 loss quantiles: p50={q50:.4f}, p90={q90:.4f}, p99={q99:.4f}")

        results = {k: {} for k in ("all", "easy50", "hard10", "hard1")}
        with torch.no_grad():
            for r in r_list:
                t0 = time.time()
                sums = torch.zeros(8, dtype=torch.float64, device=device)
                for idx_b, (x_cpu, y_cpu) in enumerate(batches):
                    x, y = x_cpu.to(device), y_cpu.to(device)
                    l = model(x, targets=y, loss_reduction="none", loop_passes=r).view(-1).float()
                    tb = token_bytes[y.view(-1)]
                    valid = tb > 0
                    lv = l[valid].double()
                    bv = tb[valid].double()
                    r1v = r1_losses[idx_b].to(device)
                    m_easy, m_h10, m_h1 = r1v <= q50, r1v >= q90, r1v >= q99
                    sums[0] += lv.sum();         sums[1] += bv.sum()
                    sums[2] += lv[m_easy].sum(); sums[3] += bv[m_easy].sum()
                    sums[4] += lv[m_h10].sum();  sums[5] += bv[m_h10].sum()
                    sums[6] += lv[m_h1].sum();   sums[7] += bv[m_h1].sum()
                if ddp:
                    dist.all_reduce(sums, op=dist.ReduceOp.SUM)
                s = sums.cpu().tolist()
                b_all = s[0] / (ln2 * s[1])
                b_e50 = s[2] / (ln2 * s[3])
                b_h10 = s[4] / (ln2 * s[5])
                b_h1 = s[6] / (ln2 * s[7])
                results["all"][r], results["easy50"][r], results["hard10"][r], results["hard1"][r] = b_all, b_e50, b_h10, b_h1
                prev_r = r_list[r_list.index(r) - 1] if r_list.index(r) > 0 else None
                d_all = (b_all - results["all"][prev_r]) if prev_r is not None else 0.0
                print0(f"  R={r:2d} | all={b_all:.9f} (d={d_all:+.2e}) | easy50={b_e50:.6f} | hard10={b_h10:.6f} | hard1={b_h1:.6f}  [{time.time()-t0:.1f}s]")

        for bucket in ("all", "hard10", "hard1"):
            rs_fit = [r for r in r_list if r >= 2]
            ys_fit = [results[bucket][r] for r in rs_fit]
            mono = all(ys_fit[i + 1] < ys_fit[i] for i in range(len(ys_fit) - 1))
            first_up = next(((rs_fit[i], rs_fit[i + 1], ys_fit[i + 1] - ys_fit[i]) for i in range(len(ys_fit) - 1) if ys_fit[i + 1] >= ys_fit[i]), None)
            exp_f, pow_f = fit_exp_and_power(rs_fit, ys_fit)
            print0(f"\n  [{bucket}] Monotonic(R>=2)={mono}" + (f" (FIRST UPTICK {first_up[0]}->{first_up[1]}: {first_up[2]:+.3e})" if first_up else ""))
            if exp_f and pow_f:
                ratio = pow_f["rmse"] / (exp_f["rmse"] + 1e-18)
                winner = "POWER-LAW" if ratio < 0.95 else ("EXPONENTIAL" if ratio > 1.05 else "TIE")
                print0(f"    EXP (R>=2): L_inf={exp_f['l_inf']:.9f} Z={exp_f['amp']:.4e} z={exp_f['rate']:.4f} (1/z={1/exp_f['rate']:.2f}) RMSE={exp_f['rmse']:.3e}")
                print0(f"    POW (R>=2): L_inf={pow_f['l_inf']:.9f} A={pow_f['amp']:.4e} a={pow_f['rate']:.4f}               RMSE={pow_f['rmse']:.3e} | ratio={ratio:.3f} => {winner}")
            if len(rs_fit) >= 5:
                rs3 = [r for r in r_list if r >= 3]
                ys3 = [results[bucket][r] for r in rs3]
                e3, p3 = fit_exp_and_power(rs3, ys3)
                if e3 and p3:
                    r3 = p3["rmse"] / (e3["rmse"] + 1e-18)
                    w3 = "POWER-LAW" if r3 < 0.95 else ("EXPONENTIAL" if r3 > 1.05 else "TIE")
                    print0(f"    EXP (R>=3): L_inf={e3['l_inf']:.9f} z={e3['rate']:.4f} RMSE={e3['rmse']:.3e} | POW (R>=3): L_inf={p3['l_inf']:.9f} a={p3['rate']:.4f} RMSE={p3['rmse']:.3e} | ratio={r3:.3f} => {w3}")

        del model
        torch.cuda.empty_cache()

    compute_cleanup()


if __name__ == "__main__":
    main()
