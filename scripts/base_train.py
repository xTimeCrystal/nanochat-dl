"""
Train model. From root directory of the project, run as:

python -m scripts.base_train --run=<name>

or distributed as:

torchrun --nproc_per_node=8 -m scripts.base_train -- --run=<name>

If you are only on CPU/Macbook, you'll want to train a much much smaller LLM. Example:
python -m scripts.base_train --depth=4 --max-seq-len=512 --device-batch-size=1 --total-batch-size=512 --num-iterations=20 --run=<name>
"""

import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import gc
import json
import time
import math
import argparse
from dataclasses import asdict
from contextlib import contextmanager

import wandb
import torch
import torch.distributed as dist

from nanochat.gpt import GPT, GPTConfig, Linear
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit, tokenizing_distributed_data_loader_with_state_bos_bestfit
from nanochat.common import compute_init, compute_cleanup, print0, DummyWandb, print_banner, get_base_dir, autodetect_device_type, get_peak_flops, COMPUTE_DTYPE, COMPUTE_DTYPE_REASON, is_ddp_initialized
from nanochat.tokenizer import get_tokenizer, get_token_bytes
from nanochat.checkpoint_manager import save_checkpoint, load_checkpoint
from nanochat.loss_eval import evaluate_bpb
from nanochat.engine import Engine
from nanochat.flash_attention import HAS_FA3
from scripts.base_eval import evaluate_core
print_banner()

# -----------------------------------------------------------------------------
# CLI arguments
parser = argparse.ArgumentParser(description="Pretrain base model")
# Logging
parser.add_argument("--run", type=str, default="dummy", help="wandb run name (required: a run not logged to wandb INVALIDATES THE RUN)")
parser.add_argument("--wandb-project", type=str, default="nanochat", help="wandb project to log the run to")
# Runtime
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
# FP8 training
parser.add_argument("--fp8", action="store_true", help="enable FP8 training (requires H100+ GPU)")
parser.add_argument("--fp8-recipe", type=str, default="tensorwise", choices=["rowwise", "tensorwise"], help="FP8 scaling recipe: tensorwise (faster, recommended) or rowwise (more accurate but slower)")
# Model architecture
parser.add_argument("--depth", type=int, default=20, help="depth of the Transformer model")
parser.add_argument("--aspect-ratio", type=int, default=64, help="model_dim = depth * aspect_ratio")
parser.add_argument("--head-dim", type=int, default=128, help="target head dimension for attention")
parser.add_argument("--max-seq-len", type=int, default=2048, help="max context length")
parser.add_argument("--num-experts", type=int, default=0, help="routed experts per MLP (0 = the dense MLP); with it, set the three below")
parser.add_argument("--num-experts-per-token", type=int, default=None, help="routed experts a token goes through")
parser.add_argument("--moe-intermediate-size", type=int, default=None, help="hidden width of one routed expert")
parser.add_argument("--shared-intermediate-size", type=int, default=None, help="hidden width of the shared part, which every token goes through")
parser.add_argument("--window-pattern", type=str, default="SSSL", help="sliding window pattern tiled across layers: L=full, S=half context (e.g. 'SSL')")
parser.add_argument("--attn-res", action="store_true", help="Attention Residuals: every sublayer reads a softmax-over-depth mixture of all earlier outputs instead of a residual stream")
parser.add_argument("--value-embeds", action=argparse.BooleanOptionalAction, default=False, help="value embeddings (ResFormer): a gated token embedding added to the values of alternating layers")
# Looped Attention Residuals (InfiLoop)
parser.add_argument("--loop-mode", type=str, default="", choices=["", "infiloop_salpha_rot", "infiloop_rot", "infiloop_mh", "infiloop_gated", "cross_gated", "infiloop_gs", "infiloop_rl"], help="Looped AttnRes trunk mode (empty = disabled)")
parser.add_argument("--loop-min-passes", type=int, default=0, choices=[0, 1], help="infiloop_rl: 0 = allow Prelude->Coda skip; 1 = every token runs pass 1")
parser.add_argument("--loop-max-passes", type=int, default=16, help="infiloop_rl: per-token Core pass cap")
parser.add_argument("--loop-target-passes", type=float, default=1.0, help="infiloop_rl: equality-constrained target mean Core passes per token")
parser.add_argument("--loop-gamma", type=float, default=0.95, help="infiloop_rl: per-token discount factor in REINFORCE return")
parser.add_argument("--loop-dual-lr", type=float, default=0.02, help="infiloop_rl: step size for signed equality dual ascent on pass cost")
parser.add_argument("--loop-aux-direct", type=float, default=0.0, help="infiloop_rl: optional aux CE weight on detached-Prelude direct path (for min_passes=1)")
parser.add_argument("--loop-layers", type=str, default="", help="Core layer slice start:end (e.g. '1:5' for 6L 1:4:1, '1:8' for 9L 1:7:1)")
parser.add_argument("--loop-passes", type=str, default="1:5:2", help="Colon-separated sampling weights for Core passes R=1,2,3,...")
parser.add_argument("--loop-start-frac", type=float, default=0.0, help="Curriculum fraction of target FLOPs spent at R=1 before enabling looping")
parser.add_argument("--loop-deq-grad", type=int, default=1, help="0 = full BPTT; k > 0 = 1-step/k-step implicit diff through terminal k passes")
parser.add_argument("--loop-eval-r", type=int, default=4, help="Default test-time passes R for periodic eval & CORE")
parser.add_argument("--loop-beta-init", type=float, default=0.55, help="Initial per-pass InfiLoop decay beta_0 in (0, 1)")
parser.add_argument("--loop-decay-type", type=str, default="dynamic", choices=["dynamic", "static", "none"], help="InfiLoop decay gate type")
parser.add_argument("--loop-mh-logspace", action="store_true", help="Log-spaced [0.30..0.96] per-head decay init for infiloop_mh ablation")
parser.add_argument("--loop-lr", type=float, default=0.02, help="AdamW learning rate for loop trunk parameters")
parser.add_argument("--fix-wd-horizon", action="store_true", help="scale WD by actual total_tokens instead of 12*scaling_params when --target-flops or --num-iterations is given")
parser.add_argument("--seed", type=int, default=42, help="Random seed for weight initialization")
# Training horizon (only one used, in order of precedence)
parser.add_argument("--num-iterations", type=int, default=-1, help="explicit number of optimization steps (-1 = disable)")
parser.add_argument("--target-flops", type=float, default=-1.0, help="calculate num_iterations to reach target_flops (-1 = disable)")
parser.add_argument("--target-param-data-ratio", type=float, default=12, help="calculate num_iterations to maintain data:param ratio (Chinchilla=20, -1 = disable)")
# Optimization
parser.add_argument("--device-batch-size", type=int, default=32, help="per-device batch size. good number to reduce to 16,8,4,... if you OOM on VRAM.")
parser.add_argument("--total-batch-size", type=int, default=-1, help="total batch size in tokens. decent numbers are e.g. 524288. (-1 = auto-compute optimal)")
parser.add_argument("--embedding-lr", type=float, default=0.3, help="learning rate for embedding parameters (Adam)")
parser.add_argument("--unembedding-lr", type=float, default=0.008, help="learning rate for unembedding parameters (Adam)")
parser.add_argument("--weight-decay", type=float, default=0.28, help="cautious weight decay for the Muon optimizer (for weights)")
parser.add_argument("--matrix-lr", type=float, default=0.02, help="learning rate for matrix parameters (Muon)")
parser.add_argument("--scalar-lr", type=float, default=0.5, help="learning rate for scalars (resid_lambdas, x0_lambdas)")
parser.add_argument("--warmup-steps", type=int, default=40, help="number of steps for LR warmup")
parser.add_argument("--warmdown-ratio", type=float, default=0.65, help="ratio of iterations for LR warmdown")
parser.add_argument("--final-lr-frac", type=float, default=0.05, help="final LR as fraction of initial LR")
parser.add_argument("--resume-from-step", type=int, default=-1, help="resume training from this step (-1 = disable)")
# Evaluation
parser.add_argument("--eval-every", type=int, default=250, help="evaluate val bpb every N steps (-1 = disable)")
parser.add_argument("--eval-tokens", type=int, default=80*524288, help="number of tokens to evaluate val loss on")
parser.add_argument("--core-metric-every", type=int, default=250, help="evaluate CORE metric every N steps (-1 = disable)")
parser.add_argument("--core-metric-max-per-task", type=int, default=500, help="examples per task for CORE metric")
parser.add_argument("--sample-every", type=int, default=2000, help="sample from model every N steps (-1 = disable)")
parser.add_argument("--save-every", type=int, default=-1, help="save checkpoints every N steps (-1 = only at end)")
# Output
parser.add_argument("--model-tag", type=str, default=None, help="override model tag for checkpoint directory name")
args = parser.parse_args()
user_config = vars(args).copy()  # for logging
# A run evaluated on less than the default evaluation is not comparable to any other run: reducing an evaluation or
# disabling it (the validation loss, the CORE metric) INVALIDATES THE RUN. Do not do either, least of all to save time.
weakened = {"eval_tokens": args.eval_tokens < parser.get_default("eval_tokens"), "eval_every": args.eval_every <= 0, # (<= 0: disabled)
            "core_metric_max_per_task": 0 <= args.core_metric_max_per_task < parser.get_default("core_metric_max_per_task"), # (< 0: every example)
            "core_metric_every": args.core_metric_every <= 0}
for name, bad in weakened.items():
    if bad:
        raise ValueError(f"--{name.replace('_', '-')}={getattr(args, name)} reduces or disables an evaluation: this INVALIDATES THE RUN")
# Every run is logged to wandb, online: a run that is not (no --run, or wandb offline or disabled) INVALIDATES THE RUN.
if args.run == "dummy":
    raise ValueError("--run=dummy: the run is not logged to wandb: this INVALIDATES THE RUN (give it a name)")
# -----------------------------------------------------------------------------
# Compute init and wandb logging

device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0 # this process will do logging, checkpointing etc.
synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0
if device_type == "cuda":
    gpu_device_name = torch.cuda.get_device_name(0)
    gpu_peak_flops = get_peak_flops(gpu_device_name)
    print0(f"GPU: {gpu_device_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
else:
    gpu_peak_flops = float('inf')  # MFU not meaningful for CPU/MPS
print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE} ({COMPUTE_DTYPE_REASON})")

# wandb logging init
use_dummy_wandb = args.run == "dummy" or not master_process
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project=args.wandb_project, name=args.run, config=user_config)
if master_process and (wandb_run.offline or wandb_run.disabled): # (e.g. WANDB_MODE=offline)
    raise ValueError(f"wandb logs {wandb_run.settings.mode}, not online: this INVALIDATES THE RUN")
# every wandb_run.log passes step=step: wandb's x-axis is then the training step, not the count of log calls

# Flash Attention status
from nanochat.flash_attention import USE_FA3
using_fa3 = USE_FA3
if using_fa3:
    print0("✓ Using Flash Attention 3: efficient, new and awesome.")
else:
    print0("!" * 80)
    if HAS_FA3 and COMPUTE_DTYPE != torch.bfloat16:
        print0(f"WARNING: Flash Attention 3 only supports bf16, but COMPUTE_DTYPE={COMPUTE_DTYPE}. Using PyTorch SDPA fallback")
    else:
        print0("WARNING: Flash Attention 3 not available, using PyTorch SDPA fallback")
    print0("WARNING: Training will be less efficient without FA3")
    if args.window_pattern != "L":
        print0(f"WARNING: SDPA has no support for sliding window attention (window_pattern='{args.window_pattern}'). Your GPU utilization will be terrible.")
        print0("WARNING: Recommend using --window-pattern L for full context attention without alternating sliding window patterns.")
    print0("!" * 80)

# -----------------------------------------------------------------------------
# Tokenizer will be useful for evaluation and also we need the vocab size to init the model
tokenizer = get_tokenizer()
token_bytes = get_token_bytes(device=device)
vocab_size = tokenizer.get_vocab_size()
print0(f"Vocab size: {vocab_size:,}")

# -----------------------------------------------------------------------------
# Initialize the Model

def build_model_meta(depth, dense=False, aspect_ratio=None):
    """Build a model on meta device for a given depth (shapes/dtypes only, no data). dense: with the dense MLP whatever the flags."""
    # Model dim is nudged up to nearest multiple of head_dim for clean division
    # (FA3 requires head_dim divisible by 8, and this guarantees head_dim == args.head_dim exactly)
    ar = args.aspect_ratio if aspect_ratio is None else aspect_ratio
    base_dim = depth * ar
    model_dim = ((base_dim + args.head_dim - 1) // args.head_dim) * args.head_dim
    num_heads = model_dim // args.head_dim
    mlp = dict(shared_intermediate_size=4 * model_dim) # the dense MLP
    if args.num_experts > 0 and not dense: # every size as given: no defaults
        mlp = dict(shared_intermediate_size=args.shared_intermediate_size, num_experts=args.num_experts,
                   num_experts_per_token=args.num_experts_per_token, moe_intermediate_size=args.moe_intermediate_size)
        assert None not in mlp.values(), "--num-experts needs --num-experts-per-token, --moe-intermediate-size, --shared-intermediate-size"
        # the MoE sweep's shape (Nov 2026, d4-d16): shared width 2D, routed experts D/4 wide (at fixed total params the best
        # routed width is D/3.3, pooled; a shared width of 0 to 2D is within run noise, 3D is worse)
        assert args.shared_intermediate_size == 2 * model_dim and args.moe_intermediate_size == model_dim // 4, (
            f"MoE shape: --shared-intermediate-size must be 2D = {2 * model_dim} (got {args.shared_intermediate_size}) "
            f"and --moe-intermediate-size D/4 = {model_dim // 4} (got {args.moe_intermediate_size})")
    loop_cfg = {}
    if args.loop_mode and not dense:
        assert args.loop_layers and ":" in args.loop_layers, "--loop-mode requires --loop-layers=start:end"
        ls, le = (int(v) for v in args.loop_layers.split(":"))
        loop_cfg = dict(
            loop_mode=args.loop_mode, loop_start=ls, loop_end=le,
            loop_deq_grad=args.loop_deq_grad, loop_eval_r=args.loop_eval_r,
            loop_beta_init=args.loop_beta_init, loop_decay_type=args.loop_decay_type,
            loop_mh_logspace=args.loop_mh_logspace,
            loop_min_passes=args.loop_min_passes, loop_max_passes=args.loop_max_passes,
            loop_target_passes=args.loop_target_passes, loop_gamma=args.loop_gamma,
            loop_aux_direct=args.loop_aux_direct,
        )
    config = GPTConfig(
        sequence_len=args.max_seq_len, vocab_size=vocab_size,
        n_layer=depth, n_head=num_heads, n_kv_head=num_heads, n_embd=model_dim,
        window_pattern=args.window_pattern, value_embeds=args.value_embeds, attn_res=(args.attn_res and not dense),
        **mlp, **loop_cfg,
    )
    with torch.device("meta"):
        model_meta = GPT(config)
    return model_meta

# Build the model, move to device, init the weights
torch.manual_seed(args.seed)
if device_type == "cuda":
    torch.cuda.manual_seed_all(args.seed)
model = build_model_meta(args.depth) # 1) Build on meta device (only shapes/dtypes, no data)
model_config = model.config
model_config_kwargs = asdict(model_config)
print0(f"Model config:\n{json.dumps(model_config_kwargs, indent=2)}")
model.to_empty(device=device) # 2) All tensors get storage on target device but with uninitialized (garbage) data
model.init_weights() # 3) All tensors get initialized

# If we are resuming, overwrite the model parameters with those of the checkpoint
base_dir = get_base_dir()
output_dirname = args.model_tag if args.model_tag else f"d{args.depth}" # e.g. d12
checkpoint_dir = os.path.join(base_dir, "base_checkpoints", output_dirname)
resuming = args.resume_from_step != -1
if resuming:
    print0(f"Resuming optimization from step {args.resume_from_step}")
    model_data, optimizer_data, meta_data = load_checkpoint(checkpoint_dir, args.resume_from_step, device, load_optimizer=True, rank=ddp_rank)
    model.load_state_dict(model_data, strict=True, assign=True)
    del model_data # free up this memory after the copy

# -----------------------------------------------------------------------------
# FP8 training initialization and management (this has to be done before torch.compile)

# Convert Linear layers to Float8Linear if --fp8 is set
if args.fp8:
    if device_type != "cuda":
        print0("Warning: FP8 training requires CUDA, ignoring --fp8 flag")
    else:
        # our custom fp8 is simpler than torchao, written for exact API compatibility
        from nanochat.fp8 import Float8LinearConfig, convert_to_float8_training
        # from torchao.float8 import Float8LinearConfig, convert_to_float8_training
        import torch.nn as nn

        # Filter: dims must be divisible by 16 (FP8 hardware requirement) large enough
        def fp8_module_filter(mod: nn.Module, fqn: str) -> bool:
            if not isinstance(mod, nn.Linear):
                return False
            if mod.in_features % 16 != 0 or mod.out_features % 16 != 0:
                return False
            if min(mod.in_features, mod.out_features) < 128:
                return False
            return True

        fp8_config = Float8LinearConfig.from_recipe_name(args.fp8_recipe)
        num_linear = sum(1 for m in model.modules() if isinstance(m, nn.Linear))
        convert_to_float8_training(model, config=fp8_config, module_filter_fn=fp8_module_filter)
        num_fp8 = sum(1 for m in model.modules() if 'Float8' in type(m).__name__)
        num_skipped = num_linear - num_fp8
        print0(f"✓ FP8 training enabled ({args.fp8_recipe} scaling) - converted {num_fp8}/{num_linear} linear layers, skipped {num_skipped} (too small)")

# Context manager to temporarily disable FP8 so that model evaluation remains in BF16
@contextmanager
def disable_fp8(model):
    """Temporarily swap Float8Linear modules with nn.Linear for BF16 evaluation.

    CastConfig is a frozen dataclass, so we can't mutate scaling_type. Instead,
    we swap out Float8Linear modules entirely and restore them after.
    """
    import torch.nn as nn

    # Find all Float8Linear modules and their locations
    fp8_locations = []  # list of (parent_module, attr_name, fp8_module)
    for name, module in model.named_modules():
        if 'Float8' in type(module).__name__:
            if '.' in name:
                parent_name, attr_name = name.rsplit('.', 1)
                parent = model.get_submodule(parent_name)
            else:
                parent = model
                attr_name = name
            fp8_locations.append((parent, attr_name, module))

    if not fp8_locations:
        yield  # No FP8 modules, nothing to do
        return

    # Swap Float8Linear -> Linear (our custom class that casts weights to match input dtype)
    # Use device="meta" to avoid VRAM spike - the weight tensor will be swapped in afterwards
    for parent, attr_name, fp8_module in fp8_locations:
        linear = Linear(
            fp8_module.in_features,
            fp8_module.out_features,
            bias=fp8_module.bias is not None,
            device="meta",  # Use meta device to avoid unnecessary VRAM allocation
            dtype=fp8_module.weight.dtype,
        )
        linear.weight = fp8_module.weight  # share, don't copy
        if fp8_module.bias is not None:
            linear.bias = fp8_module.bias
        setattr(parent, attr_name, linear)

    try:
        yield
    finally:
        # Restore Float8Linear modules
        for parent, attr_name, fp8_module in fp8_locations:
            setattr(parent, attr_name, fp8_module)

# -----------------------------------------------------------------------------
# Compile the model

orig_model = model # original, uncompiled model, for saving raw model state_dict and for inference/evaluation (because the shapes may change shape)
if args.loop_mode:
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
    if args.sample_every > 0:
        print0("Disabling KV-cache text sampling for looped model (--sample-every=-1)")
        args.sample_every = -1
    orig_model.loop_trunk.compile_blocks(orig_model.transformer.h)
model = torch.compile(model, dynamic=False) # the inputs to model will never change shape so dynamic=False is safe

# -----------------------------------------------------------------------------
# Scaling laws and muP extrapolations to determine the optimal training horizon, batch size, learning rates, weight decay.

# Get the parameter counts of our model
param_counts = model.num_scaling_params()
print0(f"Parameter counts:")
for key, value in param_counts.items():
    print0(f"{key:24s}: {value:,}")
num_params = param_counts['total']
num_flops_per_token = model.estimate_flops()

# Deterministic weighted pass pool & exact 2-phase FLOP accounting for looped models
loop_pass_pool = []
is_rl = args.loop_mode == "infiloop_rl"
if is_rl:
    assert args.loop_start_frac == 0.0 and args.loop_deq_grad == 0, "infiloop_rl uses full backprop and no curriculum"
    num_flops_per_token = orig_model.estimate_step_flops()
    _f1 = _f_active = num_flops_per_token
    _frac1 = 0.0
    print0(f"Direct-path RL adaptive loop (min={args.loop_min_passes}, target={args.loop_target_passes}, max={args.loop_max_passes}, gamma={args.loop_gamma}, aux_direct={args.loop_aux_direct}): flops/tok={num_flops_per_token:.3e} (1-pass: {orig_model.estimate_flops():.3e})")
elif args.loop_mode:
    import random as _rnd
    _w = [int(v) for v in args.loop_passes.split(":")]
    for idx_p, cnt in enumerate(_w, start=1):
        loop_pass_pool.extend([idx_p] * cnt)
    assert len(loop_pass_pool) > 0, f"Empty --loop-passes={args.loop_passes!r}"
    _rnd.Random(42).shuffle(loop_pass_pool)
    _f1 = orig_model.estimate_step_flops(passes=1, deq_grad=0)
    _f_active = sum(orig_model.estimate_step_flops(passes=_p, deq_grad=args.loop_deq_grad) for _p in loop_pass_pool) / len(loop_pass_pool)
    _frac1 = max(0.0, min(0.95, args.loop_start_frac))
    # Weighted harmonic mean matches exact total_flops across curriculum phase 1 (R=1) + phase 2 (looped)
    num_flops_per_token = int(round(1.0 / (_frac1 / _f1 + (1.0 - _frac1) / _f_active)))
    print0(f"Looped pass pool ({args.loop_passes}, mean_R={sum(loop_pass_pool)/len(loop_pass_pool):.2f}, start_frac={_frac1:.2f}, deq={args.loop_deq_grad}): R1={_f1:.3e}, active={_f_active:.3e}, eff_flops/tok={num_flops_per_token:.3e}")
else:
    _f1 = _f_active = num_flops_per_token
    _frac1 = 0.0
print0(f"Estimated FLOPs per token: {num_flops_per_token:e}")

# 1) Use scaling laws to determine the optimal training horizon in tokens
# The compute-optimal models satisfy the Tokens:Params ratio of --target-param-data-ratio (derived experimentally via scaling laws analysis).
# We've already initialized the model so we have Params. Optimal Tokens is now simply target-param-data-ratio * Params
def get_scaling_params(m):
    # As for which params to use exactly, transformer matrices + lm_head gives cleanest scaling laws (see dev/LOG.md Jan 27, 2026)
    params_counts = m.num_scaling_params()
    scaling_params = params_counts['active_matrices'] + params_counts['lm_head'] # (active: an MoE scales like the dense model of its FLOPs)
    return scaling_params
num_scaling_params = get_scaling_params(model)
target_tokens = int(args.target_param_data_ratio * num_scaling_params) # optimal tokens for the model we are about to train

# Our reference model is d12 (D=768), this is where a lot of hyperparameters are tuned and then transfered (muP style)
d12_ref = build_model_meta(12, dense=True, aspect_ratio=64) # creates the canonical dense d12 (D=768) reference model
D_REF = args.target_param_data_ratio * get_scaling_params(d12_ref) # compute-optimal d12 training horizon in tokens (measured empirically)
B_REF = 2**19 # optimal batch size at d12 ~= 524,288 tokens (measured empirically)

# 2) Now that we have the token horizon, we can calculate the optimal batch size
# We follow the Power Lines paper (Bopt ∝ D^0.383), ref: https://arxiv.org/abs/2505.13738
# The optimal batch size grows as approximately D^0.383, so e.g. if D doubles from d12 to d24, B should grow by 2^0.383 ≈ 1.3x.
total_batch_size = args.total_batch_size # user-provided override is possible
if total_batch_size == -1:
    batch_size_ratio = target_tokens / D_REF
    predicted_batch_size = B_REF * batch_size_ratio ** 0.383
    total_batch_size = 2 ** round(math.log2(predicted_batch_size)) # clamp to nearest power of 2 for efficiency
    print0(f"Auto-computed optimal batch size: {total_batch_size:,} tokens")

# 3) Knowing the batch size, we can now calculate a learning rate correction (bigger batch size allows higher learning rates)
batch_lr_scale = 1.0
batch_ratio = total_batch_size / B_REF # B/B_ref
if batch_ratio != 1.0:
    # SGD: linear scaling with batch size is standard (not used in nanochat)
    # AdamW: sqrt scaling is standard: η ∝ √(B/B_ref)
    # Muon: we will use the same scaling for Muon as for AdamW: η ∝ √(B/B_ref) (not studied carefully, assumption!)
    batch_lr_scale = batch_ratio ** 0.5 # η ∝ √(B/B_ref)
    print0(f"Scaling LRs by {batch_lr_scale:.4f} for batch size {total_batch_size:,} (reference: {B_REF:,})")

# 4) Knowing the batch size and the token horizon, we can now calculate the appropriate weight decay scaling
# We adopt the T_epoch framework from https://arxiv.org/abs/2405.13698
# Central idea of the paper is that T_epoch = B/(η·λ·D) should remain constant.
# Above, we used learning rate scaling η ∝ √(B/B_ref). So it's a matter of ~10 lines of math to derive that to keep T_epoch constant, we need:
# λ = λ_ref · √(B/B_ref) · (D_ref/D)
# Note that these papers study AdamW, *not* Muon. We are blindly following AdamW theory for scaling hoping it ~works for Muon too.
weight_decay_scaled = args.weight_decay * math.sqrt(total_batch_size / B_REF) * (D_REF / target_tokens)
if args.fix_wd_horizon:
    # Compute actual horizon before scaling weight decay so --target-flops / --num-iterations runs don't over-decay
    if args.num_iterations > 0:
        _actual_tokens = total_batch_size * args.num_iterations
    elif args.target_flops > 0:
        _actual_tokens = total_batch_size * round(args.target_flops / (num_flops_per_token * total_batch_size))
    else:
        _actual_tokens = target_tokens
    weight_decay_scaled = args.weight_decay * math.sqrt(total_batch_size / B_REF) * (D_REF / max(_actual_tokens, 1))
if weight_decay_scaled != args.weight_decay:
    print0(f"Scaling weight decay from {args.weight_decay:.6f} to {weight_decay_scaled:.6f} for depth {args.depth}")

# -----------------------------------------------------------------------------
# Initialize the Optimizer (combined MuonAdamW: Muon for matrix params, AdamW for rest)
optimizer = model.setup_optimizer(
    # AdamW hyperparameters
    unembedding_lr=args.unembedding_lr * batch_lr_scale,
    embedding_lr=args.embedding_lr * batch_lr_scale,
    scalar_lr=args.scalar_lr * batch_lr_scale,
    loop_lr=args.loop_lr,
    # Muon hyperparameters
    matrix_lr=args.matrix_lr * batch_lr_scale,
    weight_decay=weight_decay_scaled,
)

if resuming:
    optimizer.load_state_dict(optimizer_data)
    del optimizer_data

# -----------------------------------------------------------------------------
# GradScaler for fp16 training (bf16/fp32 don't need it — bf16 has the same exponent range as fp32)
scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None
if scaler is not None:
    print0("GradScaler enabled for fp16 training")

# -----------------------------------------------------------------------------
# Initialize the DataLoaders for train/val
dataloader_resume_state_dict = None if not resuming else meta_data["dataloader_state_dict"]
train_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(tokenizer, args.device_batch_size, args.max_seq_len, split="train", device=device, resume_state_dict=dataloader_resume_state_dict)
build_val_loader = lambda: tokenizing_distributed_data_loader_bos_bestfit(tokenizer, args.device_batch_size, args.max_seq_len, split="val", device=device)
x, y, dataloader_state_dict = next(train_loader) # kick off load of the very first batch of data

# -----------------------------------------------------------------------------
# Calculate the number of iterations we will train for and set up the various schedulers

# num_iterations: either it is given, or from target flops, or from target data:param ratio (in that order)
assert args.num_iterations > 0 or args.target_param_data_ratio > 0 or args.target_flops > 0
if args.num_iterations > 0:
    # Override num_iterations to a specific value if given
    num_iterations = args.num_iterations
    print0(f"Using user-provided number of iterations: {num_iterations:,}")
elif args.target_flops > 0:
    # Calculate the number of iterations from the target flops (used in scaling laws analysis, e.g. runs/scaling_laws.sh)
    num_iterations = round(args.target_flops / (num_flops_per_token * total_batch_size))
    print0(f"Calculated number of iterations from target FLOPs: {num_iterations:,}")
elif args.target_param_data_ratio > 0:
    # Calculate the number of iterations from the target param data ratio (the most common use case)
    num_iterations = target_tokens // total_batch_size
    print0(f"Calculated number of iterations from target data:param ratio: {num_iterations:,}")
else:
    raise ValueError("No training horizon specified")
total_tokens = total_batch_size * num_iterations # the actual number of tokens we will train for
loop_start_step = 0
if loop_pass_pool and _frac1 > 0.0:
    if args.target_flops > 0:
        loop_start_step = round((_frac1 * args.target_flops) / (_f1 * total_batch_size))
        _p2_steps = round(((1.0 - _frac1) * args.target_flops) / (_f_active * total_batch_size))
        num_iterations = loop_start_step + _p2_steps
        total_tokens = total_batch_size * num_iterations
    else:
        loop_start_step = round(_frac1 * num_iterations)
    print0(f"Curriculum loop schedule: R=1 for steps 0..{loop_start_step-1}, looped for steps {loop_start_step}..{num_iterations} (total_flops={(loop_start_step*_f1 + (num_iterations-loop_start_step)*_f_active)*total_batch_size:.4e})")
print0(f"Total number of training tokens: {total_tokens:,}")
print0(f"Tokens : Scaling params ratio: {total_batch_size * num_iterations / num_scaling_params:.2f}") # e.g. Chinchilla was ~20
print0(f"Total training FLOPs estimate: {num_flops_per_token * total_tokens:e}")

# Learning rate schedule (linear warmup, constant, linear warmdown)
def get_lr_multiplier(it):
    warmup_iters = args.warmup_steps
    warmdown_iters = round(args.warmdown_ratio * num_iterations)
    if it < warmup_iters:
        return (it + 1) / warmup_iters
    elif it <= num_iterations - warmdown_iters:
        return 1.0
    else:
        progress = (num_iterations - it) / warmdown_iters
        return progress * 1.0 + (1 - progress) * args.final_lr_frac

# Momentum scheduler for Muon optimizer (warms up to 0.97, warms down to 0.90 during LR warmdown)
def get_muon_momentum(it):
    warmdown_iters = round(args.warmdown_ratio * num_iterations)
    warmdown_start = num_iterations - warmdown_iters
    if it < 400:
        frac = it / 400
        return (1 - frac) * 0.85 + frac * 0.97
    elif it >= warmdown_start:
        progress = (it - warmdown_start) / warmdown_iters
        return 0.97 * (1 - progress) + 0.90 * progress
    else:
        return 0.97

# Weight decay scheduler for Muon optimizer (cosine decay to zero over the course of training)
def get_weight_decay(it):
    return weight_decay_scaled * 0.5 * (1 + math.cos(math.pi * it / num_iterations))

# -----------------------------------------------------------------------------
# Training loop

# Loop state (variables updated by the training loop)
if not resuming:
    step = 0
    val_bpb = None # will be set if eval_every > 0
    min_val_bpb = float("inf")
    total_training_time = 0 # total wall-clock time of training
else:
    step = meta_data["step"]
    loop_state = meta_data["loop_state"]
    val_bpb = meta_data["val_bpb"]
    min_val_bpb = loop_state["min_val_bpb"]
    total_training_time = loop_state["total_training_time"]

# Figure out the needed gradient accumulation micro-steps to reach the desired total batch size per step
tokens_per_fwdbwd = args.device_batch_size * args.max_seq_len # tokens per iteration for a single rank
world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size # total tokens per iteration for all ranks
assert total_batch_size % world_tokens_per_fwdbwd == 0, f"total_batch_size ({total_batch_size}) must be a multiple of {world_tokens_per_fwdbwd}."
grad_accum_steps = total_batch_size // world_tokens_per_fwdbwd
print0(f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {tokens_per_fwdbwd:,}")
print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
print0(f"Total batch size {total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}")

# Go!
class _LoopWrap(torch.nn.Module):
    def __init__(self, m, r: int):
        super().__init__()
        self.m, self.r = m, r
        self.config = m.config
        self.max_seq_len = getattr(m, "max_seq_len", m.config.sequence_len)
    def get_device(self):
        return self.m.get_device()
    def forward(self, ix, tg=None, loss_reduction='none', logit_positions=None):
        return self.m(ix, tg, loss_reduction=loss_reduction, logit_positions=logit_positions, loop_passes=self.r)

while True:
    last_step = step == num_iterations # loop runs num_iterations+1 times so that we can eval/save at the end
    # where the run is at this step, before its update: the x-axes of every log at this step (eval and training)
    _cum_flops = (min(step, loop_start_step) * _f1 + max(0, step - loop_start_step) * _f_active) * total_batch_size if loop_pass_pool else num_flops_per_token * total_batch_size * step
    progress = {
        "run_progress": step / num_iterations,
        "throughput/total_tokens": total_batch_size * step,
        "throughput/total_gflops": _cum_flops / 1e9,
        "throughput/total_training_time": total_training_time,
    }

    # once in a while: evaluate the val bpb (all ranks participate)
    if args.eval_every > 0 and (last_step or step % args.eval_every == 0):
        model.eval()
        val_loader = build_val_loader()
        eval_steps = args.eval_tokens // (args.device_batch_size * args.max_seq_len * ddp_world_size)
        if is_rl:
            orig_model.loop_trunk.pop_rl_stats()
        with disable_fp8(model):
            eval_m = _LoopWrap(model, 1) if (args.loop_mode and not is_rl and step < loop_start_step) else model
            val_bpb, val_loss = evaluate_bpb(eval_m, val_loader, eval_steps, token_bytes)
        eval_extra = {}
        if is_rl:
            acc = orig_model.loop_trunk.pop_rl_stats()
            if acc is not None:
                if is_ddp_initialized():
                    dist.all_reduce(acc)
                eval_extra["eval/mean_passes"] = (acc[0] / acc[1]).item()
                print0(f"Step {step:05d} | Validation mean passes: {eval_extra['eval/mean_passes']:.4f}")
        print0(f"Step {step:05d} | Validation bpb: {val_bpb:.6f}")
        if val_bpb < min_val_bpb:
            min_val_bpb = val_bpb
        wandb_run.log({
            "eval/loss": val_loss,
            "eval/bpb": val_bpb,
            **eval_extra,
            **progress,
        }, step=step)
        model.train()

    # once in a while: estimate the CORE metric (all ranks participate)
    # use the original uncompiled model because the inputs keep changing shape
    # disable FP8 for evaluation to use BF16 for more consistent/accurate results
    results = {}
    if args.core_metric_every > 0 and (last_step or (step > 0 and step % args.core_metric_every == 0)):
        model.eval()
        with disable_fp8(orig_model):
            results = evaluate_core(orig_model, tokenizer, device, max_per_task=args.core_metric_max_per_task)
        print0(f"Step {step:05d} | CORE metric: {results['core_metric']:.4f}")
        wandb_run.log({
            "eval/core_metric": results["core_metric"],
            **{f"core/{task}": centered for task, centered in results["centered_results"].items()}, # per task, in a section of their own
            **progress,
        }, step=step)
        model.train()

    # once in a while: sample from the model (only on master process)
    # use the original uncompiled model because the inputs keep changing shape
    if args.sample_every > 0 and (not args.loop_mode) and master_process and (last_step or (step > 0 and step % args.sample_every == 0)):
        model.eval()
        prompts = [
            "The capital of France is",
            "The chemical symbol of gold is",
            "If yesterday was Friday, then tomorrow will be",
            "The opposite of hot is",
            "The planets of the solar system are:",
            "My favorite color is",
            "If 5*x + 3 = 13, then x is",
        ]
        engine = Engine(orig_model, tokenizer) # use orig_model to avoid recompilation
        for prompt in prompts:
            tokens = tokenizer(prompt, prepend="<|bos|>")
            with disable_fp8(orig_model):
                sample, _ = engine.generate_batch(tokens, num_samples=1, max_tokens=16, temperature=0)
            print0(tokenizer.decode(sample[0]))
        model.train()

    # save checkpoint: at the end of the run, or every save_every steps, except at the first step or the resume step
    if last_step or (step > 0 and step != args.resume_from_step and args.save_every > 0 and step % args.save_every == 0):
        save_checkpoint(
            checkpoint_dir,
            step,
            orig_model.state_dict(), # model parameters
            optimizer.state_dict(), # optimizer state
            { # metadata saved as json
                "step": step,
                "val_bpb": val_bpb, # loss at last step
                "model_config": model_config_kwargs,
                "user_config": user_config, # inputs to the training script
                "device_batch_size": args.device_batch_size,
                "max_seq_len": args.max_seq_len,
                "total_batch_size": total_batch_size,
                "dataloader_state_dict": dataloader_state_dict,
                "loop_state": { # all loop state (other than step) so that we can resume training
                    "min_val_bpb": min_val_bpb,
                    "total_training_time": total_training_time,
                },
            },
            rank=ddp_rank,
        )

    # termination conditions (TODO: possibly also add loss explosions etc.)
    if last_step:
        if args.loop_mode:
            # End-of-run full test-time loop generalization sweep across R=1..16 (+ CORE at R=1 and R_best)
            orig_model.eval()
            full_eval_steps = max(1, args.eval_tokens // (args.device_batch_size * args.max_seq_len * ddp_world_size))
            loop_diag = {}
            r_bpbs = {}
            max_train_r = args.loop_max_passes if is_rl else (max(loop_pass_pool) if loop_pass_pool else 4)
            sweep_rs = (0, 1, 2, 3, 4, 6, 8, 12, 16) if is_rl else ((1, 2, 3, 4, 6, 8, 12, 16, 24, 32) if max_train_r >= 8 else (1, 2, 3, 4, 6, 8, 12, 16))
            for r_test in sweep_rs:
                vl = build_val_loader()
                if is_rl:
                    orig_model.loop_trunk.pop_rl_stats()
                with disable_fp8(orig_model):
                    bpb_r, _ = evaluate_bpb(_LoopWrap(orig_model, r_test), vl, full_eval_steps, token_bytes)
                r_bpbs[r_test] = bpb_r
                loop_diag[f"loop/val_bpb_R{r_test}"] = bpb_r
                if is_rl:
                    acc = orig_model.loop_trunk.pop_rl_stats()
                    if acc is not None:
                        if is_ddp_initialized():
                            dist.all_reduce(acc)
                        mp_r = (acc[0] / acc[1]).item()
                        loop_diag[f"loop/mean_passes_R{r_test}"] = mp_r
                        print0(f"LOOP sweep | R={r_test} val bpb: {bpb_r:.6f} (mean passes: {mp_r:.4f})")
                    else:
                        print0(f"LOOP sweep | R={r_test} val bpb: {bpb_r:.6f}")
                else:
                    print0(f"LOOP sweep | R={r_test} val bpb: {bpb_r:.6f}")

            if orig_model.loop_trunk is not None and orig_model.loop_trunk._last_beta_stats:
                stats_str = " | ".join(
                    f"p{p}:{m:.3f}±{s:.3f}[{lo:.2f},{hi:.2f}]"
                    for p, m, s, lo, hi in orig_model.loop_trunk._last_beta_stats
                )
                print0(f"INFILOOP beta (R={sweep_rs[-1]}) | {stats_str}")
                for p, m, s, lo, hi in orig_model.loop_trunk._last_beta_stats:
                    loop_diag[f"infiloop/beta_mean_p{p}"] = m
                    loop_diag[f"infiloop/beta_std_p{p}"] = s
            if orig_model.loop_trunk is not None and orig_model.loop_trunk._last_mh_beta_stats:
                last_p, last_hs = orig_model.loop_trunk._last_mh_beta_stats[-1]
                h_str = " ".join(f"h{h}:{v:.3f}" for h, v in enumerate(last_hs))
                print0(f"INFILOOP_MH head betas (p={last_p}) | {h_str}")
                for h, v in enumerate(last_hs):
                    loop_diag[f"infiloop/mh_beta_h{h}"] = v

            best_r = min(r_bpbs, key=r_bpbs.get)
            loop_diag["loop/best_r"] = best_r
            loop_diag["loop/best_val_bpb"] = r_bpbs[best_r]
            ref_str = f"vs R=0: {r_bpbs[best_r] - r_bpbs[0]:+.6f}, " if 0 in r_bpbs else ""
            print0(f"LOOP sweep | BEST R={best_r} val bpb: {r_bpbs[best_r]:.6f} ({ref_str}vs R=1: {r_bpbs[best_r] - r_bpbs[1]:+.6f}, vs R=2: {r_bpbs[best_r] - r_bpbs[2]:+.6f})")
            default_core_r = args.loop_max_passes if is_rl else args.loop_eval_r
            target_core_rs = {0, 1, best_r} if is_rl else {1, best_r}
            extra_core_rs = [r for r in sorted(target_core_rs) if r != default_core_r]
            for r_c in extra_core_rs:
                with disable_fp8(orig_model):
                    cres = evaluate_core(_LoopWrap(orig_model, r_c), tokenizer, device, max_per_task=args.core_metric_max_per_task)
                loop_diag[f"loop/core_R{r_c}"] = cres["core_metric"]
                print0(f"LOOP sweep | R={r_c} CORE metric: {cres['core_metric']:.4f}")
            wandb_run.log({**loop_diag, **progress}, step=step)
        break

    # -------------------------------------------------------------------------
    # single training step
    # evaluate the gradient
    synchronize()
    t0 = time.time()
    loss_sum = 0 # for logging: this step's loss summed over its micro-batches
    if is_rl:
        orig_model.loop_trunk.pop_rl_stats()
    for micro_step in range(grad_accum_steps):
        if is_rl:
            loss = model(x, y)
        elif args.loop_mode:
            m_idx = step * grad_accum_steps + micro_step
            s_p = 1 if step < loop_start_step else loop_pass_pool[m_idx % len(loop_pass_pool)]
            loss = model(x, y, loop_passes=s_p, loop_deq_grad=args.loop_deq_grad)
        else:
            loss = model(x, y)
        loss_sum = loss_sum + loss.detach()
        loss = loss / grad_accum_steps # each .backward() is a grad sum => normalize loss here
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        orig_model.balance_routers() # Quantile Balancing on this micro-batch's routing (no-op for the dense MLP)
        x, y, dataloader_state_dict = next(train_loader) # prefetch the next batch while the GPU is busy with forward/backward
    # step the optimizer
    lrm = get_lr_multiplier(step)
    muon_momentum = get_muon_momentum(step)
    muon_weight_decay = get_weight_decay(step)
    loop_ramp = min(1.0, (step - loop_start_step + 1) / 20.0) if (loop_start_step > 0 and step >= loop_start_step) else 1.0
    for group in optimizer.param_groups:
        g_lrm = lrm * loop_ramp if group.get("name") == "loop" else lrm
        group["lr"] = group["initial_lr"] * g_lrm
        if group['kind'] == 'muon':
            group["momentum"] = muon_momentum
            group["weight_decay"] = muon_weight_decay
    if scaler is not None:
        scaler.unscale_(optimizer)
        # In distributed training, all ranks must agree on whether to skip the step.
        # Each rank may independently encounter inf/nan gradients, so we all-reduce
        # the found_inf flag (MAX = if any rank found inf, all ranks skip).
        if is_ddp_initialized():
            for v in scaler._found_inf_per_device(optimizer).values():
                dist.all_reduce(v, op=dist.ReduceOp.MAX)
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    model.zero_grad(set_to_none=True)
    train_loss = loss_sum / grad_accum_steps # this step's mean loss over this rank's micro-batches
    if is_ddp_initialized():
        dist.all_reduce(train_loss, op=dist.ReduceOp.AVG) # and over the ranks: the mean loss of the whole batch
    train_loss_f = train_loss.item() # .item() is a CPU-GPU sync point
    rl_log = {}
    if is_rl:
        acc = orig_model.loop_trunk.pop_rl_stats()
        if acc is not None:
            if is_ddp_initialized():
                dist.all_reduce(acc)
            mean_passes = (acc[0] / acc[1]).item()
            err = mean_passes - args.loop_target_passes
            # Critically-damped PI equality controller: eliminates pure-integral limit-cycle oscillation
            if not hasattr(orig_model.loop_trunk, "_lam_int"):
                object.__setattr__(orig_model.loop_trunk, "_lam_int", 0.0)
            lam_int = max(-2.0, min(2.0, orig_model.loop_trunk._lam_int + 0.25 * args.loop_dual_lr * err))
            object.__setattr__(orig_model.loop_trunk, "_lam_int", lam_int)
            lam_eff = max(-2.0, min(2.0, lam_int + 0.5 * err))
            orig_model.loop_trunk.halt_lambda.fill_(lam_eff)
            # Keep bias inside active STE range [-4, 4] so dual pressure always steers immediately
            orig_model.loop_trunk.halt_b.data.clamp_(-4.0, 4.0)
            frac = (acc[2:] / acc[1]).tolist()
            dg = getattr(orig_model.loop_trunk, "_last_direct_gain", None)
            dg_val = dg.item() if dg is not None else 0.0
            rl_log = {
                "loop/mean_passes": mean_passes,
                "loop/pass_cost": lam_eff,
                "loop/direct_gain_nats": dg_val,
                **{f"loop/pass_share/{p}": frac[p] for p in range(len(frac))},
            }
    synchronize()
    t1 = time.time()
    dt = t1 - t0
    # -------------------------------------------------------------------------

    # logging (CPU action only)
    pct_done = 100 * step / num_iterations
    tok_per_sec = int(total_batch_size / dt)
    flops_per_sec = num_flops_per_token * total_batch_size / dt
    mfu = 100 * flops_per_sec / (gpu_peak_flops * ddp_world_size)
    if step > 10:
        total_training_time += dt # only count the time after the first 10 steps
    # Calculate ETA based on average time per step (excluding first 10 steps)
    steps_done = step - 10
    if steps_done > 0:
        avg_time_per_step = total_training_time / steps_done
        remaining_steps = num_iterations - step
        eta_seconds = remaining_steps * avg_time_per_step
        eta_str = f" | eta: {eta_seconds/60:.1f}m"
    else:
        eta_str = ""
    epoch = f"{dataloader_state_dict['epoch']} pq: {dataloader_state_dict['pq_idx']} rg: {dataloader_state_dict['rg_idx']}"
    moe_log = {}
    if args.num_experts > 0: # the tokens routed to every expert over this step's micro-batches and ranks
        counts = orig_model.pop_moe_stats().cpu() # (layers, experts), one sync
        load = counts / counts.mean(1, keepdim=True) # relative to an even split
        moe_log = {"router/load_min": load.min().item(), "router/load_max": load.max().item(), "router/load_cv": load.std(dim=1, correction=0).mean().item()}
        # per layer, named as Marin's train/router/layer_{i}/...: the idlest and the busiest expert, and the raw counts as a
        # histogram with one bucket per expert (wandb takes at most 512 buckets)
        for i, (c, l) in enumerate(zip(counts.tolist(), load.tolist())):
            moe_log |= {f"router/layer_{i}/load_min": min(l), f"router/layer_{i}/load_max": max(l)}
            if len(c) <= 512:
                moe_log[f"router/layer_{i}/routing_hist"] = wandb.Histogram(np_histogram=(c, list(range(len(c) + 1))))
        eta_str += f" | expert load: {moe_log['router/load_min']:.2f}-{moe_log['router/load_max']:.2f} cv {moe_log['router/load_cv']:.3f}"
    if rl_log:
        eta_str += f" | passes: {rl_log['loop/mean_passes']:.3f} cost {rl_log['loop/pass_cost']:+.4f} gain {rl_log['loop/direct_gain_nats']:+.4f} p0:{rl_log.get('loop/pass_share/0', 0.0):.2f}"
    print0(f"step {step:05d}/{num_iterations:05d} ({pct_done:.2f}%) | loss: {train_loss_f:.6f} | lrm: {lrm:.2f} | dt: {dt * 1000:.2f}ms | tok/sec: {tok_per_sec:,} | bf16_mfu: {mfu:.2f} | epoch: {epoch} | total time: {total_training_time/60:.2f}m{eta_str}")
    # parameter norms per optimizer group, in fp32 (the embeddings are stored in bf16); the Muon groups share "matrix"
    param_sq = {}
    for group in optimizer.param_groups:
        group_sq = torch.stack([torch.linalg.vector_norm(p, dtype=torch.float32) for p in group["params"]]).square().sum()
        param_sq[group["name"]] = param_sq.get(group["name"], 0) + group_sq
    param_norms = dict(zip(param_sq, torch.stack(list(param_sq.values())).sqrt().tolist())) # one CPU-GPU sync
    wandb_run.log({
        "train/loss": train_loss_f,
        **progress,
        "throughput/tokens_per_second": tok_per_sec,
        "throughput/gflops_per_second": flops_per_sec / 1e9,
        "throughput/duration": dt,
        "throughput/mfu": mfu,
        "memory/peak_gib": get_max_memory() / 2**30, # the peak allocated since the run started (this rank's)
        **{f"optim/lr/{group['name']}": group["lr"] for group in optimizer.param_groups}, # (the Muon groups share "matrix")
        "optim/muon_momentum": muon_momentum,
        "optim/muon_weight_decay": muon_weight_decay,
        "grad/norm/total": optimizer.grad_norm.item(),
        **moe_log,
        **rl_log,
        "params/norm/total": math.sqrt(sum(norm ** 2 for norm in param_norms.values())),
        **{f"params/norm/{name}": norm for name, norm in param_norms.items()},
        "data/epoch": dataloader_state_dict["epoch"],
        "data/pq_idx": dataloader_state_dict["pq_idx"],
        "data/rg_idx": dataloader_state_dict["rg_idx"],
    }, step=step)

    # state update
    first_step_of_run = (step == 0) or (resuming and step == args.resume_from_step)
    step += 1

    # The garbage collector is sadly a little bit overactive and for some poorly understood reason,
    # it spends ~500ms scanning for cycles quite frequently, just to end up cleaning up very few tiny objects each time.
    # So we manually manage and help it out here
    if first_step_of_run:
        gc.collect() # manually collect a lot of garbage from setup
        gc.freeze() # immediately freeze all currently surviving objects and exclude them from GC
        gc.disable() # nuclear intervention here: disable GC entirely except:
    elif step % 5000 == 0: # every 5000 steps...
        gc.collect() # manually collect, just to be safe for very, very long runs

# print a few more stats
print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
print0(f"Total training time: {total_training_time/60:.2f}m")
if val_bpb is not None:
    print0(f"Minimum validation bpb: {min_val_bpb:.6f}")

# cleanup: tear down NCCL across all ranks together BEFORE Rank 0 blocks on wandb upload
compute_cleanup()
wandb_run.finish() # wandb run finish
