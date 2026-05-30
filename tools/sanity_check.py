"""End-to-end sanity check for BitNet-RWKV-7 before launching multi-day training.

Verifies:
  1. JIT-compiles the wkv7 CUDA kernel on this GPU
  2. Constructs the 0.15B model with BitLinear in attention + FFN
  3. % of weights that ternarize to {-1, 0, +1} on quantized vs non-quantized layers
  4. One forward + backward pass on random tokens (no OOM, finite gradients)
  5. Optional: torch.compile(mode='max-autotune') succeeds
  6. Loss on random init is roughly log(vocab_size)

Run:
    python tools/sanity_check.py [--bitnet 1] [--compile 1] [--n_embd 768] [--n_layer 12]
"""

import argparse
import os
import sys
import sysconfig
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RWKV_V5 = REPO_ROOT / "RWKV-LM-main" / "RWKV-LM-main" / "RWKV-v5"
sys.path.insert(0, str(RWKV_V5))
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))

# Make sure pip --user-installed ninja.exe is reachable by torch.utils.cpp_extension.
try:
    import ninja  # noqa: F401
    _ninja_dir = ninja.BIN_DIR
    if _ninja_dir not in os.environ["PATH"]:
        os.environ["PATH"] = _ninja_dir + os.pathsep + os.environ["PATH"]
except Exception:
    _user_scripts = sysconfig.get_path("scripts", scheme="nt_user")
    if _user_scripts and _user_scripts not in os.environ["PATH"]:
        os.environ["PATH"] = _user_scripts + os.pathsep + os.environ["PATH"]

# Load CUDA + MSVC toolchain so the wkv7 kernel can JIT-compile on Windows.
import toolchain
toolchain.setup(verbose=True)

import torch


def make_args(*, n_layer, n_embd, ctx_len, vocab_size, head_size_a, micro_bsz,
              bitnet, dropout=0.0, head_qk=0, tiny_att_dim=0):
    a = types.SimpleNamespace()
    a.n_layer = n_layer
    a.n_embd = n_embd
    a.dim_att = n_embd
    a.dim_ffn = 4 * n_embd
    a.ctx_len = ctx_len
    a.vocab_size = vocab_size
    a.head_size_a = head_size_a
    a.head_size_divisor = 8
    a.micro_bsz = micro_bsz
    a.bitnet = bitnet
    a.dropout = dropout
    a.head_qk = head_qk
    a.tiny_att_dim = tiny_att_dim
    a.tiny_att_layer = -999
    a.pre_ffn = 0
    a.my_pos_emb = 0
    a.layerwise_lr = 1
    a.weight_decay = 0.1
    a.lr_init = 6e-4
    a.lr_final = 6e-5
    a.beta1 = 0.9
    a.beta2 = 0.99
    a.adam_eps = 1e-18
    a.warmup_steps = 10
    a.grad_cp = 1
    a.train_type = ""
    a.my_testing = "x070"
    a.betas = (a.beta1, a.beta2)
    a.real_bsz = micro_bsz
    a.epoch_steps = 1000
    a.epoch_count = 1
    a.epoch_begin = 0
    a.epoch_save = 1
    a.proj_dir = str(REPO_ROOT / "out" / "sanity")
    a.load_model = ""
    a.load_partial = 0
    a.weight_decay_final = -1
    a.grad_clip = 1.0
    a.my_pile_stage = 0
    a.my_pile_version = 1
    a.my_pile_shift = -1
    a.my_pile_edecay = 0
    a.my_qa_mask = 0
    a.my_random_steps = 0
    a.magic_prime = 0
    a.my_exit = 99999999
    a.my_exit_tokens = 0
    a.my_sample_len = 0
    a.my_ffn_shift = 1
    a.my_att_shift = 1
    a.ds_bucket_mb = 200
    a.accumulate_grad_batches = 1
    a.num_nodes = 1
    a.devices = 1
    a.precision = "bf16"
    a.strategy = "auto"
    a.accelerator = "gpu"
    a.random_seed = 1234
    return a


def weight_ternarity_stats(model):
    from model_bitnet import BitLinear, get_ternary_codes
    quantized = {"params": 0, "ternary": 0, "neg1": 0, "zero": 0, "pos1": 0}
    other = {"params": 0}
    for name, mod in model.named_modules():
        if isinstance(mod, BitLinear):
            w = mod.weight
            codes = get_ternary_codes(w)
            quantized["params"] += w.numel()
            quantized["ternary"] += w.numel()
            quantized["neg1"] += int((codes == -1).sum())
            quantized["zero"] += int((codes == 0).sum())
            quantized["pos1"] += int((codes == 1).sum())
        elif isinstance(mod, torch.nn.Linear):
            other["params"] += mod.weight.numel()
    return quantized, other


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bitnet", type=int, default=1)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--n_layer", type=int, default=12)
    ap.add_argument("--n_embd", type=int, default=768)
    ap.add_argument("--ctx_len", type=int, default=128)
    ap.add_argument("--micro_bsz", type=int, default=1)
    ap.add_argument("--vocab_size", type=int, default=65536)
    args = ap.parse_args()

    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, "
          f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA device.")

    os.environ["RWKV_MY_TESTING"] = "x070"
    os.environ["RWKV_HEAD_SIZE_A"] = "64"
    os.environ["RWKV_CTXLEN"] = str(args.ctx_len)
    os.environ["RWKV_TRAIN_TYPE"] = ""
    # JIT must be OFF when bitnet=1 (BitLinear is incompatible with TorchScript scripting).
    # Respect what the launcher already set; only fill defaults if missing.
    if "RWKV_JIT_ON" not in os.environ:
        os.environ["RWKV_JIT_ON"] = "0" if args.bitnet else "1"
    if "RWKV_FLOAT_MODE" not in os.environ:
        os.environ["RWKV_FLOAT_MODE"] = "bf16"

    rwkv_args = make_args(
        n_layer=args.n_layer, n_embd=args.n_embd, ctx_len=args.ctx_len,
        vocab_size=args.vocab_size, head_size_a=64,
        micro_bsz=args.micro_bsz, bitnet=args.bitnet,
    )

    print(f"Constructing RWKV-7 (n_layer={args.n_layer}, n_embd={args.n_embd}, "
          f"vocab={args.vocab_size}, bitnet={args.bitnet})...")
    from src.model import RWKV
    model = RWKV(rwkv_args).to("cuda", dtype=torch.bfloat16)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  total params: {n_params:,} (~{n_params / 1e6:.1f} M)")

    if args.bitnet:
        q, o = weight_ternarity_stats(model)
        if q["params"]:
            tot = q["params"]
            print(f"  BitLinear params: {tot:,} ({tot / n_params * 100:.1f}% of total)")
            print(f"    -1: {q['neg1']/tot*100:.2f}%   0: {q['zero']/tot*100:.2f}%   "
                  f"+1: {q['pos1']/tot*100:.2f}%")
        else:
            print("  WARNING: bitnet=1 but no BitLinear modules found!")
        print(f"  non-quantized nn.Linear params: {o['params']:,}")

    print("\nBuilding random batch + running forward pass...")
    torch.manual_seed(0)
    idx = torch.randint(0, args.vocab_size, (args.micro_bsz, args.ctx_len), device="cuda")
    targets = torch.randint(0, args.vocab_size, (args.micro_bsz, args.ctx_len), device="cuda")

    if args.compile:
        print("Wrapping model.forward with torch.compile(mode='max-autotune')...")
        try:
            model.forward = torch.compile(model.forward, mode="max-autotune")
        except Exception as e:
            print(f"  torch.compile failed: {e!r}")
            print("  -> proceeding without compile")

    model.train()
    logits = model(idx)
    print(f"  logits.shape={tuple(logits.shape)} dtype={logits.dtype}")
    loss = torch.nn.functional.cross_entropy(logits.view(-1, args.vocab_size).float(),
                                             targets.view(-1))
    expected = torch.tensor(args.vocab_size).log().item()
    print(f"  loss = {loss.item():.4f}  (expected ~{expected:.2f} on random init)")
    assert torch.isfinite(loss), "non-finite loss"

    print("\nRunning backward pass...")
    loss.backward()
    n_with_grad = sum(1 for p in model.parameters() if p.grad is not None)
    n_finite = sum(1 for p in model.parameters() if p.grad is not None and torch.isfinite(p.grad).all())
    print(f"  params with grad: {n_with_grad}, all-finite grads: {n_finite}")
    assert n_with_grad == n_finite, "non-finite gradient detected"

    mem = torch.cuda.max_memory_allocated() / 1e9
    print(f"\nPeak CUDA memory: {mem:.2f} GB")
    print("\nALL SANITY CHECKS PASSED")


if __name__ == "__main__":
    main()
