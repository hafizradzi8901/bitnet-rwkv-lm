"""Resumable BitNet-RWKV-7 trainer.

Replaces the PowerShell launcher with a single Python entry point. Loads the
MSVC + CUDA toolchain into env, auto-detects the latest rwkv-{N}.pth checkpoint
in the run's proj_dir, and forwards everything to RWKV-v5/train.py. Lightning 2.x
ships a TQDMProgressBar by default, so you get tqdm bars for free.

Usage:
    python launch_train.py                  # primary 0.15B config
    python launch_train.py --fallback       # 0.07B fallback (n_embd=512, micro_bsz=4)
    python launch_train.py --epoch_steps 200 --epoch_count 2000  # tweak schedule

Stop with Ctrl-C; re-running picks up the last rwkv-*.pth automatically.
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
RWKV_V5 = REPO_ROOT / "RWKV-LM-main" / "RWKV-LM-main" / "RWKV-v5"
sys.path.insert(0, str(REPO_ROOT / "tools"))
import toolchain  # noqa: E402


def find_latest_checkpoint(proj_dir: Path) -> int | None:
    if not proj_dir.is_dir():
        return None
    nums = []
    for p in proj_dir.glob("rwkv-*.pth"):
        m = re.match(r"^rwkv-(\d+)$", p.stem)
        if m:
            nums.append(int(m.group(1)))
    return max(nums) if nums else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fallback", action="store_true",
                    help="Use 0.07B config (n_embd=512, micro_bsz=4) for OOM safety")
    ap.add_argument("--epoch_steps", type=int, default=1000)
    ap.add_argument("--epoch_count", type=int, default=9999)
    ap.add_argument("--ctx_len", type=int, default=1024)
    ap.add_argument("--micro_bsz", type=int, default=4,
                    help="Override default micro_bsz (0=use config default)")
    ap.add_argument("--lr_init", type=float, default=0.0,
                    help="Override default LR (0=use config default)")
    ap.add_argument("--no_compile", action="store_true",
                    help="Disable torch.compile (useful for debugging)")
    ap.add_argument("--no_grad_cp", action="store_true",
                    help="Disable gradient checkpointing. Faster (~1.2x) but uses more VRAM. "
                         "Recommended only if peak memory < ~6 GB at your micro_bsz/ctx_len.")
    ap.add_argument("--epoch_save", type=int, default=5,
                    help="Save checkpoint every N mini-epochs (default 5). Lower = more "
                         "rollback granularity at cost of disk + per-save overhead.")
    ap.add_argument("--keep_last", type=int, default=5,
                    help="Auto-prune old checkpoints after each save, keeping only the last N "
                         "(default 5). 0 = keep all (will eventually fill your disk).")
    args = ap.parse_args()

    toolchain.setup(verbose=True)

    # BitLinear is incompatible with TorchScript scripting; force JIT off.
    os.environ["RWKV_JIT_ON"] = "0"
    os.environ["RWKV_FLOAT_MODE"] = "bf16"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["RWKV_KEEP_LAST"] = str(args.keep_last)
    # bitsandbytes AdamW8bit + adam_eps=1e-18 + BitNet QAT explodes the loss
    # (INT8 v rounds tiny squared-grads to 0 → m_hat / 1e-18 → weights nuked).
    # Hard-disable the bnb path; we use torch.optim.AdamW(fused=True).
    os.environ["RWKV_USE_BNB8BIT"] = "0"

    if args.fallback:
        run_name = "bitnet-rwkv7-70m"
        n_embd = 512
        micro_bsz = args.micro_bsz or 4
        lr_init = args.lr_init or 8e-4
    else:
        run_name = "bitnet-rwkv7-150m"
        n_embd = 768
        micro_bsz = args.micro_bsz or 2
        lr_init = args.lr_init or 6e-4

    out_dir = REPO_ROOT / "out" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    data_prefix = REPO_ROOT / "dataset" / "train"
    if not (data_prefix.with_suffix(".bin")).is_file() or not (data_prefix.with_suffix(".idx")).is_file():
        sys.exit(f"ERROR: training data not found at {data_prefix}.bin/.idx\n"
                 f"Run: python tools/parquet_to_binidx.py")

    args_file = REPO_ROOT / "dataset" / "training_args.txt"
    if not args_file.is_file():
        sys.exit(f"ERROR: {args_file} missing. Run tools/parquet_to_binidx.py first.")
    data_args = args_file.read_text(encoding="utf-8").strip().split()

    last_n = find_latest_checkpoint(out_dir)
    resume_args: list[str] = []
    if last_n is not None:
        resume_args = ["--load_model", str(out_dir / f"rwkv-{last_n}.pth"),
                       "--epoch_begin", str(last_n + 1)]
        print(f"[resume] Continuing from rwkv-{last_n}.pth at epoch {last_n + 1}")
    else:
        print(f"[fresh] No checkpoint found; starting from scratch in {out_dir}")

    # Dataset-pass progress estimate
    exit_tokens = None
    for i, a in enumerate(data_args):
        if a == "--my_exit_tokens" and i + 1 < len(data_args):
            try: exit_tokens = int(data_args[i + 1])
            except ValueError: pass
    if exit_tokens:
        tokens_per_step = micro_bsz * args.ctx_len
        steps_per_pass = exit_tokens // tokens_per_step
        epochs_per_pass = steps_per_pass / args.epoch_steps
        epochs_done = (last_n + 1) if last_n is not None else 0
        pct = 100.0 * epochs_done / epochs_per_pass if epochs_per_pass else 0
        tokens_done = epochs_done * args.epoch_steps * tokens_per_step
        print(f"[dataset] {exit_tokens:,} tokens total | {tokens_per_step:,} tok/step | "
              f"{steps_per_pass:,} steps = {epochs_per_pass:.0f} mini-epochs per full pass")
        print(f"[progress] mini-epoch {epochs_done}/{epochs_per_pass:.0f} | "
              f"{tokens_done:,} tokens seen ({pct:.2f}% of one pass)")

    cmd = [
        sys.executable, "train.py",
        "--proj_dir", str(out_dir),
        "--data_file", str(data_prefix),
        "--data_type", "binidx",
        "--vocab_size", "65536",
        "--my_testing", "x070",
        "--n_layer", "12",
        "--n_embd", str(n_embd),
        "--head_size_a", "64",
        "--ctx_len", str(args.ctx_len),
        "--micro_bsz", str(micro_bsz),
        "--epoch_steps", str(args.epoch_steps),
        "--epoch_count", str(args.epoch_count),
        "--epoch_save", str(args.epoch_save),
        "--lr_init", str(lr_init),
        "--lr_final", "6e-5",
        "--warmup_steps", "10",
        "--beta1", "0.9",
        "--beta2", "0.99",
        "--adam_eps", "1e-18",
        "--grad_cp", "0" if args.no_grad_cp else "1",
        "--weight_decay", "0.1",
        "--accelerator", "gpu",
        "--devices", "1",
        # PL "32-true" disables AMP autocast entirely. We then cast the model
        # to bf16 ourselves below in train.py. This is more reliable than PL's
        # bf16 plugin (which keeps params fp32 and adds autocast that doesn't
        # cover all RWKV ops, leaving fp32 escapes in the wkv7 inputs).
        "--precision", "32-true",
        "--strategy", "auto",
        "--bitnet", "1",
        "--torch_compile", "0" if args.no_compile else "1",
    ] + data_args + resume_args

    print("\n" + " ".join(cmd) + "\n")
    raise SystemExit(subprocess.call(cmd, cwd=str(RWKV_V5)))


if __name__ == "__main__":
    main()
