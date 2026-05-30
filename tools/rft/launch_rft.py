"""Phase 3 RFT step 5: continue training on the RFT dataset at low LR.

Variant of launch_train.py that points the trainer at dataset/rft instead of
dataset/train, with a much lower lr_init so we don't overwrite Phase 1
knowledge. Auto-resume works the same — drops new rwkv-{N}.pth into
out/bitnet-rwkv7-rft/ so RFT checkpoints don't collide with pretrain ones.

Typical fine-tune budget: ~10% of base training tokens. With dataset/rft.bin
typically ~100M tokens (200 prompts × 2 winners × ~250 tok/sample), that's
~25 mini-epochs at micro_bsz=4 / ctx_len=1024. About one sleep night.

Usage:
    python tools/rft/launch_rft.py
    python tools/rft/launch_rft.py --lr_init 5e-6 --epoch_count 50
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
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


def find_pretrain_seed(pretrain_dir: Path) -> Path | None:
    """Find the latest Phase 1 checkpoint to seed the RFT run from."""
    if not pretrain_dir.is_dir():
        return None
    cands = []
    for p in pretrain_dir.glob("rwkv-*.pth"):
        try:
            cands.append((int(p.stem.split("-")[1]), p))
        except (IndexError, ValueError):
            continue
    if not cands:
        return None
    cands.sort()
    return cands[-1][1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epoch_steps", type=int, default=500,
                    help="Steps per mini-epoch (default 500 — smaller than Phase 1's 1000 "
                         "since RFT data is much smaller)")
    ap.add_argument("--epoch_count", type=int, default=50,
                    help="Total mini-epochs (default 50, ~one sleep night)")
    ap.add_argument("--ctx_len", type=int, default=1024)
    ap.add_argument("--micro_bsz", type=int, default=4)
    ap.add_argument("--lr_init", type=float, default=1e-5,
                    help="LOW learning rate (default 1e-5, ~60x lower than Phase 1's 6e-4)")
    ap.add_argument("--lr_final", type=float, default=1e-6)
    ap.add_argument("--epoch_save", type=int, default=5)
    ap.add_argument("--keep_last", type=int, default=5)
    ap.add_argument("--no_grad_cp", action="store_true")
    ap.add_argument("--seed_from", default=None,
                    help="Path to .pth to start RFT from (default: latest in "
                         "out/bitnet-rwkv7-150m/)")
    args = ap.parse_args()

    toolchain.setup(verbose=True)
    os.environ["RWKV_JIT_ON"] = "0"
    os.environ["RWKV_FLOAT_MODE"] = "bf16"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["RWKV_KEEP_LAST"] = str(args.keep_last)
    os.environ["RWKV_USE_BNB8BIT"] = "0"

    rft_dir = REPO_ROOT / "out" / "bitnet-rwkv7-rft"
    rft_dir.mkdir(parents=True, exist_ok=True)

    data_prefix = REPO_ROOT / "dataset" / "rft"
    if not (data_prefix.with_suffix(".bin")).is_file():
        sys.exit(f"ERROR: RFT dataset not found at {data_prefix}.bin\n"
                 f"Run Phase 3 steps 1-4 first:\n"
                 f"  python tools/rft/extract_prompts.py\n"
                 f"  python tools/rft/sample_candidates.py\n"
                 f"  python tools/rft/score_candidates.py\n"
                 f"  python tools/rft/build_rft_dataset.py")

    args_file = REPO_ROOT / "dataset" / "rft_args.txt"
    if not args_file.is_file():
        sys.exit(f"ERROR: {args_file} missing. Run build_rft_dataset.py first.")
    data_args = args_file.read_text(encoding="utf-8").strip().split()

    last_n = find_latest_checkpoint(rft_dir)
    if last_n is not None:
        # Resuming a previous RFT run
        load_path = rft_dir / f"rwkv-{last_n}.pth"
        epoch_begin = last_n + 1
        print(f"[resume] RFT continuing from rwkv-{last_n}.pth at epoch {epoch_begin}")
    else:
        # Fresh RFT — seed from a Phase 1 pretrain checkpoint
        seed = (Path(args.seed_from) if args.seed_from
                else find_pretrain_seed(REPO_ROOT / "out" / "bitnet-rwkv7-150m"))
        if seed is None or not seed.is_file():
            sys.exit("ERROR: no Phase 1 checkpoint to seed RFT from.")
        load_path = seed
        epoch_begin = 0
        print(f"[fresh] RFT seeding from Phase 1: {seed.name}")

    cmd = [
        sys.executable, "train.py",
        "--load_model", str(load_path),
        "--proj_dir", str(rft_dir),
        "--data_file", str(data_prefix),
        "--data_type", "binidx",
        "--vocab_size", "65536",
        "--my_testing", "x070",
        "--n_layer", "12",
        "--n_embd", "768",
        "--head_size_a", "64",
        "--ctx_len", str(args.ctx_len),
        "--micro_bsz", str(args.micro_bsz),
        "--epoch_steps", str(args.epoch_steps),
        "--epoch_count", str(args.epoch_count),
        "--epoch_begin", str(epoch_begin),
        "--epoch_save", str(args.epoch_save),
        "--lr_init", str(args.lr_init),
        "--lr_final", str(args.lr_final),
        "--warmup_steps", "20",
        "--beta1", "0.9",
        "--beta2", "0.99",
        "--adam_eps", "1e-18",
        "--grad_cp", "0" if args.no_grad_cp else "1",
        "--weight_decay", "0.05",  # lighter than Phase 1's 0.1
        "--accelerator", "gpu",
        "--devices", "1",
        "--precision", "32-true",
        "--strategy", "auto",
        "--bitnet", "1",
        "--torch_compile", "0",
    ] + data_args

    print("\n" + " ".join(cmd) + "\n")
    raise SystemExit(subprocess.call(cmd, cwd=str(RWKV_V5)))


if __name__ == "__main__":
    main()
